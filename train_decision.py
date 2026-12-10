"""Fine-tune Jeb as a (state + question + candidate -> score) decision model."""

import argparse
from contextlib import nullcontext
import math
from pathlib import Path
from time import perf_counter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.config import JebConfig
from src.decision import JebDecisionModel
from src.decision_data import (
    DecisionDataset,
    HF_DECISION_DATASETS,
    load_hf_decision_dataset,
    load_jsonl_decision_dataset,
    make_decision_collator,
)
from src.precision import autocast_dtype
from src.utils import atomic_save, configure_torch_backends, cosine_warmup_multiplier, resolve_device


DEFAULT_DATASETS = ["sciq", "race", "boolq"]
GROUNDED_DATASETS = ["sciq", "race", "boolq"]


def parse_args(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      "--mlm-checkpoint",
      default="checkpoints/runpod-v2-5b-20261207/jeb_mlm_5000000000.pt",
      help="pretrained Jeb v2 MLM checkpoint (pass 'none' to train from scratch)",
  )
  parser.add_argument(
      "--datasets",
      nargs="+",
      choices=sorted(HF_DECISION_DATASETS),
      default=DEFAULT_DATASETS,
      help="Hugging Face decision datasets to mix (default: sciq race boolq)",
  )
  parser.add_argument(
      "--val-datasets",
      nargs="+",
      choices=sorted(HF_DECISION_DATASETS),
      default=None,
      help="optional separate validation datasets (defaults to --datasets)",
  )
  parser.add_argument(
      "--train-jsonl",
      default=None,
      help="optional local JSONL training file in state/question/options/label format",
  )
  parser.add_argument(
      "--val-jsonl",
      default=None,
      help="optional local JSONL validation file in state/question/options/label format",
  )
  parser.add_argument(
      "--max-train-per-dataset",
      type=int,
      default=None,
      help="cap training examples per dataset",
  )
  parser.add_argument(
      "--max-val-per-dataset",
      type=int,
      default=None,
      help="cap validation examples per dataset",
  )
  parser.add_argument("--tokenizer", default="answerdotai/ModernBERT-base")
  parser.add_argument("--output", default="jeb_decision.pt")
  parser.add_argument("--epochs", type=int, default=4)
  parser.add_argument("--batch-size", type=int, default=16)
  parser.add_argument("--eval-batch-size", type=int, default=32)
  parser.add_argument("--encoder-lr", type=float, default=4e-5)
  parser.add_argument("--head-lr", type=float, default=4e-4)
  parser.add_argument("--layer-decay", type=float, default=0.9, help="layer-wise LR decay for encoder layers (1.0 disables)")
  parser.add_argument("--weight-decay", type=float, default=0.01)
  parser.add_argument("--warmup-ratio", type=float, default=0.1)
  parser.add_argument("--grad-clip", type=float, default=1.0)
  parser.add_argument("--dropout", type=float, default=0.1)
  parser.add_argument("--label-smoothing", type=float, default=0.05)
  parser.add_argument("--grad-accum", type=int, default=1)
  parser.add_argument("--resume-decision", default=None, help="continue training from a saved jeb_decision.pt checkpoint")
  parser.add_argument("--head-hidden", type=int, default=256)
  parser.add_argument("--pooling", choices=("attn", "mean", "marker"), default="attn")
  parser.add_argument("--freeze-encoder", action="store_true")
  parser.add_argument("--max-seq-len", type=int, default=384, help="max sequence length for decision inputs (default: 384)")
  parser.add_argument("--log-every", type=int, default=200, help="print progress every N batches (0 disables)")
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
  args = parser.parse_args(argv)
  if args.epochs <= 0 or args.batch_size <= 0 or args.eval_batch_size <= 0 or args.grad_accum <= 0:
    parser.error("--epochs, --batch-size, --eval-batch-size, and --grad-accum must be positive")
  if args.head_hidden <= 0:
    parser.error("--head-hidden must be positive")
  if not (0.0 <= args.dropout < 1.0):
    parser.error("--dropout must be in [0, 1)")
  if not (0.0 <= args.label_smoothing < 1.0):
    parser.error("--label-smoothing must be in [0, 1)")
  if not (0.0 < args.layer_decay <= 1.0):
    parser.error("--layer-decay must be in (0, 1]")
  return args


def listwise_cross_entropy(
    grouped_logits: torch.Tensor,
    targets: torch.Tensor,
    option_counts: list[int],
    label_smoothing: float = 0.0,
) -> torch.Tensor:
  """Cross-entropy over valid candidates only, safe with -inf padded columns."""
  if label_smoothing == 0.0:
    return F.cross_entropy(grouped_logits, targets)
  log_probs = F.log_softmax(grouped_logits, dim=-1)
  nll = -log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
  valid = torch.isfinite(grouped_logits)
  smooth = -(log_probs.masked_fill(~valid, 0.0).sum(dim=-1)) / valid.sum(dim=-1).clamp(min=1)
  return ((1.0 - label_smoothing) * nll + label_smoothing * smooth).mean()


def evaluate_decision(model: JebDecisionModel, loader: DataLoader, device: torch.device) -> dict:
  was_training = model.training
  model.eval()
  total_loss = 0.0
  total_correct = 0
  total_mrr = 0.0
  total_margin = 0.0
  total_examples = 0
  per_source: dict[str, list[int]] = {}

  try:
    with torch.inference_mode():
      for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        targets = batch["targets"].to(device)
        flat_scores = model(input_ids, attention_mask).float()
        grouped = model.group_scores(flat_scores, batch["option_counts"])

        loss = F.cross_entropy(grouped, targets, reduction="sum")
        preds = grouped.argmax(dim=-1)
        hits = preds == targets

        # Mean reciprocal rank and score margin (target score - best wrong score).
        target_scores = grouped.gather(1, targets.unsqueeze(1)).squeeze(1)
        ranks = 1 + (grouped > target_scores.unsqueeze(1)).sum(dim=1)
        masked_wrong = grouped.clone()
        masked_wrong.scatter_(1, targets.unsqueeze(1), float("-inf"))
        best_wrong = masked_wrong.max(dim=1).values
        margins = target_scores - best_wrong

        total_loss += loss.item()
        total_correct += hits.sum().item()
        total_mrr += (1.0 / ranks.float()).sum().item()
        total_margin += margins.sum().item()
        total_examples += targets.numel()

        for src, hit in zip(batch["sources"], hits.tolist()):
          bucket = per_source.setdefault(src, [0, 0])
          bucket[0] += int(hit)
          bucket[1] += 1
  finally:
    model.train(was_training)

  if not total_examples:
    raise RuntimeError("Validation loader produced zero decision examples")

  return {
      "examples": total_examples,
      "loss": total_loss / total_examples,
      "accuracy": total_correct / total_examples,
      "mrr": total_mrr / total_examples,
      "margin": total_margin / total_examples,
      "per_source": {
          src: {"correct": c, "total": t, "accuracy": c / t}
          for src, (c, t) in sorted(per_source.items())
      },
  }


def build_param_groups(
    model: JebDecisionModel,
    encoder_lr: float,
    head_lr: float,
    weight_decay: float,
    layer_decay: float = 1.0,
    freeze_encoder: bool = False,
) -> list[dict]:
  """Build AdamW param groups with decoupled weight decay and optional LLRD."""
  groups: dict[tuple[float, float], list[nn.Parameter]] = {}

  def add(param: nn.Parameter, lr: float):
    if not param.requires_grad:
      return
    wd = weight_decay if param.ndim >= 2 else 0.0
    groups.setdefault((lr, wd), []).append(param)

  if not freeze_encoder:
    num_layers = len(model.encoder.layers)
    # Embeddings sit at depth (num_layers + 1); layer i sits at depth (num_layers - i).
    emb_lr = encoder_lr * (layer_decay ** (num_layers + 1))
    for module in (model.encoder.token_embeddings, model.encoder.embed_proj, model.encoder.embedding_norm):
      for p in module.parameters():
        add(p, emb_lr)
    for idx, layer in enumerate(model.encoder.layers):
      layer_lr = encoder_lr * (layer_decay ** (num_layers - idx))
      for p in layer.parameters():
        add(p, layer_lr)
    for p in model.encoder.final_norm.parameters():
      add(p, encoder_lr)

  for p in model.head_parameters():
    add(p, head_lr)

  return [
      {"params": params, "lr": lr, "weight_decay": wd, "base_lr": lr}
      for (lr, wd), params in groups.items()
  ]


def save_checkpoint(model: JebDecisionModel, tokenizer_name: str, path: str | Path):
  atomic_save(model.checkpoint_payload(tokenizer_name), path)


def main(argv=None):
  args = parse_args(argv)
  torch.manual_seed(args.seed)

  device = resolve_device(args.device)
  configure_torch_backends(device)
  amp_dtype = autocast_dtype(device)
  print(f"Device: {device}; precision: {amp_dtype or torch.float32}; pooling: {args.pooling}")

  tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
  marker_token = tokenizer.mask_token if args.pooling == "marker" else None
  marker_token_id = tokenizer.mask_token_id if args.pooling == "marker" else None

  if args.resume_decision:
    payload = torch.load(args.resume_decision, map_location="cpu", weights_only=True)
    payload["config"]["dropout"] = args.dropout
    model = JebDecisionModel.from_checkpoint(payload)
    config = model.config
    marker_token = tokenizer.mask_token if model.pooling == "marker" else None
    print(f"Resumed decision model from {args.resume_decision} (pooling={model.pooling})")
  else:
    config = JebConfig(vocab_size=len(tokenizer), dropout=args.dropout)
    model = JebDecisionModel(
        config=config,
        head_hidden=args.head_hidden,
        pooling=args.pooling,
        marker_token_id=marker_token_id,
    )
    if args.mlm_checkpoint.lower() != "none":
      state_dict = torch.load(args.mlm_checkpoint, map_location="cpu", weights_only=True)
      model.load_mlm_backbone(state_dict)
      print(f"Loaded MLM backbone from {args.mlm_checkpoint}")
    else:
      print("Training encoder from scratch (--mlm-checkpoint none)")

  if args.freeze_encoder:
    for param in model.encoder.parameters():
      param.requires_grad = False
    print("Encoder frozen; training decision head only")

  model.to(device)

  train_examples = []
  val_examples = []
  if args.train_jsonl:
    train_examples.extend(load_jsonl_decision_dataset(
        args.train_jsonl, max_examples=args.max_train_per_dataset,
    ))
  if args.val_jsonl:
    val_examples.extend(load_jsonl_decision_dataset(
        args.val_jsonl, max_examples=args.max_val_per_dataset,
    ))
  if not args.train_jsonl:
    for name in args.datasets:
      tr = load_hf_decision_dataset(name, split="train", max_examples=args.max_train_per_dataset)
      print(f"Train dataset {name}: {len(tr):,}")
      train_examples.extend(tr)
  if not args.val_jsonl:
    for name in (args.val_datasets or args.datasets):
      va = load_hf_decision_dataset(name, split="validation", max_examples=args.max_val_per_dataset)
      print(f"Val dataset {name}: {len(va):,}")
      val_examples.extend(va)

  print(f"Total examples: train={len(train_examples):,}, val={len(val_examples):,}")
  collate = make_decision_collator(tokenizer, min(args.max_seq_len, config.max_seq_len), marker_token=marker_token)
  train_loader = DataLoader(
      DecisionDataset(train_examples),
      batch_size=args.batch_size,
      shuffle=True,
      collate_fn=collate,
  )
  val_loader = DataLoader(
      DecisionDataset(val_examples),
      batch_size=args.eval_batch_size,
      shuffle=False,
      collate_fn=collate,
  )

  param_groups = build_param_groups(
      model,
      encoder_lr=args.encoder_lr,
      head_lr=args.head_lr,
      weight_decay=args.weight_decay,
      layer_decay=args.layer_decay,
      freeze_encoder=args.freeze_encoder,
  )

  optimizer = torch.optim.AdamW(
      param_groups,
      betas=(0.9, 0.98),
      fused=(device.type == "cuda"),
  )
  scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)

  steps_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum))
  total_steps = max(1, steps_per_epoch * args.epochs)
  warmup_steps = int(total_steps * args.warmup_ratio)

  def lr_mult(step: int) -> float:
    return cosine_warmup_multiplier(step, total_steps, warmup_steps, min_lr_ratio=0.05)

  best_acc = -1.0
  global_step = 0
  start_time = perf_counter()

  for epoch in range(1, args.epochs + 1):
    model.train()
    if args.freeze_encoder:
      model.encoder.eval()
    epoch_loss = 0.0
    epoch_correct = 0
    epoch_examples = 0
    optimizer.zero_grad(set_to_none=True)

    for batch_idx, batch in enumerate(train_loader, start=1):
      input_ids = batch["input_ids"].to(device)
      attention_mask = batch["attention_mask"].to(device)
      targets = batch["targets"].to(device)

      with (torch.autocast(device.type, dtype=amp_dtype) if amp_dtype is not None
            else nullcontext()):
        flat_scores = model(input_ids, attention_mask)
        grouped = model.group_scores(flat_scores.float(), batch["option_counts"])
        loss = listwise_cross_entropy(
            grouped, targets, batch["option_counts"], label_smoothing=args.label_smoothing,
        )

      scaler.scale(loss / args.grad_accum).backward()

      n = targets.numel()
      epoch_loss += loss.item() * n
      epoch_correct += (grouped.argmax(dim=-1) == targets).sum().item()
      epoch_examples += n

      if batch_idx % args.grad_accum == 0 or batch_idx == len(train_loader):
        mult = lr_mult(global_step)
        for group in optimizer.param_groups:
          group["lr"] = group["base_lr"] * mult
        if args.grad_clip > 0:
          scaler.unscale_(optimizer)
          nn.utils.clip_grad_norm_(
              [p for p in model.parameters() if p.requires_grad], args.grad_clip,
          )
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        global_step += 1

      if args.log_every > 0 and batch_idx % args.log_every == 0:
        print(
            f"  epoch {epoch} batch {batch_idx}/{len(train_loader)} ({perf_counter() - start_time:.1f}s) | "
            f"loss={epoch_loss / epoch_examples:.4f}, acc={epoch_correct / epoch_examples:.2%}",
            flush=True,
        )

    metrics = evaluate_decision(model, val_loader, device)
    elapsed = perf_counter() - start_time
    breakdown = ", ".join(
        f"{src}={info['accuracy']:.2%}"
        for src, info in metrics["per_source"].items()
    )
    print(
        f"Epoch {epoch}/{args.epochs} ({elapsed:.1f}s) | "
        f"train loss={epoch_loss / epoch_examples:.4f}, acc={epoch_correct / epoch_examples:.2%} | "
        f"val loss={metrics['loss']:.4f}, acc={metrics['accuracy']:.2%}, "
        f"MRR={metrics['mrr']:.4f}, margin={metrics['margin']:+.3f} | {breakdown}",
        flush=True,
    )
    if metrics["accuracy"] > best_acc:
      best_acc = metrics["accuracy"]
      save_checkpoint(model, args.tokenizer, args.output)
      print(f"  -> saved new best checkpoint to {args.output} (val acc={best_acc:.2%})", flush=True)


if __name__ == "__main__":
  main()
