"""Pretrain Jeb with ELECTRA / Replaced Token Detection (RTD) + GDES."""

import argparse
from contextlib import nullcontext
import math
import os
import random
from time import perf_counter


def positive_int(value):
  try:
    number = int(value)
  except ValueError:
    raise argparse.ArgumentTypeError("must be a positive integer") from None
  if number <= 0:
    raise argparse.ArgumentTypeError("must be a positive integer")
  return number


def positive_float(value):
  try:
    number = float(value)
  except ValueError:
    raise argparse.ArgumentTypeError("must be a positive number") from None
  if not math.isfinite(number) or number <= 0:
    raise argparse.ArgumentTypeError("must be a positive number")
  return number


def unit_interval_float(value):
  try:
    number = float(value)
  except ValueError:
    raise argparse.ArgumentTypeError("must be a number in (0, 1)") from None
  if not math.isfinite(number) or not (0.0 < number < 1.0):
    raise argparse.ArgumentTypeError("must be a number in (0, 1)")
  return number


def parse_args(argv=None):
  parser = argparse.ArgumentParser(
      description="Pretrain Jeb using ELECTRA / Replaced Token Detection (RTD)."
  )
  parser.add_argument(
      "--token-budget", type=positive_int, default=5_000_000_000,
      help="training token budget (default: 5000000000)",
  )
  parser.add_argument(
      "--batch-size", type=positive_int, default=64,
      help="micro-batch sequences per step (default: 64)",
  )
  parser.add_argument(
      "--grad-accum", type=positive_int, default=2,
      help="gradient accumulation steps (default: 2)",
  )
  parser.add_argument(
      "--lr", type=positive_float, default=6e-4,
      help="peak learning rate (default: 6e-4)",
  )
  parser.add_argument(
      "--weight-decay", type=float, default=0.05,
      help="decoupled weight decay on 2D weights (default: 0.05)",
  )
  parser.add_argument(
      "--warmup-ratio", type=float, default=0.03,
      help="fraction of optimizer steps for linear warmup (default: 0.03)",
  )
  parser.add_argument(
      "--mask-prob", type=unit_interval_float, default=0.15,
      help="generator MLM mask rate (default: 0.15)",
  )
  parser.add_argument(
      "--rtd-weight", type=positive_float, default=50.0,
      help="discriminator RTD loss weight (default: 50.0)",
  )
  parser.add_argument(
      "--short-seq-prob", type=float, default=0.15,
      help="probability of randomly cropping a batch to 32..256 tokens (default: 0.15)",
  )
  parser.add_argument(
      "--grad-clip", type=float, default=1.0,
      help="max gradient norm; 0 disables clipping (default: 1.0)",
  )
  parser.add_argument(
      "--log-every", type=positive_int, default=100,
      help="log metrics every N micro-batches (default: 100)",
  )
  parser.add_argument(
      "--checkpoint-at", type=positive_int, action="append", default=[], metavar="TOKENS",
      help="save discriminator weights at this token milestone (repeatable)",
  )
  parser.add_argument(
      "--output", default="jeb_electra.pt",
      help="final discriminator weights filename (default: jeb_electra.pt)",
  )
  args = parser.parse_args(argv)
  if any(tokens > args.token_budget for tokens in args.checkpoint_at):
    parser.error("--checkpoint-at cannot exceed --token-budget")
  if len(set(args.checkpoint_at)) != len(args.checkpoint_at):
    parser.error("--checkpoint-at milestones must be distinct")
  if args.weight_decay < 0 or not math.isfinite(args.weight_decay):
    parser.error("--weight-decay must be non-negative")
  if not (0.0 <= args.warmup_ratio < 1.0):
    parser.error("--warmup-ratio must be in [0, 1)")
  if not (0.0 <= args.short_seq_prob < 1.0):
    parser.error("--short-seq-prob must be in [0, 1)")
  if args.grad_clip < 0 or not math.isfinite(args.grad_clip):
    parser.error("--grad-clip must be non-negative")
  return args


def maybe_crop_batch(input_ids, special_tokens_mask, attention_mask, short_seq_prob: float, rng: random.Random):
  """Randomly shorten a fraction of batches so short prompts stay in-distribution."""
  if short_seq_prob <= 0.0 or rng.random() >= short_seq_prob:
    return input_ids, special_tokens_mask, attention_mask
  seq_len = input_ids.size(1)
  if seq_len <= 64:
    return input_ids, special_tokens_mask, attention_mask
  crop_len = rng.choice((32, 64, 96, 128, 192, 256))
  crop_len = min(crop_len, seq_len)
  return (
      input_ids[:, :crop_len],
      special_tokens_mask[:, :crop_len],
      attention_mask[:, :crop_len],
  )


def main(argv=None):
  args = parse_args(argv)

  if "PYTORCH_ALLOC_CONF" not in os.environ:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

  import torch
  from transformers import AutoTokenizer

  from src.config import JebConfig
  from src.dataset import load_hf_dataset
  from src.electra import JebElectra, mask_for_electra
  from src.precision import autocast_dtype
  from src.utils import (
      atomic_save,
      configure_torch_backends,
      cosine_warmup_multiplier,
      resolve_device,
  )

  device = resolve_device()
  configure_torch_backends(device)
  print("using device: ", device)

  tokenizer = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base")
  disc_config = JebConfig(vocab_size=len(tokenizer))
  model = JebElectra(disc_config, rtd_weight=args.rtd_weight).to(device)

  disc_params = sum(p.numel() for p in model.discriminator.parameters())
  gen_params = sum(p.numel() for p in model.generator.parameters())
  print(f"discriminator params: {disc_params:,}, generator params: {gen_params:,}")

  token_budget = args.token_budget
  batch_size = args.batch_size
  effective_budget = token_budget // disc_config.max_seq_len * disc_config.max_seq_len
  milestones = iter(sorted(args.checkpoint_at))
  next_milestone = next(milestones, None)

  decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
  no_decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
  optimizer = torch.optim.AdamW(
      [
          {"params": decay_params, "weight_decay": args.weight_decay},
          {"params": no_decay_params, "weight_decay": 0.0},
      ],
      lr=args.lr,
      betas=(0.9, 0.95),
      eps=1e-8,
      fused=(device.type == "cuda"),
  )

  # Estimate total optimizer steps accounting for average sequence length with short-seq cropping.
  avg_len_factor = (1.0 - args.short_seq_prob) + args.short_seq_prob * (128.0 / disc_config.max_seq_len)
  est_micro_batches = max(1, math.ceil(effective_budget / (batch_size * disc_config.max_seq_len * avg_len_factor)))
  total_steps = max(1, math.ceil(est_micro_batches / args.grad_accum))
  warmup_steps = int(total_steps * args.warmup_ratio)

  amp_dtype = autocast_dtype(device)
  scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)
  print(
      f"training precision: {amp_dtype or torch.float32}, "
      f"peak lr: {args.lr:g}, batch: {batch_size}x{args.grad_accum}, "
      f"est steps: {total_steps:,} (warmup {warmup_steps:,}), "
      f"mask prob: {args.mask_prob:.2f}, rtd weight: {args.rtd_weight:g}, "
      f"short-seq prob: {args.short_seq_prob:.2f}",
      flush=True,
  )

  # Request extra stream budget when cropping so we still reach token_budget actual trained tokens.
  stream_budget = int(token_budget / max(0.5, avg_len_factor)) + batch_size * disc_config.max_seq_len * 4
  loader = load_hf_dataset(
      "HuggingFaceFW/fineweb",
      tokenizer,
      max_length=disc_config.max_seq_len,
      batch_size=batch_size,
      name="sample-10BT",
      max_tokens=stream_budget,
      shuffle=True,
  )

  model.train()
  rng = random.Random(42)

  total_loss = torch.zeros((), device=device)
  interval_loss = torch.zeros((), device=device)
  interval_mlm = torch.zeros((), device=device)
  interval_rtd = torch.zeros((), device=device)
  interval_rtd_acc = torch.zeros((), device=device)
  interval_gen_acc = torch.zeros((), device=device)

  micro_batches = 0
  opt_steps = 0
  tokens_seen = 0
  current_lr = args.lr

  if device.type == "cuda":
    torch.cuda.synchronize(device)
  elif device.type == "mps":
    torch.mps.synchronize()

  training_start = perf_counter()
  interval_start = training_start
  interval_tokens = 0
  interval_micro = 0
  optimizer.zero_grad(set_to_none=True)

  for batch in loader:
    masking_device = torch.device("cpu") if device.type == "mps" else device
    input_ids = batch["input_ids"].to(masking_device)
    special_tokens_mask = batch["special_tokens_mask"].to(masking_device)
    attention_mask = batch["attention_mask"].to(device)

    input_ids, special_tokens_mask, attention_mask = maybe_crop_batch(
        input_ids, special_tokens_mask, attention_mask, args.short_seq_prob, rng,
    )
    masked_input_ids, mask_positions = mask_for_electra(
        input_ids,
        special_tokens_mask,
        tokenizer.mask_token_id,
        mask_probability=args.mask_prob,
    )
    input_ids = input_ids.to(device)
    masked_input_ids = masked_input_ids.to(device)
    mask_positions = mask_positions.to(device)

    with (torch.autocast(device.type, dtype=amp_dtype) if amp_dtype is not None
          else nullcontext()):
      out = model(
          input_ids=input_ids,
          masked_input_ids=masked_input_ids,
          mask_positions=mask_positions,
          attention_mask=attention_mask,
      )
      loss = out["loss"]

    scaler.scale(loss / args.grad_accum).backward()

    loss_detached = loss.detach()
    total_loss += loss_detached
    interval_loss += loss_detached
    interval_mlm += out["mlm_loss"]
    interval_rtd += out["rtd_loss"]
    interval_rtd_acc += out["rtd_acc"]
    interval_gen_acc += out["gen_acc"]
    del out, loss, loss_detached

    micro_batches += 1
    tokens_seen += input_ids.numel()
    reached_budget = tokens_seen >= effective_budget

    if micro_batches % args.grad_accum == 0 or reached_budget:
      current_lr = args.lr * cosine_warmup_multiplier(opt_steps, total_steps, warmup_steps, min_lr_ratio=0.1)
      for group in optimizer.param_groups:
        group["lr"] = current_lr
      if args.grad_clip > 0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], args.grad_clip,
        )
      scaler.step(optimizer)
      scaler.update()
      optimizer.zero_grad(set_to_none=True)
      opt_steps += 1

    while next_milestone is not None and tokens_seen >= min(next_milestone, effective_budget):
      checkpoint = f"jeb_electra_{next_milestone}.pt"
      atomic_save(model.discriminator_state_dict(), checkpoint)
      print(f"Saved {checkpoint} after {tokens_seen:,} tokens", flush=True)
      next_milestone = next(milestones, None)

    if micro_batches % args.log_every == 0:
      if device.type == "cuda":
        torch.cuda.synchronize(device)
      elif device.type == "mps":
        torch.mps.synchronize()
      now = perf_counter()
      interval_seconds = now - interval_start
      steps = micro_batches - interval_micro
      tokens_per_second = (tokens_seen - interval_tokens) / interval_seconds
      memory = ""
      if device.type == "cuda":
        allocated = torch.cuda.memory_allocated() / 2**30
        reserved = torch.cuda.memory_reserved() / 2**30
        peak = torch.cuda.max_memory_allocated(device) / 2**30
        total = torch.cuda.get_device_properties(device).total_memory / 2**30
        memory = (
            f", CUDA alloc={allocated:.2f} GiB, res={reserved:.2f}/{total:.2f} GiB, "
            f"peak={peak:.2f} GiB"
        )
        torch.cuda.reset_peak_memory_stats(device)
      print(
          f"{tokens_seen:,}/{token_budget:,} tokens: "
          f"loss={interval_loss.item() / steps:.4f} "
          f"(mlm={interval_mlm.item() / steps:.3f}, rtd={interval_rtd.item() / steps:.4f}, "
          f"rtd_acc={interval_rtd_acc.item() / steps:.2%}, gen_acc={interval_gen_acc.item() / steps:.2%}), "
          f"lr={current_lr:.2e}, tokens/s={tokens_per_second:,.0f}, "
          f"elapsed={now - training_start:.1f}s{memory}",
          flush=True,
      )
      interval_loss.zero_()
      interval_mlm.zero_()
      interval_rtd.zero_()
      interval_rtd_acc.zero_()
      interval_gen_acc.zero_()
      interval_start = perf_counter()
      interval_tokens = tokens_seen
      interval_micro = micro_batches

    if reached_budget:
      break

  if not micro_batches:
    raise RuntimeError("FineWeb stream produced no full training chunks")
  if device.type == "cuda":
    torch.cuda.synchronize(device)
  elif device.type == "mps":
    torch.mps.synchronize()
  elapsed = perf_counter() - training_start
  print(
      f"Finished: {tokens_seen:,} tokens ({opt_steps:,} steps), "
      f"average loss = {total_loss.item() / micro_batches:.4f}, "
      f"elapsed = {elapsed:.1f}s, average tokens/s = {tokens_seen / elapsed:,.0f}",
      flush=True,
  )
  if next_milestone is not None:
    raise RuntimeError(f"FineWeb stream ended before checkpoint milestone {next_milestone:,}")

  atomic_save(model.discriminator_state_dict(), args.output)


if __name__ == "__main__":
  main()
