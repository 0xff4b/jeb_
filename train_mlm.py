import argparse
from contextlib import nullcontext
import math
import os
from pathlib import Path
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


parser = argparse.ArgumentParser(description="Train the Jeb masked language model.")
parser.add_argument(
    "--token-budget", type=positive_int, default=500_000_000,
    help="training token budget (default: 500000000)",
)
parser.add_argument(
    "--batch-size", type=positive_int, default=32,
    help="sequences per batch (default: 32)",
)
parser.add_argument(
    "--lr", type=positive_float, default=8e-4,
    help="peak learning rate (default: 8e-4)",
)
parser.add_argument(
    "--weight-decay", type=float, default=0.05,
    help="decoupled weight decay on 2D weights (default: 0.05)",
)
parser.add_argument(
    "--warmup-ratio", type=float, default=0.03,
    help="fraction of total steps for linear LR warmup (default: 0.03)",
)
parser.add_argument(
    "--mask-prob", type=unit_interval_float, default=0.30,
    help="fraction of maskable tokens selected for MLM (default: 0.30)",
)
parser.add_argument(
    "--grad-clip", type=float, default=1.0,
    help="max gradient norm; 0 disables clipping (default: 1.0)",
)
parser.add_argument(
    "--checkpoint-at", type=positive_int, action="append", default=[], metavar="TOKENS",
    help="save model weights at this token milestone (repeatable)",
)
args = parser.parse_args()
if any(tokens > args.token_budget for tokens in args.checkpoint_at):
  parser.error("--checkpoint-at cannot exceed --token-budget")
if len(set(args.checkpoint_at)) != len(args.checkpoint_at):
  parser.error("--checkpoint-at milestones must be distinct")
if args.weight_decay < 0 or not math.isfinite(args.weight_decay):
  parser.error("--weight-decay must be non-negative")
if not (0.0 <= args.warmup_ratio < 1.0):
  parser.error("--warmup-ratio must be in [0, 1)")
if args.grad_clip < 0 or not math.isfinite(args.grad_clip):
  parser.error("--grad-clip must be non-negative")

# Variable-sized MLM logits benefit from expandable CUDA allocator segments.
if "PYTORCH_ALLOC_CONF" not in os.environ:
  os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
from transformers import AutoTokenizer

from src.config import JebConfig
from src.dataset import load_hf_dataset
from src.jeb import Jeb
from src.masking import mask_tokens
from src.precision import autocast_dtype


device = (
    torch.device("mps")
    if torch.backends.mps.is_available()
    else torch.device("cuda")
    if torch.cuda.is_available()
    else torch.device("cpu")
)
print("using device: ", device)

tokenizer = AutoTokenizer.from_pretrained(
    "answerdotai/ModernBERT-base"
)

config = JebConfig(
    vocab_size=len(tokenizer),
)

model = Jeb(config).to(device)

token_budget = args.token_budget
batch_size = args.batch_size
# The stream rounds its budget down to full sequences.
effective_budget = token_budget // config.max_seq_len * config.max_seq_len
milestones = iter(sorted(args.checkpoint_at))
next_milestone = next(milestones, None)


def save_weights(path):
  path = Path(path)
  temporary = path.with_name(path.name + ".tmp")
  state_dict = {key: value.detach().cpu() for key, value in model.state_dict().items()}
  try:
    torch.save(state_dict, temporary)
    temporary.replace(path)
  finally:
    temporary.unlink(missing_ok=True)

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

total_steps = max(1, math.ceil((effective_budget // config.max_seq_len) / batch_size))
warmup_steps = int(total_steps * args.warmup_ratio)
min_lr_ratio = 0.1


def lr_multiplier(step: int) -> float:
  if warmup_steps > 0 and step < warmup_steps:
    return (step + 1) / warmup_steps
  if total_steps <= warmup_steps:
    return 1.0
  progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
  cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
  return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


amp_dtype = autocast_dtype(device)
scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)
print(
    f"training precision: {amp_dtype or torch.float32}, "
    f"peak lr: {args.lr:g}, warmup steps: {warmup_steps}/{total_steps}, "
    f"mask prob: {args.mask_prob:.2f}"
)

loader = load_hf_dataset(
    "HuggingFaceFW/fineweb",
    tokenizer,
    max_length=config.max_seq_len,
    batch_size=batch_size,
    name="sample-10BT",
    max_tokens=token_budget,
    shuffle=True,
)

loss_fn = nn.CrossEntropyLoss()

model.train()

total_loss = torch.zeros((), device=device)
interval_loss = torch.zeros((), device=device)
batches = 0
tokens_seen = 0

if device.type == "cuda":
  torch.cuda.synchronize(device)
elif device.type == "mps":
  torch.mps.synchronize()

# Wall-clock intervals include data loading, transfers, and training.
training_start = perf_counter()
interval_start = training_start
interval_tokens = 0
interval_batches = 0

for batch in loader:
  current_lr = args.lr * lr_multiplier(batches)
  for group in optimizer.param_groups:
    group["lr"] = current_lr
  optimizer.zero_grad(set_to_none=True)
  # Mask on CPU for MPS to avoid tensor-dependent host synchronization.
  masking_device = torch.device("cpu") if device.type == "mps" else device
  input_ids = batch["input_ids"].to(masking_device)
  special_tokens_mask = batch["special_tokens_mask"].to(masking_device)
  attention_mask = batch["attention_mask"].to(device)

  masked_input_ids, labels = mask_tokens(
      input_ids,
      special_tokens_mask,
      tokenizer.mask_token_id,
      vocab_size=len(tokenizer),
      mask_probability=args.mask_prob,
  )
  masked_input_ids = masked_input_ids.to(device)
  labels = labels.to(device)

  prediction_mask = labels != -100
  with (torch.autocast(device.type, dtype=amp_dtype) if amp_dtype is not None
        else nullcontext()):
    logits = model(
        masked_input_ids,
        attention_mask,
        prediction_mask=prediction_mask,
    )

    loss = loss_fn(
        logits.float(),
        labels[prediction_mask],
    )

  scaler.scale(loss).backward()
  if args.grad_clip > 0:
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
  scaler.step(optimizer)
  scaler.update()

  loss_detached = loss.detach()
  total_loss += loss_detached
  interval_loss += loss_detached
  del logits, loss, loss_detached
  batches += 1
  tokens_seen += input_ids.numel()
  while next_milestone is not None and tokens_seen >= min(next_milestone, effective_budget):
    checkpoint = f"jeb_mlm_{next_milestone}.pt"
    save_weights(checkpoint)
    print(f"Saved {checkpoint} after {tokens_seen:,} tokens", flush=True)
    next_milestone = next(milestones, None)
  if batches % 100 == 0:
    if device.type == "cuda":
      torch.cuda.synchronize(device)
    elif device.type == "mps":
      torch.mps.synchronize()
    now = perf_counter()
    interval_seconds = now - interval_start
    interval_steps = batches - interval_batches
    tokens_per_second = (tokens_seen - interval_tokens) / interval_seconds
    seconds_per_batch = interval_seconds / interval_steps
    memory = ""

    if device.type == "mps":
      allocated = torch.mps.current_allocated_memory() / 2**30
      driver = torch.mps.driver_allocated_memory() / 2**30
      memory = (
          f", MPS tensors = {allocated:.2f} GiB"
          f", driver = {driver:.2f} GiB"
      )

    elif device.type == "cuda":
      allocated = torch.cuda.memory_allocated() / 2**30
      reserved = torch.cuda.memory_reserved() / 2**30
      peak = torch.cuda.max_memory_allocated(device) / 2**30
      total = torch.cuda.get_device_properties(device).total_memory / 2**30

      memory = (
          f", CUDA allocated = {allocated:.2f} GiB"
          f", reserved = {reserved:.2f} GiB"
          f" / {total:.2f} GiB"
          f", peak allocated = {peak:.2f} GiB"
      )
      torch.cuda.reset_peak_memory_stats(device)

    print(
        f"{tokens_seen:,}/{token_budget:,} tokens: "
        f"loss = {interval_loss.item() / interval_steps:.4f} "
        f"(avg {total_loss.item() / batches:.4f}), "
        f"lr = {current_lr:.2e}, "
        f"tokens/s = {tokens_per_second:,.0f}, "
        f"s/batch = {seconds_per_batch:.3f}, "
        f"elapsed = {now - training_start:.1f}s{memory}"
    )
    interval_loss.zero_()
    interval_start = perf_counter()
    interval_tokens = tokens_seen
    interval_batches = batches

if not batches:
  raise RuntimeError("FineWeb stream produced no full training chunks")
if device.type == "cuda":
  torch.cuda.synchronize(device)
elif device.type == "mps":
  torch.mps.synchronize()
elapsed = perf_counter() - training_start
print(
    f"Finished: {tokens_seen:,} tokens, average loss = {total_loss.item() / batches:.4f}, "
    f"elapsed = {elapsed:.1f}s, average tokens/s = {tokens_seen / elapsed:,.0f}, "
    f"average s/batch = {elapsed / batches:.3f}"
)


if next_milestone is not None:
  raise RuntimeError(f"FineWeb stream ended before checkpoint milestone {next_milestone:,}")

save_weights("jeb_mlm.pt")
