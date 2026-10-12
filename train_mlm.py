import argparse
from contextlib import nullcontext
import os
from time import perf_counter


def positive_int(value):
  try:
    number = int(value)
  except ValueError:
    raise argparse.ArgumentTypeError("must be a positive integer") from None
  if number <= 0:
    raise argparse.ArgumentTypeError("must be a positive integer")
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
args = parser.parse_args()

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

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-4,
)

amp_dtype = autocast_dtype(device)
scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)
print(f"training precision: {amp_dtype or torch.float32}")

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
  scaler.step(optimizer)
  scaler.update()

  total_loss += loss.detach()
  del logits, loss
  batches += 1
  tokens_seen += input_ids.numel()
  if batches % 100 == 0:
    if device.type == "cuda":
      torch.cuda.synchronize(device)
    elif device.type == "mps":
      torch.mps.synchronize()
    now = perf_counter()
    interval_seconds = now - interval_start
    tokens_per_second = (tokens_seen - interval_tokens) / interval_seconds
    seconds_per_batch = interval_seconds / (batches - interval_batches)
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
        f"loss = {total_loss.item() / batches:.4f}, "
        f"tokens/s = {tokens_per_second:,.0f}, "
        f"s/batch = {seconds_per_batch:.3f}, "
        f"elapsed = {now - training_start:.1f}s{memory}"
    )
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


state_dict = {
    key: value.detach().cpu()
    for key, value in model.state_dict().items()
}

torch.save(state_dict, "jeb_mlm.pt")
