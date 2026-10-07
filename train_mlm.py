from contextlib import nullcontext
from time import perf_counter

import torch
import torch.nn as nn
from transformers import AutoTokenizer

from src.config import JebConfig
from src.dataset import load_hf_dataset
from src.jeb import Jeb
from src.masking import mask_tokens
from src.precision import cuda_autocast_dtype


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

token_budget = 500_000_000  # <-------
loader = load_hf_dataset(
    "HuggingFaceFW/fineweb",
    tokenizer,
    max_length=config.max_seq_len,
    batch_size=32, # <-------
    name="sample-10BT",
    max_tokens=token_budget,
    shuffle=False
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-4,
)

amp_dtype = cuda_autocast_dtype(device)
scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
print(f"training precision: {amp_dtype or torch.float32}")

loss_fn = nn.CrossEntropyLoss()

model.train()

total_loss = 0.0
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
  input_ids = batch["input_ids"].to(device)
  attention_mask = batch["attention_mask"].to(device)
  special_tokens_mask = batch["special_tokens_mask"].to(device)

  masked_input_ids, labels = mask_tokens(
      input_ids,
      special_tokens_mask,
      tokenizer.mask_token_id,
  )

  prediction_mask = labels != -100
  with (torch.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None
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

  optimizer.zero_grad()
  scaler.scale(loss).backward()
  scaler.step(optimizer)
  scaler.update()

  total_loss += loss.item()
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
      total = torch.cuda.get_device_properties(device).total_memory / 2**30

      memory = (
          f", CUDA allocated = {allocated:.2f} GiB"
          f", reserved = {reserved:.2f} GiB"
          f" / {total:.2f} GiB"
      )

    print(
        f"{tokens_seen:,}/{token_budget:,} tokens: "
        f"loss = {total_loss / batches:.4f}, "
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
    f"Finished: {tokens_seen:,} tokens, average loss = {total_loss / batches:.4f}, "
    f"elapsed = {elapsed:.1f}s, average tokens/s = {tokens_seen / elapsed:,.0f}, "
    f"average s/batch = {elapsed / batches:.3f}"
)


state_dict = {
    key: value.detach().cpu()
    for key, value in model.state_dict().items()
}

torch.save(state_dict, "jeb_mlm.pt")
