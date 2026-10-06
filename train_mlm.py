import torch
import torch.nn as nn
from transformers import AutoTokenizer

from src.config import JebConfig
from src.dataset import load_hf_dataset
from src.jeb import Jeb
from src.masking import mask_tokens


device = (
    torch.device("mps")
    if torch.backends.mps.is_available()
    else torch.device("cuda")
    if torch.cuda.is_available()
    else torch.device("cpu")
)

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
    batch_size=4,
    name="sample-10BT",
    max_tokens=token_budget,
    shuffle=False
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-4,
)

loss_fn = nn.CrossEntropyLoss()

model.train()

total_loss = 0.0
batches = 0
tokens_seen = 0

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
  logits = model(
      masked_input_ids,
      attention_mask,
      prediction_mask=prediction_mask,
  )

  loss = loss_fn(
      logits,
      labels[prediction_mask],
  )

  optimizer.zero_grad()
  loss.backward()
  optimizer.step()

  total_loss += loss.item()
  batches += 1
  tokens_seen += input_ids.numel()
  if batches % 100 == 0:
    memory = ""
    if device.type == "mps":
      allocated = torch.mps.current_allocated_memory() / 2**30
      driver = torch.mps.driver_allocated_memory() / 2**30
      memory = f", MPS tensors = {allocated:.2f} GiB, driver = {driver:.2f} GiB"
    print(f"{tokens_seen:,}/{token_budget:,} tokens: loss = {total_loss / batches:.4f}{memory}")

if not batches:
  raise RuntimeError("FineWeb stream produced no full training chunks")
print(
  f"Finished: {tokens_seen:,} tokens, average loss = {total_loss / batches:.4f}")


state_dict = {
    key: value.detach().cpu()
    for key, value in model.state_dict().items()
}

torch.save(state_dict, "jeb_mlm.pt")
