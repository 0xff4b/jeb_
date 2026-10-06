from src.jeb import Jeb
from src.config import JebConfig
from transformers import AutoTokenizer
import torch


device = (
    torch.device("cuda")
    if torch.cuda.is_available()
    else torch.device("mps")
    if torch.backends.mps.is_available()
    else torch.device("cpu")
)

tokenizer = AutoTokenizer.from_pretrained(
    "answerdotai/ModernBERT-base"
)

config = JebConfig(
    vocab_size=len(tokenizer),
)

model = Jeb(config).to(device)

model.load_state_dict(
    torch.load(
        "jeb_mlm.pt",
        map_location=device,
    )
)

model.eval()


text = "The sky is [MASK]."

inputs = tokenizer(
    text,
    return_tensors="pt",
)

input_ids = inputs["input_ids"].to(device)
attention_mask = inputs["attention_mask"].to(device)

mask_position = (
    input_ids[0] == tokenizer.mask_token_id
).nonzero(as_tuple=True)[0].item()


with torch.no_grad():
  logits = model(
      input_ids,
      attention_mask,
  )


mask_logits = logits[0, mask_position]

top_k = 10
values, indices = torch.topk(mask_logits, top_k)

print(f"\nInput: {text}\n")
print("Predictions:")

for value, index in zip(values, indices):
  token = tokenizer.decode(
      [index],
      clean_up_tokenization_spaces=False,
  )
  print(f"{token!r:20} {value.item():.3f}")
