import torch
from transformers import AutoTokenizer, AutoModel

model_name = "answerdotai/ModernBERT-base"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

text = "The customer received a new laptop."

inputs = tokenizer(text, return_tensors="pt")

print("Tokens:")
print(tokenizer.convert_ids_to_tokens(inputs["input_ids"][0]))

with torch.no_grad():
    outputs = model(**inputs)

print("\nInput shape:")
print(inputs["input_ids"].shape)

print("\nOutput shape:")
print(outputs.last_hidden_state.shape)

tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

for i, token in enumerate(tokens):
    vector = outputs.last_hidden_state[0, i]

    print(
        f"{token:15} "
        f"mean={vector.mean():8.4f} "
        f"std={vector.std():8.4f}"
    )