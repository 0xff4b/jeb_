import torch
from transformers import AutoTokenizer, AutoModel

model_name = "answerdotai/ModernBERT-base"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

sentences = [
    "I deposited money at the bank.",
    "I sat down on the river bank.",
]

for text in sentences:
    inputs = tokenizer(text, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)

    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

    print("\nTEXT:", text)
    print("TOKENS:", tokens)

    for i, token in enumerate(tokens):
        if "bank" in token.lower():
            vector = outputs.last_hidden_state[0, i]

            print("BANK VECTOR:")
            print(vector)
            print("shape:", vector.shape)