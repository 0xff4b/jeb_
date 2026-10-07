import json

import torch

from transformers import AutoTokenizer, AutoModel


# -----------------------------
# Setup
# -----------------------------

device = torch.device(
    "mps"
    if torch.backends.mps.is_available()
    else "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("Using:", device)


tokenizer = AutoTokenizer.from_pretrained(
    "answerdotai/ModernBERT-base"
)

encoder = AutoModel.from_pretrained(
    "answerdotai/ModernBERT-base"
)

encoder.to(device)
encoder.eval()


# -----------------------------
# Marker
# -----------------------------

marker_token = tokenizer.mask_token
marker_token_id = tokenizer.mask_token_id

print("Marker token:", repr(marker_token))
print("Marker token ID:", marker_token_id)


# -----------------------------
# Load dataset
# -----------------------------

dataset = []

with open(
    "data/v2/train.jsonl",
    "r",
    encoding="utf-8"
) as f:

    for line in f:
        dataset.append(
            json.loads(line)
        )


print(
    "Training examples:",
    len(dataset)
)


# -----------------------------
# Generate embeddings
# -----------------------------

all_embeddings = []
all_targets = []
all_option_counts = []


with torch.no_grad():

    for example_index, example in enumerate(dataset):

        texts = []

        for option in example["options"]:

            option_text = option["name"]

            if option["description"] is not None:

                option_text += (
                    f": {option['description']}"
                )

            texts.append(
                f"""State:
{example["state"]}

Question:
{example["question"]}

{marker_token}
{option_text}"""
            )

        # -----------------------------------------
        # Tokenize all candidates for this example
        # -----------------------------------------

        inputs = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )

        inputs = {
            key: value.to(device)
            for key, value in inputs.items()
        }

        # -----------------------------------------
        # Frozen ModernBERT
        # -----------------------------------------

        outputs = encoder(
            **inputs
        )

        hidden = outputs.last_hidden_state

        # -----------------------------------------
        # Find marker token
        # -----------------------------------------

        marker_positions = (
            inputs["input_ids"]
            == marker_token_id
        )

        marker_counts = (
            marker_positions.sum(dim=1)
        )

        if not torch.all(
            marker_counts == 1
        ):

            raise RuntimeError(
                "Expected exactly one marker "
                "token per candidate."
            )

        # -----------------------------------------
        # Extract marker hidden state
        #
        # [num_options, 768]
        # -----------------------------------------

        embeddings = hidden[
            marker_positions
        ]

        # Move to CPU
        embeddings = embeddings.cpu()

        all_embeddings.append(
            embeddings
        )

        # -----------------------------------------
        # Target
        # -----------------------------------------

        target = next(
            i
            for i, option in enumerate(
                example["options"]
            )
            if option["name"]
            == example["label"]
        )

        all_targets.append(
            target
        )

        # -----------------------------------------
        # Number of candidates
        # -----------------------------------------

        all_option_counts.append(
            len(example["options"])
        )

        # -----------------------------------------
        # Progress
        # -----------------------------------------

        if (
            example_index + 1
        ) % 100 == 0:

            print(
                f"Processed "
                f"{example_index + 1}/"
                f"{len(dataset)}"
            )


# -----------------------------
# Save everything
# -----------------------------

torch.save(
    {
        "embeddings": all_embeddings,
        "targets": all_targets,
        "option_counts": all_option_counts,
    },
    "data/v2/train_marker_embeddings.pt",
)


print()
print("Saved marker embeddings!")
print(
    "File: "
    "data/v2/train_marker_embeddings.pt"
)