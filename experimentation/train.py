import json

import torch
import torch.nn as nn

from transformers import (
    AutoTokenizer,
    AutoModel,
)

from experimentation.jeb import DecisionHead


# ============================================================
# Device
# ============================================================

device = torch.device(
    "mps"
    if torch.backends.mps.is_available()
    else "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("Using:", device)


# ============================================================
# Load cached training embeddings
# ============================================================

data = torch.load(
    "data/v2/train_marker_embeddings.pt",
    map_location="cpu",
)

embeddings = data["embeddings"]
targets = data["targets"]
option_counts = data["option_counts"]

print(
    "Training examples:",
    len(embeddings)
)


# ============================================================
# Tokenizer
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(
    "answerdotai/ModernBERT-base"
)

marker_token = tokenizer.mask_token
marker_token_id = tokenizer.mask_token_id

print(
    "Marker token:",
    repr(marker_token)
)

print(
    "Marker token ID:",
    marker_token_id
)


# ============================================================
# Encoder
# ============================================================

encoder = AutoModel.from_pretrained(
    "answerdotai/ModernBERT-base"
).to(device)

# Completely frozen.

for parameter in encoder.parameters():
    parameter.requires_grad = False

encoder.eval()


# ============================================================
# Decision head
# ============================================================

head = DecisionHead().to(device)


# ============================================================
# Evaluation dataset
# ============================================================

eval_dataset = []

with open(
    "data/v2/eval_half.jsonl",
    "r",
    encoding="utf-8",
) as f:

    for line in f:
        eval_dataset.append(
            json.loads(line)
        )


print(
    "Evaluation examples:",
    len(eval_dataset)
)


# ============================================================
# Candidate formatting
# ============================================================

def build_candidate_text(option):

    text = option["name"]

    if option["description"] is not None:

        text += (
            f": {option['description']}"
        )

    return text


# ============================================================
# Full decision text
# ============================================================

def build_text(example, option):

    candidate_text = build_candidate_text(
        option
    )

    return f"""State:
{example["state"]}

Question:
{example["question"]}

{marker_token}
{candidate_text}"""


# ============================================================
# Extract marker hidden state
# ============================================================

def get_marker_embedding(
    outputs,
    input_ids,
):

    hidden = outputs.last_hidden_state

    marker_positions = (
        input_ids == marker_token_id
    )

    counts = (
        marker_positions.sum(dim=1)
    )

    if not torch.all(counts == 1):

        raise RuntimeError(
            "Expected exactly one marker "
            "token per sequence."
        )

    return hidden[
        marker_positions
    ]


# ============================================================
# Optimizer
# ============================================================

optimizer = torch.optim.AdamW(
    head.parameters(),
    lr=0.001,
)

criterion = nn.CrossEntropyLoss()


# ============================================================
# Training
# ============================================================

def train_run():

    epochs = 32
    batch_size = 32

    for epoch in range(epochs):

        head.train()

        total_loss = 0
        total_correct = 0
        total_examples = 0
        num_batches = 0

        for start in range(
            0,
            len(embeddings),
            batch_size,
        ):

            end = start + batch_size

            batch_embeddings = (
                embeddings[start:end]
            )

            batch_targets = (
                targets[start:end]
            )

            batch_option_counts = (
                option_counts[start:end]
            )

            # ------------------------------------------------
            # Flatten all candidates in this batch
            # ------------------------------------------------

            flat_embeddings = torch.cat(
                batch_embeddings,
                dim=0,
            ).to(device)

            # ------------------------------------------------
            # Score every candidate
            # ------------------------------------------------

            flat_logits = head(
                flat_embeddings
            )

            # ------------------------------------------------
            # Reconstruct one row per question
            # ------------------------------------------------

            max_options = max(
                batch_option_counts
            )

            logits = torch.full(
                (
                    len(batch_embeddings),
                    max_options,
                ),
                float("-inf"),
                device=device,
            )

            offset = 0

            for i, num_options in enumerate(
                batch_option_counts
            ):

                logits[
                    i,
                    :num_options,
                ] = flat_logits[
                    offset:
                    offset + num_options
                ]

                offset += num_options

            # ------------------------------------------------
            # Targets
            # ------------------------------------------------

            batch_targets = torch.tensor(
                batch_targets,
                device=device,
            )

            # ------------------------------------------------
            # Loss
            # ------------------------------------------------

            loss = criterion(
                logits,
                batch_targets,
            )

            # ------------------------------------------------
            # Accuracy
            # ------------------------------------------------

            predictions = torch.argmax(
                logits,
                dim=1,
            )

            total_correct += (
                predictions
                == batch_targets
            ).sum().item()

            total_examples += (
                len(batch_targets)
            )

            # ------------------------------------------------
            # Backprop
            # ------------------------------------------------

            optimizer.zero_grad()

            loss.backward()

            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = (
            total_loss
            / num_batches
        )

        accuracy = (
            total_correct
            / total_examples
        )

        print(
            f"Epoch {epoch + 1}: "
            f"Avg Loss: {avg_loss:.4f} "
            f"Train Accuracy: {accuracy:.4f}"
        )


# ============================================================
# Evaluation
# ============================================================

def eval_run():

    head.eval()

    correct = 0

    with torch.no_grad():

        for example in eval_dataset:

            # ------------------------------------------------
            # Build one sequence per candidate
            # ------------------------------------------------

            texts = [
                build_text(
                    example,
                    option,
                )
                for option in example["options"]
            ]

            # ------------------------------------------------
            # Tokenize
            # ------------------------------------------------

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

            # ------------------------------------------------
            # Frozen ModernBERT
            # ------------------------------------------------

            outputs = encoder(
                **inputs
            )

            # ------------------------------------------------
            # Extract marker representation
            # ------------------------------------------------

            marker_embeddings = (
                get_marker_embedding(
                    outputs,
                    inputs["input_ids"],
                )
            )

            # ------------------------------------------------
            # Score candidates
            # ------------------------------------------------

            logits = head(
                marker_embeddings
            )

            prediction = torch.argmax(
                logits
            ).item()

            # ------------------------------------------------
            # Target
            # ------------------------------------------------

            target = next(
                i
                for i, option in enumerate(
                    example["options"]
                )
                if option["name"]
                == example["label"]
            )

            if prediction == target:
                correct += 1

    accuracy = (
        correct
        / len(eval_dataset)
    )

    print()
    print("Evaluation")
    print("----------")
    print(
        "Correct:",
        correct,
    )
    print(
        "Total:",
        len(eval_dataset),
    )
    print(
        "Accuracy:",
        accuracy,
    )


# ============================================================
# Main
# ============================================================

def main():

    train_run()

    eval_run()


main()