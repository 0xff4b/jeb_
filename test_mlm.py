import torch
from transformers import AutoTokenizer

from src.config import JebConfig
from src.jeb import Jeb


PROBES = {
    "Basic semantic": [
        ("The sky is [MASK].", "blue"),
        ("The grass is [MASK].", "green"),
        ("The ocean is [MASK].", "blue"),
        ("Fire is [MASK].", "hot"),
        ("Snow is [MASK].", "white"),
        ("A dog has four [MASK].", "legs"),
        ("Birds can [MASK].", "fly"),
        ("Fish live in [MASK].", "water"),
        ("Water freezes at [MASK] degrees.", "0"),
        ("The opposite of hot is [MASK].", "cold"),
        ("The opposite of up is [MASK].", "down"),
        ("Paris is the capital of [MASK].", "France"),
        ("Switzerland is in [MASK].", "Europe"),
    ],
    "Context sensitivity": [
        ("The sky is [MASK].", "blue"),
        ("The ocean is [MASK].", "blue"),
        ("The grass is [MASK].", "green"),
        ("The coal is [MASK].", None),
    ],
    "Lexical/syntactic": [
        ("The customer paid the [MASK] yesterday.", None),
        ("I put the book on the [MASK].", None),
        ("The children are playing in the [MASK].", None),
    ],
}


def report_probe(model, tokenizer, device, text, expected):
    inputs = tokenizer(text, return_tensors="pt")
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)
    mask_position = (
        input_ids[0] == tokenizer.mask_token_id
    ).nonzero(as_tuple=True)[0].item()

    with torch.no_grad():
        logits = model(input_ids, attention_mask)

    mask_logits = logits[0, mask_position].float().cpu()
    probabilities = torch.softmax(mask_logits, dim=-1)
    values, indices = torch.topk(mask_logits, 20)

    print(f"\nInput: {text}")
    print("Top 20 predictions (probabilities over the full vocabulary):")
    for position, (value, index) in enumerate(zip(values, indices), start=1):
        token = tokenizer.decode(
            [index.item()], clean_up_tokenization_spaces=False,
        )
        print(
            f"{position:2}. token={token!r:20} "
            f"logit={value.item():.6f} "
            f"probability={probabilities[index].item():.8e}"
        )

    if expected is not None:
        # Byte-level tokenizers distinguish words preceded by a space.
        expected_ids = tokenizer.encode(" " + expected, add_special_tokens=False)
        if len(expected_ids) != 1:
            print(
                f"Expected answer {expected!r}: token IDs={expected_ids}; "
                "no single-token rank (answer spans multiple tokens)."
            )
            return
        token_id = expected_ids[0]
        token = tokenizer.decode(
            [token_id], clean_up_tokenization_spaces=False,
        )
        rank = 1 + (mask_logits > mask_logits[token_id]).sum().item()
        print(
            f"Expected answer {expected!r}: token={token!r}, "
            f"token_id={token_id}, rank={rank}/{mask_logits.numel()}, "
            f"logit={mask_logits[token_id].item():.6f}, "
            f"probability={probabilities[token_id].item():.8e} "
            "(rank = 1 + number of strictly higher logits)"
        )


def main():
    device = (
        torch.device("cuda")
        if torch.cuda.is_available()
        else torch.device("mps")
        if torch.backends.mps.is_available()
        else torch.device("cpu")
    )
    tokenizer = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base")
    config = JebConfig(vocab_size=len(tokenizer))
    model = Jeb(config).to(device)
    model.load_state_dict(
        torch.load("jeb_mlm.pt", map_location=device, weights_only=True)
    )
    model.eval()
    print(f"Device: {device}; checkpoint: jeb_mlm.pt")
    print("Expected-answer ranks use the token with a leading space.")

    for category, probes in PROBES.items():
        print(f"\n=== {category} ===")
        for text, expected in probes:
            report_probe(model, tokenizer, device, text, expected)


if __name__ == "__main__":
    main()
