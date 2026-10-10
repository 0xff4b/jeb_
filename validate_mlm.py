"""Evaluate a saved Jeb checkpoint on explicitly supplied held-out text."""

import argparse
from itertools import islice

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from src.config import JebConfig
from src.dataset import load_dataset, load_hf_dataset
from src.jeb import Jeb
from src.masking import mask_tokens


def evaluate(model, loader, mask_token_id, vocab_size, device,
             max_batches=100, seed=42):
    """Report token-weighted MLM metrics using repeatable CPU 80/10/10 masking."""
    if max_batches <= 0:
        raise ValueError("max_batches must be positive")
    device = torch.device(device)
    was_training = model.training
    model.eval()
    loss_sum = 0.0
    correct = 0
    targets_seen = 0
    mask_correct = 0
    mask_targets = 0
    batches = 0
    tokens = 0
    try:
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.random.default_generator.manual_seed(seed)
            for batch in islice(loader, max_batches):
                ids = batch["input_ids"].cpu()
                special = batch["special_tokens_mask"].cpu().bool()
                attention = batch["attention_mask"].cpu()
                special = special | (attention == 0)
                masked, labels = mask_tokens(
                    ids, special, mask_token_id, vocab_size,
                )
                selected = labels != -100
                count = selected.sum().item()
                batches += 1
                tokens += attention.sum().item()
                if not count:
                    continue
                targets = labels[selected].to(device)
                logits = model(
                    masked.to(device), attention.to(device),
                    prediction_mask=selected.to(device),
                ).float()
                loss = F.cross_entropy(logits, targets, reduction="sum")
                if not torch.isfinite(loss).item():
                    raise RuntimeError("Validation produced a non-finite loss")
                hits = logits.argmax(dim=-1) == targets
                actual_masks = (masked[selected] == mask_token_id).to(device)
                loss_sum += loss.item()
                correct += hits.sum().item()
                targets_seen += count
                mask_correct += hits[actual_masks].sum().item()
                mask_targets += actual_masks.sum().item()
    finally:
        model.train(was_training)
    if not targets_seen:
        raise RuntimeError("Validation data produced no maskable prediction targets")
    return {
        "batches": batches,
        "tokens": tokens,
        "prediction_targets": targets_seen,
        "mlm_loss": loss_sum / targets_seen,
        "target_accuracy": correct / targets_seen,
        "mask_token_targets": mask_targets,
        "mask_token_accuracy": mask_correct / mask_targets if mask_targets else None,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text-file", help="Held-out UTF-8 text, one document per line")
    source.add_argument("--dataset", help="Hugging Face dataset ID")
    parser.add_argument("--dataset-name", help="Hugging Face dataset configuration")
    parser.add_argument("--split", help="Explicit held-out Hugging Face split")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--checkpoint", default="jeb_mlm.pt")
    parser.add_argument("--tokenizer", default="answerdotai/ModernBERT-base")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-batches", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    args = parser.parse_args(argv)
    if args.batch_size <= 0 or args.max_batches <= 0:
        parser.error("--batch-size and --max-batches must be positive")
    if args.dataset and not args.split:
        parser.error("--dataset requires an explicit --split containing held-out data")
    if args.text_file and (args.split or args.dataset_name):
        parser.error("--split and --dataset-name require --dataset")
    return args


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device if args.device != "auto" else (
        "cuda" if torch.cuda.is_available() else
        "mps" if torch.backends.mps.is_available() else "cpu"
    ))
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    config = JebConfig(vocab_size=len(tokenizer))
    model = Jeb(config)
    model.load_state_dict(torch.load(
        args.checkpoint, map_location="cpu", weights_only=True,
    ))
    model.to(device)
    if args.text_file:
        loader = load_dataset(
            args.text_file, tokenizer, config.max_seq_len,
            args.batch_size, shuffle=False,
        )
    else:
        loader = load_hf_dataset(
            args.dataset, tokenizer, config.max_seq_len, args.batch_size,
            name=args.dataset_name, split=args.split,
            text_column=args.text_column, shuffle=False,
            max_tokens=args.max_batches * args.batch_size * config.max_seq_len,
        )
    print(f"Checkpoint: {args.checkpoint}; device: {device}; precision: FP32; seed: {args.seed}")
    print("Data must be excluded from training; this script cannot verify non-overlap.")
    metrics = evaluate(
        model, loader, tokenizer.mask_token_id, len(tokenizer), device,
        max_batches=args.max_batches, seed=args.seed,
    )
    print(f"Batches: {metrics['batches']}; non-padding tokens: {metrics['tokens']:,}; "
          f"prediction targets: {metrics['prediction_targets']:,}")
    print(f"MLM loss (80/10/10 targets): {metrics['mlm_loss']:.4f}")
    print(f"Accuracy (all prediction targets): {metrics['target_accuracy']:.2%}")
    mask_accuracy = metrics['mask_token_accuracy']
    print("Accuracy ([MASK] positions only): " + (
        f"{mask_accuracy:.2%}" if mask_accuracy is not None else "N/A"
    ))


if __name__ == "__main__":
    main()
