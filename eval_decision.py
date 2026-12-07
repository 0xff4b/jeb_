"""Evaluate a trained JebDecisionModel on HF datasets, JSONL files, or a single probe."""

import argparse

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.decision import JebDecisionModel
from src.decision_data import (
    DecisionDataset,
    HF_DECISION_DATASETS,
    format_candidate_text,
    load_hf_decision_dataset,
    load_jsonl_decision_dataset,
    make_decision_collator,
)
from train_decision import DEFAULT_DATASETS, evaluate_decision


def parse_args(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", default="jeb_decision.pt")
  parser.add_argument(
      "--datasets",
      nargs="+",
      choices=sorted(HF_DECISION_DATASETS),
      default=DEFAULT_DATASETS,
  )
  parser.add_argument("--split", default="validation")
  parser.add_argument("--jsonl", default=None, help="evaluate a local JSONL file instead of HF datasets")
  parser.add_argument("--max-examples", type=int, default=None)
  parser.add_argument("--batch-size", type=int, default=32)
  parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
  # Ad-hoc single decision scoring mode.
  parser.add_argument("--state", default=None, help="state text for a single ad-hoc decision")
  parser.add_argument("--question", default=None, help="question text for a single ad-hoc decision")
  parser.add_argument("--option", action="append", default=[], help="candidate option (repeatable)")
  return parser.parse_args(argv)


def score_single(model: JebDecisionModel, tokenizer, device: torch.device, state: str, question: str, options: list[str]):
  marker_token = tokenizer.mask_token if model.pooling == "marker" else None
  texts = [
      format_candidate_text(state or "", question or "", opt, marker_token=marker_token)
      for opt in options
  ]
  encoded = tokenizer(
      texts,
      padding=True,
      truncation=True,
      max_length=model.config.max_seq_len,
      return_tensors="pt",
  )
  with torch.inference_mode():
    scores = model(
        encoded["input_ids"].to(device),
        encoded["attention_mask"].to(device),
    ).float().cpu()
  probs = torch.softmax(scores, dim=0)
  order = torch.argsort(scores, descending=True).tolist()
  for rank, idx in enumerate(order, start=1):
    print(f"{rank}. score={scores[idx].item():+.4f} prob={probs[idx].item():.2%} | {options[idx]}")


def main(argv=None):
  args = parse_args(argv)
  device = torch.device(args.device if args.device != "auto" else (
      "cuda" if torch.cuda.is_available() else
      "mps" if torch.backends.mps.is_available() else "cpu"
  ))
  payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
  model = JebDecisionModel.from_checkpoint(payload).to(device).eval()
  tokenizer = AutoTokenizer.from_pretrained(payload["tokenizer_name"])
  print(f"Checkpoint: {args.checkpoint}; device: {device}; pooling: {model.pooling}")

  if args.option:
    if len(args.option) < 2:
      raise SystemExit("Provide at least two --option values for ad-hoc scoring.")
    score_single(model, tokenizer, device, args.state or "", args.question or "", args.option)
    return

  if args.jsonl:
    examples = load_jsonl_decision_dataset(args.jsonl, max_examples=args.max_examples)
  else:
    examples = []
    for name in args.datasets:
      examples.extend(load_hf_decision_dataset(name, split=args.split, max_examples=args.max_examples))

  marker_token = tokenizer.mask_token if model.pooling == "marker" else None
  loader = DataLoader(
      DecisionDataset(examples),
      batch_size=args.batch_size,
      shuffle=False,
      collate_fn=make_decision_collator(tokenizer, model.config.max_seq_len, marker_token=marker_token),
  )
  metrics = evaluate_decision(model, loader, device)
  print(
      f"Overall ({metrics['examples']:,} examples): "
      f"loss={metrics['loss']:.4f}, acc={metrics['accuracy']:.2%}, "
      f"MRR={metrics['mrr']:.4f}, margin={metrics['margin']:+.3f}"
  )
  for src, info in metrics["per_source"].items():
    print(f"  {src:16s}: {info['correct']:4d}/{info['total']:<4d} ({info['accuracy']:.2%})")


if __name__ == "__main__":
  main()
