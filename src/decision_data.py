from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class DecisionExample:
  state: str
  question: str
  options: tuple[str, ...]
  label: int
  source: str


def format_candidate_text(
    state: str,
    question: str,
    option: str,
    marker_token: str | None = None,
) -> str:
  parts = []
  if question and question.strip():
    parts.append(f"Question:\n{question.strip()}")
  if marker_token is not None:
    parts.append(f"{marker_token}\n{option.strip()}")
  else:
    parts.append(f"Option:\n{option.strip()}")
  if state and state.strip():
    parts.append(f"State:\n{state.strip()}")
  return "\n\n".join(parts)


def _index_for_answer_key(labels: list[str], answer_key: str) -> int | None:
  answer_key = str(answer_key).strip()
  if not answer_key:
    return None
  for idx, lab in enumerate(labels):
    if str(lab).strip() == answer_key:
      return idx
  return None


def _convert_commonsense_qa(row: dict) -> DecisionExample | None:
  choices = row["choices"]
  label = _index_for_answer_key(choices["label"], row["answerKey"])
  if label is None:
    return None
  concept = (row.get("question_concept") or "").strip()
  state = f"Topic: {concept}" if concept else ""
  return DecisionExample(
      state=state,
      question=row["question"],
      options=tuple(choices["text"]),
      label=label,
      source="commonsense_qa",
  )


def _convert_arc(row: dict, source: str) -> DecisionExample | None:
  choices = row["choices"]
  label = _index_for_answer_key(choices["label"], row["answerKey"])
  if label is None:
    return None
  return DecisionExample(
      state="",
      question=row["question"],
      options=tuple(choices["text"]),
      label=label,
      source=source,
  )


def _convert_openbookqa(row: dict) -> DecisionExample | None:
  choices = row["choices"]
  label = _index_for_answer_key(choices["label"], row["answerKey"])
  if label is None:
    return None
  return DecisionExample(
      state="",
      question=row["question_stem"],
      options=tuple(choices["text"]),
      label=label,
      source="openbookqa",
  )


def _convert_hellaswag(row: dict) -> DecisionExample | None:
  raw_label = str(row.get("label", "")).strip()
  if not raw_label.isdigit():
    return None
  label = int(raw_label)
  endings = tuple(row["endings"])
  if not (0 <= label < len(endings)):
    return None
  activity = (row.get("activity_label") or "").strip()
  ctx = (row.get("ctx") or "").strip()
  state = f"Activity: {activity}\n{ctx}" if activity else ctx
  return DecisionExample(
      state=state,
      question="Which continuation is most plausible?",
      options=endings,
      label=label,
      source="hellaswag",
  )


def _convert_race(row: dict) -> DecisionExample | None:
  answer_map = {"A": 0, "B": 1, "C": 2, "D": 3}
  label = answer_map.get(str(row.get("answer", "")).strip().upper())
  options = tuple(row["options"])
  if label is None or not (0 <= label < len(options)):
    return None
  return DecisionExample(
      state=(row.get("article") or "").strip(),
      question=(row.get("question") or "").strip(),
      options=options,
      label=label,
      source="race",
  )


def _convert_sciq(row: dict) -> DecisionExample | None:
  correct = (row.get("correct_answer") or "").strip()
  distractors = [
      (row.get(k) or "").strip()
      for k in ("distractor1", "distractor2", "distractor3")
  ]
  if not correct or any(not d for d in distractors):
    return None
  # Deterministic per-question permutation so the correct answer isn't always index 0.
  items = [(correct, True), *((d, False) for d in distractors)]
  q = (row.get("question") or "").strip()
  items.sort(key=lambda pair: hashlib.sha256(f"{q}\0{pair[0]}".encode("utf-8")).digest())
  options = tuple(text for text, _ in items)
  label = next(i for i, (_, is_correct) in enumerate(items) if is_correct)
  return DecisionExample(
      state=(row.get("support") or "").strip(),
      question=q,
      options=options,
      label=label,
      source="sciq",
  )


def _convert_winogrande(row: dict) -> DecisionExample | None:
  raw_ans = str(row.get("answer", "")).strip()
  if raw_ans not in ("1", "2"):
    return None
  return DecisionExample(
      state=(row.get("sentence") or "").strip(),
      question="Which option best fills the blank '_'?",
      options=(str(row["option1"]).strip(), str(row["option2"]).strip()),
      label=int(raw_ans) - 1,
      source="winogrande",
  )


def _convert_boolq(row: dict) -> DecisionExample | None:
  ans = row.get("answer")
  if not isinstance(ans, bool):
    return None
  return DecisionExample(
      state=(row.get("passage") or "").strip(),
      question=(row.get("question") or "").strip(),
      options=("Yes", "No"),
      label=0 if ans else 1,
      source="boolq",
  )


HF_DECISION_DATASETS = {
    "commonsense_qa": ("tau/commonsense_qa", None, _convert_commonsense_qa),
    "arc_easy": ("allenai/ai2_arc", "ARC-Easy", lambda r: _convert_arc(r, "arc_easy")),
    "arc_challenge": (
        "allenai/ai2_arc", "ARC-Challenge", lambda r: _convert_arc(r, "arc_challenge")
    ),
    "openbookqa": ("allenai/openbookqa", "main", _convert_openbookqa),
    "hellaswag": ("Rowan/hellaswag", None, _convert_hellaswag),
    "race": ("ehovy/race", "all", _convert_race),
    "sciq": ("allenai/sciq", None, _convert_sciq),
    "winogrande": ("allenai/winogrande", "winogrande_xl", _convert_winogrande),
    "boolq": ("google/boolq", None, _convert_boolq),
}


def load_hf_decision_dataset(
    name: str,
    split: str = "train",
    max_examples: int | None = None,
) -> list[DecisionExample]:
  if name not in HF_DECISION_DATASETS:
    supported = ", ".join(sorted(HF_DECISION_DATASETS))
    raise ValueError(f"Unknown dataset {name!r}. Supported: {supported}")
  if max_examples is not None and max_examples <= 0:
    raise ValueError("max_examples must be positive")

  from datasets import load_dataset

  repo_id, config_name, converter = HF_DECISION_DATASETS[name]
  dataset = load_dataset(repo_id, config_name, split=split)
  examples: list[DecisionExample] = []
  for row in dataset:
    example = converter(row)
    if example is None or len(example.options) < 2:
      continue
    examples.append(example)
    if max_examples is not None and len(examples) >= max_examples:
      break
  return examples


def load_jsonl_decision_dataset(
    path: str | Path,
    source: str | None = None,
    max_examples: int | None = None,
) -> list[DecisionExample]:
  if max_examples is not None and max_examples <= 0:
    raise ValueError("max_examples must be positive")
  path = Path(path)
  source_name = source or path.stem
  examples: list[DecisionExample] = []
  with path.open("r", encoding="utf-8") as handle:
    for line_num, line in enumerate(handle, start=1):
      line = line.strip()
      if not line:
        continue
      raw = json.loads(line)
      raw_options = raw["options"]
      option_texts: list[str] = []
      option_names: list[str] = []
      for opt in raw_options:
        if isinstance(opt, dict):
          name = str(opt["name"])
          desc = opt.get("description")
          option_names.append(name)
          option_texts.append(f"{name}: {desc}" if desc else name)
        else:
          text = str(opt)
          option_names.append(text)
          option_texts.append(text)

      raw_label = raw["label"]
      if isinstance(raw_label, int):
        label = raw_label
      else:
        try:
          label = option_names.index(str(raw_label))
        except ValueError as exc:
          raise ValueError(
              f"{path}:{line_num}: label {raw_label!r} not found in options"
          ) from exc
      if not (0 <= label < len(option_texts)):
        raise ValueError(f"{path}:{line_num}: label index {label} out of range")

      examples.append(DecisionExample(
          state=str(raw.get("state", "")),
          question=str(raw.get("question", "")),
          options=tuple(option_texts),
          label=label,
          source=source_name,
      ))
      if max_examples is not None and len(examples) >= max_examples:
        break
  return examples


class DecisionDataset(Dataset):
  def __init__(self, examples: list[DecisionExample]):
    self.examples = examples

  def __len__(self) -> int:
    return len(self.examples)

  def __getitem__(self, index: int) -> DecisionExample:
    return self.examples[index]


def make_decision_collator(tokenizer, max_length: int, marker_token: str | None = None):
  def collate(batch: list[DecisionExample]) -> dict:
    texts: list[str] = []
    option_counts: list[int] = []
    targets: list[int] = []
    sources: list[str] = []
    for example in batch:
      option_counts.append(len(example.options))
      targets.append(example.label)
      sources.append(example.source)
      for option in example.options:
        texts.append(format_candidate_text(
            example.state, example.question, option, marker_token=marker_token,
        ))
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    return {
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
        "option_counts": option_counts,
        "targets": torch.tensor(targets, dtype=torch.long),
        "sources": sources,
    }
  return collate
