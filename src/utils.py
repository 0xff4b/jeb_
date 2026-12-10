"""Shared runtime utilities for device selection, scheduling, and atomic checkpointing."""

import math
from pathlib import Path

import torch


def resolve_device(preference: str = "auto") -> torch.device:
  if preference != "auto":
    return torch.device(preference)
  if torch.cuda.is_available():
    return torch.device("cuda")
  if torch.backends.mps.is_available():
    return torch.device("mps")
  return torch.device("cpu")


def configure_torch_backends(device: torch.device) -> None:
  if device.type == "cuda":
    torch.set_float32_matmul_precision("high")


def cosine_warmup_multiplier(
    step: int,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.1,
) -> float:
  if warmup_steps > 0 and step < warmup_steps:
    return (step + 1) / warmup_steps
  if total_steps <= warmup_steps:
    return 1.0
  progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
  cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
  return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def atomic_save(payload, path: str | Path) -> None:
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  temporary = path.with_name(path.name + ".tmp")
  try:
    torch.save(payload, temporary)
    temporary.replace(path)
  finally:
    temporary.unlink(missing_ok=True)
