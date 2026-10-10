"""CUDA MLM batch calibration using timed, disposable training steps."""

from contextlib import nullcontext
import gc
from time import perf_counter

import torch
import torch.nn.functional as F

from src.masking import mask_tokens


def _probe_batch_size(model, optimizer, device, batch_size, seq_len,
                      vocab_size, mask_token_id, amp_dtype, memory_budget,
                      warmup_steps=2, timed_steps=3):
  probe_optimizer = None
  ids = special = attention = masked = labels = prediction = logits = loss = None
  try:
    # Zero LR keeps weights unchanged while allocating real AdamW state and
    # exercising the same optimizer kernels as training.
    groups = [dict(group, lr=0.0) for group in optimizer.param_groups]
    probe_optimizer = torch.optim.AdamW(groups)
    scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16,
                                 init_scale=1.0)
    ids = torch.randint(vocab_size, (batch_size, seq_len), device=device)
    special = torch.zeros_like(ids, dtype=torch.bool)
    attention = torch.ones_like(ids)
    if device.type == "cuda":
      torch.cuda.reset_peak_memory_stats(device)
    start = None
    for step in range(warmup_steps + timed_steps):
      if step == warmup_steps:
        if device.type == "cuda":
          torch.cuda.synchronize(device)
        start = perf_counter()
      probe_optimizer.zero_grad(set_to_none=True)
      # Probe extra targets to allow for fluctuations in MLM logit allocation.
      masked, labels = mask_tokens(ids, special, mask_token_id, vocab_size,
                                   mask_probability=0.20)
      prediction = labels != -100
      with (torch.autocast(device.type, dtype=amp_dtype)
            if amp_dtype is not None else nullcontext()):
        logits = model(masked, attention, prediction_mask=prediction)
        loss = F.cross_entropy(logits.float(), labels[prediction])
      scaler.scale(loss).backward()
      scaler.step(probe_optimizer)
      scaler.update()
      masked = labels = prediction = logits = loss = None
    if device.type == "cuda":
      torch.cuda.synchronize(device)
      peak = torch.cuda.max_memory_reserved(device)
      if peak > memory_budget:
        return None
    elapsed = perf_counter() - start
    return batch_size * seq_len * timed_steps / elapsed
  except torch.cuda.OutOfMemoryError:
    return None
  finally:
    optimizer.zero_grad(set_to_none=True)
    probe_optimizer = None
    ids = special = attention = masked = labels = prediction = logits = loss = None
    gc.collect()
    if device.type == "cuda":
      torch.cuda.empty_cache()


def calibrate_batch_size(model, optimizer, device, *, seq_len, vocab_size,
                         mask_token_id, amp_dtype=None, memory_margin=0.10,
                         max_batch_size=1024, fallback_batch_size=32):
  """Choose a near-peak-throughput CUDA batch within a VRAM safety budget.

  Call before training with a fresh AdamW optimizer and no existing gradients.
  Other devices retain the supplied fallback. CUDA probes do not consume data
  or modify model weights, optimizer state, random state, or module modes.
  """
  if not 0 < memory_margin < 1:
    raise ValueError("memory_margin must be between 0 and 1")
  if min(seq_len, vocab_size, max_batch_size, fallback_batch_size) < 1:
    raise ValueError("sequence, vocabulary, and batch sizes must be positive")
  if not 0 <= mask_token_id < vocab_size:
    raise ValueError("mask_token_id must be inside the vocabulary")
  if device.type != "cuda":
    return fallback_batch_size
  if not isinstance(optimizer, torch.optim.AdamW):
    raise TypeError("CUDA calibration requires an AdamW optimizer")
  if optimizer.state or any(p.grad is not None for p in model.parameters()):
    raise ValueError("calibrate before training, with a fresh optimizer and no gradients")

  torch.cuda.synchronize(device)
  torch.cuda.empty_cache()
  free, total = torch.cuda.mem_get_info(device)
  baseline = torch.cuda.memory_reserved(device)
  reserve = max(int(total * memory_margin), 256 * 2**20)
  memory_budget = baseline + free - reserve
  modes = [(module, module.training) for module in model.modules()]
  measurements = {}
  index = device.index if device.index is not None else torch.cuda.current_device()

  def probe(size):
    speed = _probe_batch_size(model, optimizer, device, size, seq_len,
                              vocab_size, mask_token_id, amp_dtype, memory_budget)
    if speed is not None:
      measurements[size] = speed
      print(f"batch calibration: {size} sequences, {speed:,.0f} synthetic tokens/s")
    else:
      print(f"batch calibration: {size} sequences exceeds VRAM budget")
    return speed is not None

  try:
    model.train()
    with torch.random.fork_rng(devices=[index]):
      torch.random.default_generator.manual_seed(42)
      with torch.cuda.device(device):
        torch.cuda.manual_seed(42)
      if memory_budget <= baseline or not probe(1):
        raise RuntimeError("Even batch size 1 does not fit with the CUDA VRAM margin")
      low = 1
      high = 2
      while high <= max_batch_size and probe(high):
        low = high
        high *= 2
      high = min(high, max_batch_size + 1)
      while high - low > 1:
        middle = (low + high) // 2
        if probe(middle):
          low = middle
        else:
          high = middle
      # Compare smaller batches too: the largest batch is not always fastest.
      for size in sorted({max(1, low // 4), max(1, low // 2), low}):
        if size not in measurements:
          probe(size)
      best_speed = max(measurements.values())
      selected = min(size for size, speed in measurements.items()
                     if speed >= best_speed * 0.95)
      print(f"calibrated batch size: {selected} (largest safe: {low}, "
            f"VRAM reserve: {reserve / 2**30:.2f} GiB)")
      return selected
  finally:
    for module, training in modes:
      module.training = training
    torch.cuda.reset_peak_memory_stats(device)
