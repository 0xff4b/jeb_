import torch
from torch.utils.data import Dataset, DataLoader, IterableDataset
from torch.nn.utils.rnn import pad_sequence


class JebDataset(Dataset):
  def __init__(self, texts, tokenizer, max_length):
    encoded = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding=False,
        return_special_tokens_mask=True,
    )

    self.input_ids = [
        torch.tensor(ids, dtype=torch.long)
        for ids in encoded["input_ids"]
    ]

    self.special_tokens_mask = [
        torch.tensor(mask, dtype=torch.bool)
        for mask in encoded["special_tokens_mask"]
    ]

  def __len__(self):
    return len(self.input_ids)

  def __getitem__(self, index):
    return {
        "input_ids": self.input_ids[index],
        "special_tokens_mask": self.special_tokens_mask[index],
    }


class JebStreamingDataset(IterableDataset):
  """Pack streamed documents into full-length MLM sequences."""

  def __init__(self, source, tokenizer, max_length, text_column,
               max_samples=None, max_tokens=None):
    self.source = source
    self.tokenizer = tokenizer
    self.max_length = max_length
    self.text_column = text_column
    self.max_samples = max_samples
    self.max_tokens = max_tokens
    self.epoch = 0

  def __iter__(self):
    # Hugging Face uses the epoch to vary the order of a shuffled stream.
    self.source.set_epoch(self.epoch)
    self.epoch += 1
    documents = 0
    chunks = 0
    buffer = []
    chunk_size = self.max_length - self.tokenizer.num_special_tokens_to_add(
        pair=False,
    )
    separator = self.tokenizer.sep_token_id
    if separator is None:
      separator = self.tokenizer.eos_token_id

    for row in self.source:
      text = row[self.text_column]
      if not isinstance(text, str) or not text.strip():
        continue

      encoded = self.tokenizer(
          text,
          add_special_tokens=False,
          truncation=False,
          padding=False,
      )
      ids = encoded["input_ids"]
      if not ids:
        continue

      # Keep adjacent documents distinct without truncating long ones.
      if documents and separator is not None:
        buffer.append(separator)
      buffer.extend(ids)
      offset = 0
      while len(buffer) - offset >= chunk_size:
        chunk = buffer[offset:offset + chunk_size]
        if hasattr(self.tokenizer, "build_inputs_with_special_tokens"):
          input_ids = self.tokenizer.build_inputs_with_special_tokens(chunk)
        else:
          # ModernBERT's TokenizersBackend has no legacy builder.
          input_ids = [self.tokenizer.cls_token_id, *chunk,
                 self.tokenizer.sep_token_id]
        mask = self.tokenizer.get_special_tokens_mask(
            input_ids, already_has_special_tokens=True,
        )
        yield {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "special_tokens_mask": torch.tensor(mask, dtype=torch.bool),
        }
        chunks += 1
        if self.max_tokens is not None and chunks >= self.max_tokens // self.max_length:
          return
        offset += chunk_size
      if offset:
        buffer = buffer[offset:]

      documents += 1
      if self.max_samples is not None and documents >= self.max_samples:
        break


def collate_batch(batch, pad_token_id):
  input_ids = pad_sequence(
      [item["input_ids"] for item in batch],
      batch_first=True,
      padding_value=pad_token_id,
  )

  special_tokens_mask = pad_sequence(
      [item["special_tokens_mask"] for item in batch],
      batch_first=True,
      padding_value=True,
  )

  attention_mask = (input_ids != pad_token_id).long()

  return {
      "input_ids": input_ids,
      "attention_mask": attention_mask,
      "special_tokens_mask": special_tokens_mask,
  }


def load_dataset(
    path,
    tokenizer,
    max_length,
    batch_size,
    shuffle=True,
):
  with open(path, "r", encoding="utf-8") as f:
    texts = [
        line.strip()
        for line in f
        if line.strip()
    ]

  dataset = JebDataset(
      texts,
      tokenizer,
      max_length,
  )

  return DataLoader(
      dataset,
      batch_size=batch_size,
      shuffle=shuffle,
      collate_fn=lambda batch: collate_batch(
          batch,
          tokenizer.pad_token_id,
      ),
  )


def load_hf_dataset(
        repo_id,
        tokenizer,
        max_length,
        batch_size,
        name=None,
        split="train",
        text_column="text",
        shuffle=True,
        shuffle_buffer_size=1000,
        seed=42,
        max_samples=None,
        max_tokens=None,
):
  """Return MLM batches from a Hugging Face dataset streamed on demand.

  For FineWeb, use repo_id="HuggingFaceFW/fineweb" and
  name="sample-10BT". Documents are tokenized without truncation, packed
  across document boundaries, and yielded as full max_length sequences.
  A trailing incomplete chunk is discarded at the end of each epoch.
  max_samples limits documents read per epoch (not chunks or downloads);
  max_tokens limits tokens emitted in full chunks, counting sequence special
  tokens (rounded down to a multiple of max_length). Without either limit,
  an epoch runs until the remote dataset is exhausted.
  """
  from datasets import load_dataset as hf_load_dataset

  if max_samples is not None and max_samples <= 0:
    raise ValueError("max_samples must be positive")
  if max_tokens is not None and max_tokens < max_length:
    raise ValueError("max_tokens must be at least max_length")
  if max_length <= tokenizer.num_special_tokens_to_add(pair=False):
    raise ValueError("max_length must leave room for text tokens")
  if not hasattr(tokenizer, "build_inputs_with_special_tokens") and (
      tokenizer.num_special_tokens_to_add(pair=False) != 2
      or tokenizer.cls_token_id is None
      or tokenizer.sep_token_id is None
  ):
    raise ValueError("tokenizer must support adding sequence special tokens")
  if shuffle and shuffle_buffer_size <= 0:
    raise ValueError("shuffle_buffer_size must be positive")

  source = hf_load_dataset(
      repo_id,
      name=name,
      split=split,
      streaming=True,
  )
  if shuffle:
    source = source.shuffle(seed=seed, buffer_size=shuffle_buffer_size)

  dataset = JebStreamingDataset(
      source, tokenizer, max_length, text_column, max_samples, max_tokens,
  )
  return DataLoader(
      dataset,
      batch_size=batch_size,
      collate_fn=lambda batch: collate_batch(
          batch,
          tokenizer.pad_token_id,
      ),
  )
