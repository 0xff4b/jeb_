import torch
import torch.nn as nn

from src.config import JebConfig
from src.jeb import Jeb


class JebDecisionModel(nn.Module):
  """Cross-encoder decision model: (state + question + candidate) -> scalar score."""

  def __init__(
      self,
      config: JebConfig,
      head_hidden: int = 256,
      pooling: str = "mean",
      marker_token_id: int | None = None,
  ):
    super().__init__()
    if pooling not in ("mean", "marker"):
      raise ValueError(f"Unsupported pooling mode: {pooling!r}")
    if pooling == "marker" and marker_token_id is None:
      raise ValueError("marker_token_id is required when pooling='marker'")

    self.config = config
    self.head_hidden = head_hidden
    self.pooling = pooling
    self.marker_token_id = marker_token_id

    self.encoder = Jeb(config)
    self.decision_head = nn.Sequential(
        nn.RMSNorm(config.hidden_size),
        nn.Linear(config.hidden_size, head_hidden),
        nn.GELU(),
        nn.Dropout(config.dropout),
        nn.Linear(head_hidden, 1),
    )
    self.decision_head.apply(Jeb._initialize_weights)

  def load_mlm_backbone(self, state_dict: dict[str, torch.Tensor]):
    """Load pretrained Jeb MLM weights into the encoder, ignoring MLM-only heads."""
    encoder_keys = set(self.encoder.state_dict().keys())
    mlm_only_prefixes = ("mlm_head.", "mlm_bias")
    filtered = {
        k: v for k, v in state_dict.items()
        if not k.startswith(mlm_only_prefixes)
    }
    missing, unexpected = self.encoder.load_state_dict(filtered, strict=False)
    real_missing = [k for k in missing if not k.startswith(mlm_only_prefixes)]
    if real_missing or unexpected:
      raise RuntimeError(
          f"MLM checkpoint mismatch (missing={real_missing}, unexpected={unexpected})"
      )
    # Verify at least the core embeddings and layers were populated.
    if "token_embeddings.weight" not in filtered or not (encoder_keys & filtered.keys()):
      raise RuntimeError("MLM checkpoint did not contain expected Jeb encoder weights")

  def pool(self, hidden: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor | None):
    if self.pooling == "marker":
      marker_mask = input_ids == self.marker_token_id
      counts = marker_mask.sum(dim=1)
      if not bool((counts == 1).all()):
        raise RuntimeError(
            "Expected exactly one marker token per sequence when pooling='marker'"
        )
      return hidden[marker_mask]

    if attention_mask is None:
      return hidden.mean(dim=1)
    weights = attention_mask.unsqueeze(-1).to(hidden.dtype)
    denom = weights.sum(dim=1).clamp(min=1.0)
    return (hidden * weights).sum(dim=1) / denom

  def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
    hidden = self.encoder.encode(input_ids, attention_mask=attention_mask)
    pooled = self.pool(hidden, input_ids, attention_mask)
    return self.decision_head(pooled).squeeze(-1)

  @staticmethod
  def group_scores(flat_scores: torch.Tensor, option_counts: list[int]) -> torch.Tensor:
    """Pack flat candidate scores into [batch, max_options] with -inf padding."""
    if sum(option_counts) != flat_scores.numel():
      raise ValueError(
          f"Expected {sum(option_counts)} flat scores, got {flat_scores.numel()}"
      )
    max_options = max(option_counts)
    grouped = torch.full(
        (len(option_counts), max_options),
        float("-inf"),
        dtype=flat_scores.dtype,
        device=flat_scores.device,
    )
    offset = 0
    for i, count in enumerate(option_counts):
      grouped[i, :count] = flat_scores[offset:offset + count]
      offset += count
    return grouped

  def checkpoint_payload(self, tokenizer_name: str) -> dict:
    return {
        "model_type": "jeb_decision_v1",
        "tokenizer_name": tokenizer_name,
        "config": {
            "vocab_size": self.config.vocab_size,
            "hidden_size": self.config.hidden_size,
            "num_layers": self.config.num_layers,
            "num_heads": self.config.num_heads,
            "intermediate_size": self.config.intermediate_size,
            "max_seq_len": self.config.max_seq_len,
            "embed_dim": self.config.embed_dim,
            "dropout": self.config.dropout,
            "rope_theta": self.config.rope_theta,
        },
        "head_hidden": self.head_hidden,
        "pooling": self.pooling,
        "marker_token_id": self.marker_token_id,
        "state_dict": {
            k: v.detach().cpu() for k, v in self.state_dict().items()
        },
    }

  @classmethod
  def from_checkpoint(cls, payload: dict) -> "JebDecisionModel":
    config = JebConfig(**payload["config"])
    model = cls(
        config=config,
        head_hidden=payload["head_hidden"],
        pooling=payload["pooling"],
        marker_token_id=payload.get("marker_token_id"),
    )
    model.load_state_dict(payload["state_dict"])
    return model
