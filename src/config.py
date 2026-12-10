from dataclasses import asdict, dataclass


@dataclass
class JebConfig:
  vocab_size: int
  hidden_size: int = 512
  num_layers: int = 10
  num_heads: int = 8
  intermediate_size: int = 1384
  max_seq_len: int = 512
  embed_dim: int | None = None
  dropout: float = 0.0
  rope_theta: float = 10000.0

  def __post_init__(self):
    if self.vocab_size <= 0:
      raise ValueError("vocab_size must be positive")
    if self.hidden_size <= 0 or self.num_heads <= 0:
      raise ValueError("hidden_size and num_heads must be positive")
    if self.hidden_size % self.num_heads != 0:
      raise ValueError("hidden_size must be divisible by num_heads")
    if (self.hidden_size // self.num_heads) % 2 != 0:
      raise ValueError("head_dim (hidden_size // num_heads) must be even for RoPE")
    if self.embed_dim is None:
      self.embed_dim = min(256, self.hidden_size)
    if self.embed_dim <= 0:
      raise ValueError("embed_dim must be positive")

  def to_dict(self) -> dict:
    return asdict(self)

  @classmethod
  def from_dict(cls, data: dict) -> "JebConfig":
    return cls(**data)