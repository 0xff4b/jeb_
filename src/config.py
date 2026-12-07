class JebConfig:
  def __init__(
      self,
      vocab_size,
      hidden_size=512,
      num_layers=10,
      num_heads=8,
      intermediate_size=1384,
      max_seq_len=512,
      embed_dim=None,
      dropout=0.0,
      rope_theta=10000.0,
  ):
    self.vocab_size = vocab_size
    self.hidden_size = hidden_size
    self.num_layers = num_layers
    self.num_heads = num_heads
    self.intermediate_size = intermediate_size
    self.max_seq_len = max_seq_len
    self.embed_dim = min(256, hidden_size) if embed_dim is None else embed_dim
    self.dropout = dropout
    self.rope_theta = rope_theta