class JebConfig:
  def __init__(
      self,
      vocab_size,
      hidden_size=256,
      num_layers=8,
      num_heads=4,
      intermediate_size=512,
      max_seq_len=512,
  ):
    self.vocab_size = vocab_size
    self.hidden_size = hidden_size
    self.num_layers = num_layers
    self.num_heads = num_heads
    self.intermediate_size = intermediate_size
    self.max_seq_len = max_seq_len
