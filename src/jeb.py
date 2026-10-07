import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import JebConfig


class Jeb(nn.Module):
  def __init__(self, config: JebConfig):
    super().__init__()

    self.config = config

    # Token embeddings
    self.token_embeddings = nn.Embedding(
        config.vocab_size,
        config.hidden_size,
    )

    # Learned positional embeddings
    self.position_embeddings = nn.Embedding(
        config.max_seq_len,
        config.hidden_size,
    )

    self.embedding_norm = nn.LayerNorm(config.hidden_size)

    # Transformer
    layer = nn.TransformerEncoderLayer(
        d_model=config.hidden_size,
        nhead=config.num_heads,
        dim_feedforward=config.intermediate_size,
        activation="gelu",
        batch_first=True,
    )

    self.transformer = nn.TransformerEncoder(
        layer,
        num_layers=config.num_layers,
        enable_nested_tensor=False,
    )

    self.mlm_head = nn.Sequential(
        nn.Linear(config.hidden_size, config.hidden_size),
        nn.GELU(),
        nn.LayerNorm(config.hidden_size),
    )

    # Bias for the tied MLM output projection.
    self.mlm_bias = nn.Parameter(
        torch.zeros(config.vocab_size)
    )

    self.apply(self._initialize_weights)

  @staticmethod
  def _initialize_weights(module):
    if isinstance(module, (nn.Embedding, nn.Linear)):
      nn.init.normal_(module.weight, mean=0.0, std=0.02)
      if isinstance(module, nn.Linear) and module.bias is not None:
        nn.init.zeros_(module.bias)
    elif isinstance(module, nn.MultiheadAttention):
      # Packed Q/K/V weights are parameters, not Linear submodules.
      nn.init.normal_(module.in_proj_weight, mean=0.0, std=0.02)
      if module.in_proj_bias is not None:
        nn.init.zeros_(module.in_proj_bias)
    elif isinstance(module, nn.LayerNorm):
      nn.init.ones_(module.weight)
      nn.init.zeros_(module.bias)

  def forward(
      self,
      input_ids,
      attention_mask=None,
      prediction_mask=None,
  ):
    batch_size, seq_len = input_ids.shape

    # Positions: [0, 1, 2, ..., seq_len - 1]
    positions = torch.arange(
        seq_len,
        device=input_ids.device,
    )

    positions = positions.unsqueeze(0).expand(
        batch_size,
        seq_len,
    )

    # Token + position embeddings
    x = (
        self.token_embeddings(input_ids)
        + self.position_embeddings(positions)
    )
    x = self.embedding_norm(x)

    padding_mask = None

    if attention_mask is not None:
      padding_mask = attention_mask == 0

    # Transformer
    x = self.transformer(
        x,
        src_key_padding_mask=padding_mask,
    )

    # MLM training only needs scores at positions selected for prediction.
    # Avoid allocating [batch, seq_len, vocab_size] logits for every token.
    if prediction_mask is not None:
      x = x[prediction_mask]


    x = self.mlm_head(x)

    # MLM output.
    #
    # IMPORTANT:
    # The output projection uses the SAME weights
    # as the token embedding matrix.
    logits = F.linear(
        x,
        self.token_embeddings.weight,
        self.mlm_bias,
    )

    return logits
