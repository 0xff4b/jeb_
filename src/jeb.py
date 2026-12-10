import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import JebConfig


def _apply_rotary_emb(x, cos, sin):
  # x: [batch, heads, seq_len, head_dim]; cos/sin: [1, 1, seq_len, head_dim // 2]
  x1 = x[..., ::2]
  x2 = x[..., 1::2]
  out1 = x1 * cos - x2 * sin
  out2 = x1 * sin + x2 * cos
  return torch.stack((out1, out2), dim=-1).flatten(-2)


class RotaryEmbedding(nn.Module):
  def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10000.0):
    super().__init__()
    if head_dim % 2 != 0:
      raise ValueError("head_dim must be even for RoPE")
    self.head_dim = head_dim
    self.theta = theta
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    )
    self.register_buffer("inv_freq", inv_freq, persistent=False)
    self._set_cos_sin_cache(max_seq_len, device=inv_freq.device)

  def _set_cos_sin_cache(self, seq_len: int, device: torch.device):
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, self.inv_freq.to(device))
    self.register_buffer(
        "cos_cached", freqs.cos()[None, None, :, :], persistent=False
    )
    self.register_buffer(
        "sin_cached", freqs.sin()[None, None, :, :], persistent=False
    )

  def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype):
    if seq_len > self.cos_cached.size(2) or self.cos_cached.device != device:
      self._set_cos_sin_cache(max(seq_len, self.cos_cached.size(2)), device)
    return (
        self.cos_cached[:, :, :seq_len, :].to(dtype),
        self.sin_cached[:, :, :seq_len, :].to(dtype),
    )


class JebEncoderLayer(nn.Module):
  def __init__(self, config: JebConfig):
    super().__init__()
    if config.hidden_size % config.num_heads != 0:
      raise ValueError("hidden_size must be divisible by num_heads")
    self.num_heads = config.num_heads
    self.head_dim = config.hidden_size // config.num_heads
    self.dropout = config.dropout

    self.attn_norm = nn.RMSNorm(config.hidden_size)
    self.qkv = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=False)
    self.out_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    self.ffn_norm = nn.RMSNorm(config.hidden_size)
    self.gate_up = nn.Linear(
        config.hidden_size, 2 * config.intermediate_size, bias=False
    )
    self.down_proj = nn.Linear(
        config.intermediate_size, config.hidden_size, bias=False
    )

  def forward(self, x, cos, sin, attn_mask=None):
    batch_size, seq_len, hidden_size = x.shape

    h = self.attn_norm(x)
    q, k, v = self.qkv(h).chunk(3, dim=-1)
    q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
    k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
    v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

    q = _apply_rotary_emb(q, cos, sin)
    k = _apply_rotary_emb(k, cos, sin)

    attn_out = F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=attn_mask,
        dropout_p=self.dropout if self.training else 0.0,
    )
    attn_out = attn_out.transpose(1, 2).contiguous().view(
        batch_size, seq_len, hidden_size
    )
    attn_out = self.out_proj(attn_out)
    if self.dropout > 0.0:
      attn_out = F.dropout(attn_out, p=self.dropout, training=self.training)
    x = x + attn_out

    h = self.ffn_norm(x)
    gate, up = self.gate_up(h).chunk(2, dim=-1)
    ffn_out = self.down_proj(F.silu(gate) * up)
    if self.dropout > 0.0:
      ffn_out = F.dropout(ffn_out, p=self.dropout, training=self.training)
    return x + ffn_out


class Jeb(nn.Module):
  def __init__(self, config: JebConfig):
    super().__init__()

    self.config = config
    head_dim = config.hidden_size // config.num_heads

    # Factorized token embeddings (shared with MLM output projection).
    self.token_embeddings = nn.Embedding(
        config.vocab_size,
        config.embed_dim,
    )
    self.embed_proj = (
        nn.Linear(config.embed_dim, config.hidden_size, bias=False)
        if config.embed_dim != config.hidden_size
        else nn.Identity()
    )
    self.embedding_norm = nn.RMSNorm(config.hidden_size)

    self.rotary_emb = RotaryEmbedding(
        head_dim=head_dim,
        max_seq_len=config.max_seq_len,
        theta=config.rope_theta,
    )

    self.layers = nn.ModuleList(
        [JebEncoderLayer(config) for _ in range(config.num_layers)]
    )
    self.final_norm = nn.RMSNorm(config.hidden_size)

    self.mlm_head = nn.Sequential(
        nn.Linear(config.hidden_size, config.embed_dim, bias=False),
        nn.GELU(),
        nn.RMSNorm(config.embed_dim),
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
    elif isinstance(module, (nn.LayerNorm, nn.RMSNorm)):
      nn.init.ones_(module.weight)
      if hasattr(module, "bias") and module.bias is not None:
        nn.init.zeros_(module.bias)

  def encode_embeddings(self, token_embeds, attention_mask=None):
    seq_len = token_embeds.size(1)
    x = self.embedding_norm(self.embed_proj(token_embeds))
    cos, sin = self.rotary_emb(seq_len, x.device, x.dtype)

    attn_mask = None
    if attention_mask is not None:
      # SDPA boolean mask: True means attend, False means masked out.
      attn_mask = attention_mask.bool()[:, None, None, :]

    for layer in self.layers:
      x = layer(x, cos, sin, attn_mask=attn_mask)

    return self.final_norm(x)

  def encode(self, input_ids, attention_mask=None):
    return self.encode_embeddings(
        self.token_embeddings(input_ids),
        attention_mask=attention_mask,
    )

  def forward(
      self,
      input_ids,
      attention_mask=None,
      prediction_mask=None,
  ):
    x = self.encode(input_ids, attention_mask=attention_mask)

    # MLM training only needs scores at positions selected for prediction.
    # Avoid allocating [batch, seq_len, vocab_size] logits for every token.
    if prediction_mask is not None:
      x = x[prediction_mask]

    x = self.mlm_head(x)

    # MLM output uses the SAME weights as the token embedding matrix.
    logits = F.linear(
        x,
        self.token_embeddings.weight,
        self.mlm_bias,
    )

    return logits
