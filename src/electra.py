"""ELECTRA / Replaced Token Detection (RTD) pretraining wrapper for Jeb."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import JebConfig
from src.jeb import Jeb


def default_generator_config(disc_config: JebConfig) -> JebConfig:
  """Small ~3M-body generator sharing embed_dim and vocab_size with the discriminator."""
  gen_hidden = max(16, disc_config.hidden_size // 2)
  gen_heads = max(2, disc_config.num_heads // 2)
  while gen_heads > 1 and (gen_hidden % gen_heads != 0 or (gen_hidden // gen_heads) % 2 != 0):
    gen_heads -= 1
  return JebConfig(
      vocab_size=disc_config.vocab_size,
      hidden_size=gen_hidden,
      num_layers=max(2, min(4, disc_config.num_layers // 2)),
      num_heads=gen_heads,
      intermediate_size=max(32, (disc_config.intermediate_size // 2 // 8) * 8),
      max_seq_len=disc_config.max_seq_len,
      embed_dim=disc_config.embed_dim,
      dropout=disc_config.dropout,
      rope_theta=disc_config.rope_theta,
  )


def mask_for_electra(
    input_ids: torch.Tensor,
    special_tokens_mask: torch.Tensor,
    mask_token_id: int,
    mask_probability: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Select maskable positions and replace all selected tokens with [MASK]."""
  probabilities = torch.full_like(input_ids, mask_probability, dtype=torch.float)
  probabilities.masked_fill_(special_tokens_mask, 0.0)
  masked = torch.bernoulli(probabilities).bool()

  no_masks = ~masked.any(dim=1) & (~special_tokens_mask).any(dim=1)
  if no_masks.any():
    valid = ~special_tokens_mask[no_masks]
    random_scores = torch.rand_like(probabilities[no_masks])
    random_scores.masked_fill_(~valid, -1.0)
    positions = random_scores.argmax(dim=1)
    rows = torch.where(no_masks)[0]
    masked[rows, positions] = True

  masked_input_ids = input_ids.clone()
  masked_input_ids[masked] = mask_token_id
  return masked_input_ids, masked


def sample_from_logits(logits: torch.Tensor) -> torch.Tensor:
  """Gumbel-max sampling from unnormalized logits without host sync."""
  logits_fp32 = logits.float()
  u = torch.rand_like(logits_fp32).clamp(min=1e-6, max=1.0 - 1e-6)
  gumbel = -torch.log(-torch.log(u))
  return (logits_fp32 + gumbel).argmax(dim=-1)


class JebElectra(nn.Module):
  """ELECTRA pretraining with Gradient-Disentangled Embedding Sharing (GDES)."""

  def __init__(
      self,
      disc_config: JebConfig,
      gen_config: JebConfig | None = None,
      rtd_weight: float = 50.0,
  ):
    super().__init__()
    self.disc_config = disc_config
    self.gen_config = gen_config or default_generator_config(disc_config)
    if self.gen_config.embed_dim != self.disc_config.embed_dim:
      raise ValueError("Generator and discriminator must share embed_dim for GDES")
    if self.gen_config.vocab_size != self.disc_config.vocab_size:
      raise ValueError("Generator and discriminator must share vocab_size")

    self.rtd_weight = rtd_weight
    self.generator = Jeb(self.gen_config)
    self.discriminator = Jeb(self.disc_config)

    # GDES: discriminator.token_embeddings holds the residual delta on top of
    # detached generator embeddings, so start it at zero.
    nn.init.zeros_(self.discriminator.token_embeddings.weight)

    # Unused during RTD pretraining; freeze so AdamW doesn't allocate state for them.
    for param in self.discriminator.mlm_head.parameters():
      param.requires_grad = False
    self.discriminator.mlm_bias.requires_grad = False

    self.rtd_head = nn.Sequential(
        nn.Linear(disc_config.hidden_size, disc_config.hidden_size),
        nn.GELU(),
        nn.Linear(disc_config.hidden_size, 1),
    )
    self.rtd_head.apply(Jeb._initialize_weights)

  def effective_discriminator_embedding_weight(self) -> torch.Tensor:
    return (
        self.generator.token_embeddings.weight.detach()
        + self.discriminator.token_embeddings.weight
    )

  def forward(
      self,
      input_ids: torch.Tensor,
      masked_input_ids: torch.Tensor,
      mask_positions: torch.Tensor,
      attention_mask: torch.Tensor | None = None,
  ) -> dict[str, torch.Tensor]:
    # 1. Generator MLM forward on masked positions only.
    gen_logits = self.generator(
        masked_input_ids,
        attention_mask=attention_mask,
        prediction_mask=mask_positions,
    )
    mlm_targets = input_ids[mask_positions]
    mlm_loss = F.cross_entropy(gen_logits.float(), mlm_targets)

    # 2. Sample replacements from generator (detached) to corrupt input_ids.
    with torch.no_grad():
      sampled_tokens = sample_from_logits(gen_logits)
      corrupted_ids = input_ids.clone()
      corrupted_ids[mask_positions] = sampled_tokens
      rtd_labels = (corrupted_ids != input_ids).float()
      gen_acc = (sampled_tokens == mlm_targets).float().mean()

    # 3. Discriminator RTD forward with GDES embeddings on 100% of tokens.
    disc_emb_weight = self.effective_discriminator_embedding_weight()
    disc_embeds = F.embedding(corrupted_ids, disc_emb_weight)
    hidden = self.discriminator.encode_embeddings(
        disc_embeds, attention_mask=attention_mask,
    )
    rtd_logits = self.rtd_head(hidden).squeeze(-1).float()

    if attention_mask is not None:
      valid = attention_mask.bool()
      rtd_loss = F.binary_cross_entropy_with_logits(
          rtd_logits[valid], rtd_labels[valid],
      )
      with torch.no_grad():
        rtd_preds = (rtd_logits[valid] > 0).float()
        rtd_acc = (rtd_preds == rtd_labels[valid]).float().mean()
    else:
      rtd_loss = F.binary_cross_entropy_with_logits(rtd_logits, rtd_labels)
      with torch.no_grad():
        rtd_preds = (rtd_logits > 0).float()
        rtd_acc = (rtd_preds == rtd_labels).float().mean()

    total_loss = mlm_loss + self.rtd_weight * rtd_loss
    return {
        "loss": total_loss,
        "mlm_loss": mlm_loss.detach(),
        "rtd_loss": rtd_loss.detach(),
        "rtd_acc": rtd_acc.detach(),
        "gen_acc": gen_acc.detach(),
    }

  def discriminator_state_dict(self) -> dict[str, torch.Tensor]:
    """Export standalone Jeb weights (merging GDES embeddings) for downstream use."""
    merged_emb = (
        self.generator.token_embeddings.weight.detach()
        + self.discriminator.token_embeddings.weight.detach()
    ).cpu()
    state = {}
    for key, value in self.discriminator.state_dict().items():
      if key == "token_embeddings.weight":
        state[key] = merged_emb
      else:
        state[key] = value.detach().cpu()
    return state
