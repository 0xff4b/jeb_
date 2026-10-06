import torch


def mask_tokens(
    input_ids,
    special_tokens_mask,
    mask_token_id,
    mask_probability=0.15,
):
  labels = input_ids.clone()

  # Probability of masking each token.
  probabilities = torch.full_like(
      input_ids,
      mask_probability,
      dtype=torch.float,
  )

  # Never mask special tokens.
  probabilities.masked_fill_(
      special_tokens_mask,
      0.0,
  )

  # Sample which tokens to mask.
  masked = torch.bernoulli(
      probabilities
  ).bool()

  # Make sure every sequence has at least
  # one maskable token selected.
  no_masks = ~masked.any(dim=1)

  if no_masks.any():
    valid = ~special_tokens_mask[no_masks]

    random_scores = torch.rand_like(
        probabilities[no_masks]
    )

    random_scores.masked_fill_(
        ~valid,
        -1,
    )

    positions = random_scores.argmax(dim=1)

    rows = torch.where(no_masks)[0]

    masked[rows, positions] = True

  # Only masked positions contribute to MLM loss.
  labels[~masked] = -100

  # Replace selected tokens with [MASK].
  masked_input_ids = input_ids.clone()

  masked_input_ids[masked] = mask_token_id

  return masked_input_ids, labels
