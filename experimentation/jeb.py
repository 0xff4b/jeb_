import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel


# temp head setup for precomputed bert weights
class DecisionHead(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(768, 32),
            nn.GELU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)
      
###########################################

class Jeb(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(
            "answerdotai/ModernBERT-base"
        )

        for param in self.encoder.parameters():
            param.requires_grad = False

        self.decision_head = nn.Sequential(
            nn.Linear(768, 256),
            nn.GELU(),
            nn.Linear(256, 1),
        )

    def forward(self, input_ids, attention_mask):
        with torch.no_grad():
            outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

        hidden = outputs.last_hidden_state

        # Ignore padding tokens
        mask = attention_mask.unsqueeze(-1)

        pooled = (
            (hidden * mask).sum(dim=1)
            / mask.sum(dim=1)
        )

        logit = self.decision_head(pooled).squeeze(-1)

        return logit