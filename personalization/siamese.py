# personalization/siamese.py

import torch
import torch.nn as nn

class SiameseCATE(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list = [256, 128], out_dim: int = 1, dropout: float = 0.1):
        super().__init__()
        # Concatenate the two embeddings
        layers = []
        prev_dim = input_dim * 2
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, emb1: torch.Tensor, emb2: torch.Tensor) -> torch.Tensor:
        """
        emb1, emb2: (batch, input_dim)
        Returns: (batch, out_dim) – estimated CATE
        """
        concat = torch.cat([emb1, emb2], dim=1)
        return self.net(concat)