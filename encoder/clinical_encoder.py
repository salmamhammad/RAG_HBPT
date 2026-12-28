# encoder/clinical_encoder.py

import torch
import torch.nn as nn

class ClinicalEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dims: list = [256, 128], out_dim: int = 768, dropout: float = 0.1):
        """
        Args:
            in_dim: number of clinical features.
            hidden_dims: list of hidden layer sizes.
            out_dim: final embedding dimension (E_clinical).
            dropout: dropout probability.
        """
        super().__init__()
        layers = []
        prev_dim = in_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, out_dim))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, in_dim) – concatenated clinical features.
        Returns: (batch, out_dim)
        """
        return self.mlp(x)
    
    