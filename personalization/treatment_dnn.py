# personalization/treatment_dnn.py

import torch
import torch.nn as nn
import torch.nn.functional as F

class TreatmentDNN(nn.Module):
    def __init__(self, in_dim: int = 768, hidden_dims: list = [512, 256, 128], out_dim: int = 1, dropout: float = 0.1):
        super().__init__()
        self.hidden_layers = nn.ModuleList()
        prev_dim = in_dim
        for h_dim in hidden_dims:
            block = nn.Sequential(
                nn.Linear(prev_dim, h_dim),
                nn.LayerNorm(h_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            )
            self.hidden_layers.append(block)
            prev_dim = h_dim
        self.final_out = nn.Linear(prev_dim, out_dim)
        self.residual_proj = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        # Store hidden dimension for h_treat
        self.hidden_dim = hidden_dims[-1] if hidden_dims else in_dim

    def forward(self, x: torch.Tensor):
        """
        Returns: (prediction, h_treat)
        """
        h = x
        for layer in self.hidden_layers:
            h = layer(h)
        h_treat = h  # (batch, hidden_dim)
        out = self.final_out(h_treat)
        out = out + self.residual_proj(x)
        return out, h_treat
    
  