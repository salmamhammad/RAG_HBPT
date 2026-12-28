# personalization/router.py

import torch
import torch.nn as nn
import torch.nn.functional as F

class Router(nn.Module):
    def __init__(self, in_dim: int, num_experts: int, hidden_dim: int = 128):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_experts)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, in_dim) – input to the MoE (e.g., patient embedding)
        Returns: (batch, num_experts) – gating probabilities (softmax)
        """
        h = F.relu(self.fc1(x))
        logits = self.fc2(h)
        return F.softmax(logits, dim=-1)