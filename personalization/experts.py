# personalization/experts.py

import torch
import torch.nn as nn

class Expert(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

def build_experts(in_dim: int, out_dim: int, num_experts: int = 6, hidden_dim: int = 256) -> nn.ModuleList:
    experts = nn.ModuleList()
    for _ in range(num_experts):
        experts.append(Expert(in_dim, out_dim, hidden_dim))
    return experts