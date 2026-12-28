# personalization/control_moe.py

import torch
import torch.nn as nn
from .masked_attention import MaskedSelfAttention
from .router import Router
from .experts import build_experts

class ControlMoE(nn.Module):
    def __init__(self, in_dim: int = 768, out_dim: int = 1, num_experts: int = 6, expert_hidden: int = 256,
                 num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.attention = MaskedSelfAttention(in_dim, num_heads, dropout)
        self.router = Router(in_dim, num_experts)
        self.experts = build_experts(in_dim, out_dim, num_experts, expert_hidden)
        # Optional residual connection
        self.residual_proj = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> tuple:
        """
        x: (batch, in_dim) – patient embedding.
        mask: optional mask for self-attention (e.g., if we treat as sequence).
        Returns: (control_out, h_control)
          """
        if x.dim() == 2:
            x = x.unsqueeze(1)  
        attn_out = self.attention(x, mask)  
        attn_out = attn_out.squeeze(1)      

        # Router
        gates = self.router(attn_out)      

        # Expert outputs
        expert_outputs = torch.stack([expert(attn_out) for expert in self.experts], dim=1) 

        # Weighted sum
        moe_out = torch.sum(gates.unsqueeze(-1) * expert_outputs, dim=1)  
        # Add residual
        h_control = attn_out  
        out = moe_out + self.residual_proj(x.squeeze(1) if x.dim()==3 else x)
        return out, h_control