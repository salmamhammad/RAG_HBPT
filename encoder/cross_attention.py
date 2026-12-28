# encoder/cross_attention.py

import torch
import torch.nn as nn
import torch.nn.functional as F

class CrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.1):
        """
        Args:
            dim: feature dimension (must be same for both modalities).
            num_heads: number of attention heads.
            dropout: dropout rate.
        """
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert self.head_dim * num_heads == dim, "dim must be divisible by num_heads"

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query: torch.Tensor, key_value: torch.Tensor) -> torch.Tensor:
        """
        query: (batch, dim) – query modality.
        key_value: (batch, dim) – key/value modality.
        Returns: (batch, dim) – attended query.
        """
        batch_size = query.size(0)
        # Project
        Q = self.q_proj(query).view(batch_size, self.num_heads, self.head_dim)
        K = self.k_proj(key_value).view(batch_size, self.num_heads, self.head_dim)
        V = self.v_proj(key_value).view(batch_size, self.num_heads, self.head_dim)

        # Scaled dot-product attention
        attn_scores = torch.matmul(Q, K.transpose(1, 2)) / (self.head_dim ** 0.5)
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        attended = torch.matmul(attn_weights, V)  
        attended = attended.contiguous().view(batch_size, -1)  
        out = self.out_proj(attended)
        return out