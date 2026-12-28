# personalization/masked_attention.py

import torch
import torch.nn as nn
import torch.nn.functional as F

class MaskedSelfAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"

        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        x: (batch, seq_len, embed_dim)
        mask: (batch, seq_len) or (batch, seq_len, seq_len) – if provided, used to mask attention scores.
        Returns: (batch, seq_len, embed_dim)
        """
        batch, seq_len, _ = x.size()
        qkv = self.qkv(x)  # (batch, seq_len, 3*embed_dim)
        qkv = qkv.view(batch, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, batch, num_heads, seq_len, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)  # (batch, heads, seq_len, seq_len)

        if mask is not None:
            if mask.dim() == 2:
                # mask shape (batch, seq_len) -> expand to (batch, 1, 1, seq_len)
                mask = mask.unsqueeze(1).unsqueeze(2)
            attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        out = torch.matmul(attn_weights, v)  # (batch, heads, seq_len, head_dim)
        out = out.permute(0, 2, 1, 3).contiguous().view(batch, seq_len, -1)
        out = self.out_proj(out)
        return out