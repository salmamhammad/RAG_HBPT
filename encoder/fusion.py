# encoder/fusion.py

import torch
import torch.nn as nn
from .cross_attention import CrossAttention

class FusionModule(nn.Module):
    def __init__(self, embed_dim: int = 768, num_heads: int = 8, dropout: float = 0.1):
        """
        Args:
            embed_dim: common embedding dimension for all modalities.
            num_heads: number of attention heads in cross-attention.
            dropout: dropout rate.
        """
        super().__init__()
        self.cross_attn_fc_to_time = CrossAttention(embed_dim, num_heads, dropout)
        self.cross_attn_time_to_fc = CrossAttention(embed_dim, num_heads, dropout)
        self.cross_attn_fc_to_clinical = CrossAttention(embed_dim, num_heads, dropout)

      
        self.fusion_mlp = nn.Sequential(
            nn.Linear(embed_dim * 3, embed_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim)
        )

    def forward(self, E_fc, E_time, E_clinical):
        """
        All inputs: (batch, embed_dim)
        Returns: (batch, embed_dim) – fused representation.
        """
      
        E_fc_attended = self.cross_attn_fc_to_time(E_fc, E_time)  
        E_time_attended = self.cross_attn_time_to_fc(E_time, E_fc)  
        E_clinical_attended = self.cross_attn_fc_to_clinical(E_clinical, E_fc)  

        concat = torch.cat([E_fc_attended, E_time_attended, E_clinical_attended], dim=1)
        fused = self.fusion_mlp(concat)
        return fused