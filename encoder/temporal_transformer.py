# encoder/temporal_transformer.py

import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0) 
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class TemporalTransformer(nn.Module):
    def __init__(self, in_dim: int = 116, d_model: int = 256, nhead: int = 8, num_layers: int = 4, out_dim: int = 768):
        """
        Args:
            in_dim: number of AAL regions (features per time step).
            d_model: transformer embedding dimension.
            nhead: number of attention heads.
            num_layers: number of transformer encoder layers.
            out_dim: final embedding dimension (E_time).
        """
        super().__init__()
        self.input_proj = nn.Linear(in_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pool = nn.AdaptiveAvgPool1d(1)  # pool over time dimension
        self.fc = nn.Linear(d_model, out_dim)

    def forward(self, timeseries: torch.Tensor) -> torch.Tensor:
        """
        timeseries: (batch, T, N) where N = in_dim.
        Returns: (batch, out_dim)
        """
        # Project to d_model
        x = self.input_proj(timeseries) 
        # Add positional encoding
        x = self.pos_encoder(x)
        # Transformer encoder
        x = self.transformer(x)         
        # Pool over time
        x = x.permute(0, 2, 1)          
        x = self.pool(x).squeeze(-1)     
        x = self.fc(x)               
        return x