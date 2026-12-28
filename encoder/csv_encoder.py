# encoder/csv_encoder.py

import torch
import torch.nn as nn
import numpy as np

class CSVEncoder(nn.Module):
    def __init__(self, feature_config: dict, out_dim: int = 768):
        """
        Args:
            feature_config: dictionary mapping column name to {'type': 'continuous'/'categorical'/'text', 'dim': ...}
            out_dim: final embedding dimension.
        """
        super().__init__()
        self.feature_config = feature_config
        # Build embedding layers for categorical features
        self.embeddings = nn.ModuleDict()
        continuous_dims = []
        for col, info in feature_config.items():
            if info['type'] == 'continuous':
                continuous_dims.append(1)
            elif info['type'] == 'categorical':
                num_categories = info.get('num_categories', 10)
                embed_dim = min(50, (num_categories + 1) // 2)
                self.embeddings[col] = nn.Embedding(num_categories, embed_dim)
            elif info['type'] == 'text':
                # We assume text already tokenized; we'll use a small transformer or average embeddings.
                self.embeddings[col] = nn.Linear(info.get('token_dim', 768), 64)  # example
        # Total dimension after processing all features
        total_dim = sum([1 for c in continuous_dims]) + sum([embed.embedding_dim for embed in self.embeddings.values()])
        self.fc = nn.Linear(total_dim, out_dim)

    def forward(self, features: dict) -> torch.Tensor:
        """
        features: dict with keys as column names and values as tensors of shape (batch, ...)
        Returns: (batch, out_dim)
        """
        processed = []
        for col, info in self.feature_config.items():
            val = features[col]
            if info['type'] == 'continuous':
                # Ensure shape (batch, 1)
                if val.dim() == 1:
                    val = val.unsqueeze(1)
                processed.append(val.float())
            elif info['type'] == 'categorical':
                embed = self.embeddings[col]
                # val should be long tensor of category indices
                processed.append(embed(val))
            elif info['type'] == 'text':
          
                processed.append(val.float())
        # Concatenate along feature dimension
        concat = torch.cat(processed, dim=1)
        return self.fc(concat)