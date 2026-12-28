# personalization/mahalanobis.py

import torch
import torch.nn as nn

class MahalanobisDistance(nn.Module):
    def __init__(self, dim: int, learnable: bool = True):
        super().__init__()
        if learnable:
            self.cov_param = nn.Parameter(torch.eye(dim) * 0.1)
        else:
            self.register_buffer('cov_param', torch.eye(dim) * 0.1)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Compute Mahalanobis distance between two sets of vectors.
        x, y: (batch, dim)
        Returns: (batch,) – squared distances (or sqrt)
        """
        diff = x - y
        # Ensure positive definite covariance
        cov = torch.mm(self.cov_param, self.cov_param.t()) + 1e-6 * torch.eye(self.cov_param.size(0), device=self.cov_param.device)
        inv_cov = torch.inverse(cov)
        # Mahalanobis squared:
        dist_sq = torch.einsum('bi,ij,bj->b', diff, inv_cov, diff)
        # Return sqrt to get actual distance
        return torch.sqrt(dist_sq + 1e-8)