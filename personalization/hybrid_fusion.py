# personalization/hybrid_fusion.py

import torch
import torch.nn as nn
import torch.nn.functional as F

def compute_mmd_loss(x, y, sigma=1.0):
    """
    Maximum Mean Discrepancy (MMD) loss with Gaussian RBF kernel.
    Encourages the distributions of h_treat and h_control to be similar.
    """
    # Ensure inputs are 2D
    if x.dim() == 1:
        x = x.unsqueeze(0)
    if y.dim() == 1:
        y = y.unsqueeze(0)

    # Compute pairwise squared distances
    xx = torch.cdist(x, x) ** 2
    yy = torch.cdist(y, y) ** 2
    xy = torch.cdist(x, y) ** 2

    K_xx = torch.exp(-xx / (2 * sigma**2))
    K_yy = torch.exp(-yy / (2 * sigma**2))
    K_xy = torch.exp(-xy / (2 * sigma**2))

  
    mmd = K_xx.mean() + K_yy.mean() - 2 * K_xy.mean()
    return torch.sqrt(mmd + 1e-8)  

class HybridFusion(nn.Module):
    def __init__(self, hidden_dim: int, out_dim: int = 1, epsilon: float = 0.01, lambda_mmd: float = 0.1):
        super().__init__()
        self.epsilon = epsilon
        self.lambda_mmd = lambda_mmd
        # Learnable covariance matrix for Mahalanobis 
        self.cov_param = nn.Parameter(torch.eye(hidden_dim) * 0.1)

    def forward(self, pred_treat, h_treat, pred_control, h_control):
        """
        Compute CATE, similarity index, and MMD loss.
        """
        cate = pred_treat - pred_control

        # Mahalanobis distance
        diff = h_treat - h_control
        cov = torch.mm(self.cov_param, self.cov_param.t()) + 1e-6 * torch.eye(
            self.cov_param.size(0), device=self.cov_param.device
        )
        inv_cov = torch.inverse(cov)
        mahalanobis = torch.einsum('bi,ij,bj->b', diff, inv_cov, diff)
        mahalanobis = torch.sqrt(mahalanobis + 1e-8)
        similarity = torch.exp(-mahalanobis)  

        # MMD loss between treatment and control representations
        mmd_loss = compute_mmd_loss(h_treat, h_control)

        return cate, similarity, mmd_loss

    def compute_loss(self, pred_treat, pred_control, y_true, treatment_mask, similarity, mmd_loss):
        """
        Compute total loss: L_factual + epsilon * L_CATE + lambda_mmd * L_MMD
        """
        factual_pred = torch.where(treatment_mask == 1, pred_treat, pred_control)
        L_factual = F.mse_loss(factual_pred, y_true)

        cate = pred_treat - pred_control
        # Weight CATE by (1 - similarity) 
        L_CATE = torch.mean((1 - similarity) * (cate.squeeze() ** 2))

        total_loss = L_factual + self.epsilon * L_CATE + self.lambda_mmd * mmd_loss

        return total_loss, L_factual, L_CATE, mmd_loss