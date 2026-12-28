# personalization/causal_model.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from .siamese import SiameseCATE
from .mahalanobis import MahalanobisDistance
from .uncertainty import UncertaintyEstimator
from .matcher import match_patients

class CausalModel(nn.Module):
    def __init__(self, embed_dim: int, hidden_dims: list = [256, 128], dropout: float = 0.1, num_mc_samples: int = 30):
        super().__init__()
        self.embed_dim = embed_dim
        # CATE head (Siamese)
        self.cate_head = SiameseCATE(embed_dim, hidden_dims, out_dim=1, dropout=dropout)
        # Uncertainty wrapper
        self.uncertainty_estimator = UncertaintyEstimator(self.cate_head, num_samples=num_mc_samples)
        # Mahalanobis distance module (learnable)
        self.mahalanobis = MahalanobisDistance(embed_dim, learnable=True)

    def forward(self, h_treat: torch.Tensor, h_control: torch.Tensor,
                treatment: torch.Tensor = None, y_true: torch.Tensor = None):
        """
        Args:
            h_treat: (batch, embed_dim) – representation for treated condition
            h_control: (batch, embed_dim) – representation for control condition
            treatment: (batch, 1) – binary treatment indicator (optional)
            y_true: (batch, 1) – observed outcome (optional)
        Returns:
            dict with keys: 'cate', 'uncertainty', 'mahalanobis_distance',
                            'factual_pred' (if treatment and y_true provided), 'loss'
        """
        # Compute CATE and uncertainty
        if self.training:
            cate = self.cate_head(h_treat, h_control)
            uncertainty = torch.zeros_like(cate)  # not computed during training
        else:
            cate, uncertainty = self.uncertainty_estimator(h_treat, h_control)

        # Mahalanobis distance between the two representations
        dist = self.mahalanobis(h_treat, h_control)  # (batch,)

        # Factual prediction and loss (if labels provided)
        factual_pred = None
        loss = None
        if treatment is not None and y_true is not None:
            # For factual, we predict the observed outcome using the corresponding branch.
            if not hasattr(self, 'factual_mlp'):
                self.factual_mlp = nn.Sequential(
                    nn.Linear(self.embed_dim * 2, 128),
                    nn.ReLU(),
                    nn.Dropout(0.1),
                    nn.Linear(128, 1)
                )
            # Input: concatenate h_treat and h_control
            combined = torch.cat([h_treat, h_control], dim=1)
            # Predict outcome directly
            pred_outcome = self.factual_mlp(combined)
            factual_pred = pred_outcome
            # Loss: L_factual = MSE between factual_pred and y_true
            L_factual = F.mse_loss(factual_pred, y_true)
            # L_CATE: we want to regularize CATE, e.g., L2 penalty
            L_CATE = torch.mean(cate ** 2)
            # Total loss
            loss = L_factual + 0.1 * L_CATE

        return {
            'cate': cate,
            'uncertainty': uncertainty,
            'mahalanobis_distance': dist,
            'factual_pred': factual_pred,
            'loss': loss
        }

    def compute_metrics(self, h_treat, h_control, treatment, y_true, true_cate=None):
        """
        Compute causal inference metrics.
        Requires true_cate (ground truth) to compute PEHE, etc.
        If not provided, returns estimates only.
        """
        with torch.no_grad():
            cate = self.cate_head(h_treat, h_control).squeeze()  # (N,)
            # ATE estimate
            ate_estimate = torch.mean(cate).item()
            # PEHE: sqrt(mean((cate - true_cate)^2))
            pehe = None
            if true_cate is not None:
                pehe = torch.sqrt(torch.mean((cate - true_cate) ** 2)).item()
            # ATE error: |ATE_estimate - true_ATE|
            ate_error = None
            if true_cate is not None:
                true_ate = torch.mean(true_cate).item()
                ate_error = abs(ate_estimate - true_ate)
            # Policy Risk: proportion of misclassified decisions (treat if cate > 0)
            policy_risk = None
            if true_cate is not None:
                pred_treat = (cate > 0).float()
                true_treat = (true_cate > 0).float()
                policy_risk = torch.mean((pred_treat != true_treat).float()).item()
            # Calibration Error: we'll need uncertainty and binning – placeholder
            calibration_error = None
            return {
                'ATE_estimate': ate_estimate,
                'PEHE': pehe,
                'ATE_error': ate_error,
                'Policy_Risk': policy_risk,
                'Calibration_Error': calibration_error
            }
    def generate_rag_query(self, patient_data, best_arm, cate_score):
        """Translates the math into a medical search query."""
        drug_name = f"Arm_{best_arm}" # Ideally map to ZDV, ddI, etc.
        age = patient_data.get("Age", "Unknown")
        cd4 = patient_data.get("CD4", "Unknown")
    
        query = (f"Find literature and similar patients for {drug_name} "
             f"for a {age} year old patient with CD4 count {cd4}. "
             f"The model predicted a treatment effect of {cate_score:.2f}.")
        return query