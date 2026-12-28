# phase7_qwen/patient_predictor.py

import os
import json
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from personalization.personalization_block import PersonalizationBlock
from personalization.causal_model import CausalModel


class TabularEncoder(nn.Module):
    """Mirrors the training-time encoder in train2.py:
       Linear -> BatchNorm1d -> ReLU -> Dropout, repeated, then Linear(out_dim)."""
    def __init__(self, in_dim, hidden_dims=(128, 64), out_dim=128, dropout=0.2):
        super().__init__()
        layers, prev = [], in_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h),
                       nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class PatientPredictor:
    def __init__(self, checkpoint_dir: str):
        self.checkpoint_dir = checkpoint_dir
        device_cfg = self.config.get('device', 'auto')
        if device_cfg in (None, 'auto'):
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device_cfg)
        print(f"PatientPredictor using device: {self.device}")

        with open(f"{checkpoint_dir}/preprocessor.pkl", 'rb') as f:
            self.preprocessor = pickle.load(f)

       
        self.ps_model = None
        self.ps_constant = None
        if self.config.get('use_propensity', False):
            ps_path = os.path.join(checkpoint_dir, 'propensity.pkl')
            if os.path.exists(ps_path):
                with open(ps_path, 'rb') as f:
                    self.ps_model = pickle.load(f)
            else:
                self.ps_constant = 0.5
                print(f"WARNING: {ps_path} not found; using constant propensity=0.5. "
                      f"Re-run train2.py to save propensity.pkl for best accuracy.")

     
        enc_hidden = tuple(self.config.get('encoder_hidden_dims', [128, 64]))
        enc_drop   = float(self.config.get('encoder_dropout', 0.2))
        self.encoder = TabularEncoder(
            in_dim=self.config['num_features'],
            hidden_dims=enc_hidden,
            out_dim=self.config['embed_dim'],
            dropout=enc_drop,
        )
        self.encoder.load_state_dict(
            torch.load(f"{checkpoint_dir}/encoder.pt",
                       map_location=self.device, weights_only=True)
        )
        self.encoder.to(self.device).eval()
        self.pers = PersonalizationBlock(pers_cfg)
        self.causal = CausalModel(embed_dim=self.config['embed_dim'])
        self.causal.to(self.device).eval()

    # ------------------------------------------------------------------
    def _preprocess(self, sample_dict: dict) -> np.ndarray:
        df = pd.DataFrame([sample_dict])
        for col in self.config['feature_cols']:
            if col not in df.columns:
                df[col] = np.nan
        X = self.preprocessor.transform(df[self.config['feature_cols']])
        assert X.shape[1] == self.config['num_features'], (
            f"Feature mismatch: produced {X.shape[1]} columns but checkpoint "
            f"expects {self.config['num_features']}."
        )
        return X

    def predict_from_dict(self, sample_dict: dict, treatment_value: float = None) -> dict:
        X = self._preprocess(sample_dict)
        X_tensor = torch.tensor(X, dtype=torch.float32, device=self.device)

        if treatment_value is None:
            t = float(sample_dict.get(self.config['treatment_col'], 0.0))
        else:
            t = float(treatment_value)
        T = torch.tensor([[t]], dtype=torch.float32, device=self.device)

        with torch.no_grad():
            emb = self.encoder(X_tensor)
            out = self.pers(emb, T)
            out_causal = self.causal(out['h_treat'], out['h_control'])

        unc = out_causal.get('uncertainty', None)
        u = float(unc.item()) if unc is not None else 0.0
        return {
            'predicted_outcome_under_t': float(out['pred_treat'].item()),
            'pred_control':              float(out['pred_control'].item()),
            'cate':                      float(out['cate'].item()),
            'uncertainty':               u,
            'confidence':                1.0 - min(u, 0.5),
            'treatment_value':           t,
        }

    def predict_from_csv_row(self, csv_path, row_index, treatment_value=None):
        df = pd.read_csv(csv_path)
        if row_index >= len(df):
            raise ValueError(f"Row index {row_index} out of range")
        return self.predict_from_dict(df.iloc[row_index].to_dict(), treatment_value)