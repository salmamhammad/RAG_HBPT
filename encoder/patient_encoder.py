# encoder/patient_encoder.py

import torch
import torch.nn as nn
from .brain_gnn import BrainGNN
from .temporal_transformer import TemporalTransformer
from .clinical_encoder import ClinicalEncoder
from .csv_encoder import CSVEncoder
from .fusion import FusionModule

class PatientEncoder(nn.Module):
    def __init__(self, config: dict):
        """
        config: dictionary containing hyperparameters:
            - embed_dim: final embedding dimension (e.g., 768)
            - clinical_in_dim: number of clinical features
            - fc_in_dim: number of brain regions (default 116)
            - temporal_in_dim: number of AAL regions (default 116)
            - csv_config: optional dict for CSVEncoder
            - num_heads: for attention
            - ...
        """
        super().__init__()
        self.embed_dim = config.get('embed_dim', 768)

        self.brain_encoder = BrainGNN(
            in_dim=config.get('fc_in_dim', 116),
            out_dim=self.embed_dim
        )
        self.temporal_encoder = TemporalTransformer(
            in_dim=config.get('temporal_in_dim', 116),
            out_dim=self.embed_dim
        )
        self.clinical_encoder = ClinicalEncoder(
            in_dim=config.get('clinical_in_dim', 10),
            out_dim=self.embed_dim
        )
        # Optional CSV encoder
        self.csv_encoder = None
        if 'csv_config' in config:
            self.csv_encoder = CSVEncoder(config['csv_config'], out_dim=self.embed_dim)

        self.fusion = FusionModule(self.embed_dim)
        self.text_projection = torch.nn.Linear(768, 384) 

    def forward(self, data: dict) -> dict:
        """
        data: dictionary from Phase1 with keys:
            - 'fc_matrix': (batch, N, N) if batch, or (N, N) if single.
            - 'aal_labels': (batch, T, N) or (T, N)
            - 'features': dict with clinical features (e.g., Age, EDSS)
            - optionally 'csv_features': dict for additional CSV columns
        Returns: dict with 'E_fc', 'E_time', 'E_clinical', 'E_csv' (if any), 'E_fused'
        """
        # Ensure batch dimension
        def ensure_batch(tensor):
            if tensor.dim() == 2 and tensor.shape[0] != 1:
                return tensor.unsqueeze(0)
            return tensor

        fc = data.get('fc_matrix')
        if fc is not None:
            fc = ensure_batch(fc)
            E_fc = self.brain_encoder(fc)
        else:
            E_fc = None

        timeseries = data.get('aal_labels')  
        if timeseries is not None:
            timeseries = ensure_batch(timeseries)
            E_time = self.temporal_encoder(timeseries)
        else:
            E_time = None

        clinical = data.get('features')
        if clinical is not None:
          
            clinical_vals = []
            for key, val in clinical.items():
                if torch.is_tensor(val) and val.dim() == 1:
                    clinical_vals.append(val.float())
                else:
                    # maybe handle non-tensor
                    pass
            if clinical_vals:
                clinical_vec = torch.stack(clinical_vals, dim=1) if len(clinical_vals) > 1 else clinical_vals[0].unsqueeze(1)
                E_clinical = self.clinical_encoder(clinical_vec)
            else:
                E_clinical = None
        else:
            E_clinical = None

        # CSV encoder if provided
        E_csv = None
        if self.csv_encoder is not None and 'csv_features' in data:
            E_csv = self.csv_encoder(data['csv_features'])

        if E_fc is not None and E_time is not None and E_clinical is not None:
            E_fused = self.fusion(E_fc, E_time, E_clinical)
        else:
            # If some missing, concatenate available ones and pass through MLP
            available = [e for e in [E_fc, E_time, E_clinical, E_csv] if e is not None]
            if len(available) == 1:
                E_fused = available[0]
            else:
                concat = torch.cat(available, dim=1)
                proj = nn.Linear(concat.size(1), self.embed_dim).to(concat.device)
                E_fused = proj(concat)
        E_fused_text = self.text_projection(E_fused) 
        result = {
            'E_fc': E_fc,
            'E_time': E_time,
            'E_clinical': E_clinical,
            'E_csv': E_csv,
            'E_fused': E_fused,
            'E_fused_text': E_fused_text
        }
        return result