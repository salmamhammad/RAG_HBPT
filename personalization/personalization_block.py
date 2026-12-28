# phase3_personalization/personalization_block_T.py
import torch
import torch.nn as nn
from .hybrid_fusion import compute_mmd_loss


class PersonalizationBlock(nn.Module):
    """
    Variant semantics (K arms, reference = arm 0):
        'full'         : (pred_i - pred_0) + MLP_siamese(h_i, h_0)
        'no_siamese'   : pred_i - pred_0
        'no_moe'       : (pred_i - pred_0) + Linear_siamese(h_i, h_0)   # linear variant of 'full'
        'no_nonlinear' : (1 - similarity_i) * (pred_i - pred_0)
    For K = 2 this reduces to the original behaviour.
    """
    def __init__(self, config, variant='full'):
        super().__init__()
        embed_dim = config.get('embed_dim', 768)
        out_dim   = config.get('out_dim', 1)
        num_arms  = config.get('num_treatment_arms', 2)

        self.embed_dim = embed_dim
        self.num_arms  = num_arms
        self.variant   = variant
        self.epsilon    = config.get('epsilon', 0.01)
        self.lambda_mmd = config.get('lambda_mmd', 0.1)
        dropout         = config.get('dropout', 0.2)

        
        hidden = config.get('outcome_hidden', [128, 64])
        prev = embed_dim + num_arms
        layers = []
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        self.outcome_hidden = nn.Sequential(*layers)
        self.outcome_out    = nn.Linear(prev, out_dim)
        self.hidden_dim     = prev

       
        if variant == 'full':
            s_hidden = config.get('siamese_hidden', [128, 64])
            prev = self.hidden_dim * 2
            s_layers = []
            for h in s_hidden:
                s_layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
                prev = h
            s_layers.append(nn.Linear(prev, out_dim))
            self.siamese = nn.Sequential(*s_layers)
            nn.init.normal_(self.siamese[-1].weight, std=0.01)
            nn.init.zeros_(self.siamese[-1].bias)

        elif variant == 'no_moe':
            # Linear Siamese (single affine) 
            self.siamese = nn.Linear(self.hidden_dim * 2, out_dim)
            nn.init.normal_(self.siamese.weight, std=0.01)
            nn.init.zeros_(self.siamese.bias)

        else:
            self.siamese = None

        # Learnable covariance for Mahalanobis similarity
        self.cov_param = nn.Parameter(torch.eye(self.hidden_dim) * 0.1)

    # ------------------------------------------------------------------
    def _mahalanobis(self, x, y):
        diff = x - y
        cov  = torch.mm(self.cov_param, self.cov_param.t()) \
               + 1e-6 * torch.eye(self.hidden_dim, device=x.device)
        inv_cov = torch.inverse(cov)
        d2 = torch.einsum('bi,ij,bj->b', diff, inv_cov, diff)
        return torch.sqrt(d2 + 1e-8)

    # ------------------------------------------------------------------
    def forward(self, patient_embedding, treatment_onehot,
                y_true=None, treatment_idx=None, sample_weights=None):
        N = patient_embedding.shape[0]
        K = self.num_arms
        H = self.hidden_dim
        device = patient_embedding.device

        # ---- Evaluate g(x, onehot(t)) for every arm in one shot ----
        eye   = torch.eye(K, device=device)                              
        emb_k = patient_embedding.unsqueeze(0).expand(K, -1, -1)        
        oh_k  = eye.unsqueeze(1).expand(-1, N, -1)                      

        x_all   = torch.cat([emb_k, oh_k], dim=-1).reshape(K * N, -1)     
        h_all   = self.outcome_hidden(x_all).view(K, N, H)                
        pred_all = self.outcome_out(h_all.reshape(K * N, -1)).view(K, N, -1) 

        h_ref, pred_ref = h_all[0], pred_all[0]                        

        # ---- Build K-1 contrasts ----
        cates, sims, mmds = [], [], []
        for i in range(1, K):
            h_i, pred_i = h_all[i], pred_all[i]

            if self.variant == 'no_siamese':
                cate_i = pred_i - pred_ref

            elif self.variant == 'no_nonlinear':
                sim_i  = torch.exp(-self._mahalanobis(h_i, h_ref))
                cate_i = (1 - sim_i.unsqueeze(1)) * (pred_i - pred_ref)

            else:  
                delta  = self.siamese(torch.cat([h_i, h_ref], dim=1))
                cate_i = (pred_i - pred_ref) + delta

            sim_i = torch.exp(-self._mahalanobis(h_i, h_ref))
            mmd_i = compute_mmd_loss(h_i, h_ref)

            cates.append(cate_i)
            sims.append(sim_i)
            mmds.append(mmd_i)

        cate       = torch.cat(cates, dim=1)                   
        similarity = torch.stack(sims, dim=1).mean(dim=1)       
        mmd_loss   = torch.stack(mmds).mean()                 

        # ---- Loss ----
        loss = L_factual = L_CATE = L_MMD = None
        if y_true is not None and treatment_idx is not None:
            
            factual_pred = pred_all[treatment_idx, torch.arange(N)]  

            if sample_weights is not None:
                L_factual = torch.mean(sample_weights.unsqueeze(1)
                                       * (factual_pred - y_true) ** 2)
            else:
                L_factual = torch.mean((factual_pred - y_true) ** 2)

            L_CATE = torch.mean((1 - similarity.unsqueeze(1)) * (cate ** 2))
            L_MMD  = mmd_loss
            loss   = L_factual + self.epsilon * L_CATE + self.lambda_mmd * L_MMD

        return {
            'pred_all':   pred_all,       
            'cate':       cate,          
            'similarity': similarity,     
            'mmd_loss':   mmd_loss,
            'h_all':      h_all,          
            'loss':       loss,
            'L_factual':  L_factual,
            'L_CATE':     L_CATE,
            'L_MMD':      L_MMD,
        }