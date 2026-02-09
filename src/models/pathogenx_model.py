"""
PathoGen-X: Multimodal Fusion Model
Gated Attention Fusion for Tri-modal Survival Prediction.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class AttnPooling(nn.Module):
    """Attention-based Multi-Instance Learning pooling."""
    def __init__(self, input_dim=1024, inner_dim=256):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(input_dim, inner_dim),
            nn.Tanh(),
            nn.Linear(inner_dim, 1)
        )

    def forward(self, x):
        # x: (B, N_patches, Dim)
        attn_weights = self.attention(x) # (B, N_patches, 1)
        attn_weights = F.softmax(attn_weights, dim=1)
        
        pooled = torch.sum(attn_weights * x, dim=1) # (B, Dim)
        return pooled, attn_weights

class PathoGenXModel(nn.Module):
    def __init__(self, 
                 omics_dim=2000, 
                 wsi_dim=1024, 
                 mri_dim=512, 
                 fusion_dim=256):
        super().__init__()
        
        # 1. Individual Encoders (Projection Layers)
        self.omics_enc = nn.Sequential(
            nn.Linear(omics_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, fusion_dim)
        )
        
        self.wsi_pool = AttnPooling(input_dim=wsi_dim, inner_dim=256)
        self.wsi_enc = nn.Sequential(
            nn.Linear(wsi_dim, fusion_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        self.mri_enc = nn.Sequential(
            nn.Linear(mri_dim, fusion_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        # 2. Gated Fusion Mechanism
        # Learns a weight for each modality
        self.fusion_gate = nn.Sequential(
            nn.Linear(fusion_dim * 3, 3),
            nn.Softmax(dim=1)
        )

        # 3. Survival Head (Hazard Prediction)
        self.hazard_head = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.ReLU(),
            nn.Linear(fusion_dim // 2, 1) # Log-hazard for Cox Loss
        )

    def forward(self, omics, wsi, mri):
        # Encoders
        h_omics = self.omics_enc(omics) # (B, fusion_dim)
        
        # WSI: Handle MIL if wsi has 3 dims (B, N, D) or 2 dims (B, D)
        if wsi.dim() == 3:
            h_wsi_pooled, _ = self.wsi_pool(wsi)
            h_wsi = self.wsi_enc(h_wsi_pooled)
        else:
            h_wsi = self.wsi_enc(wsi)
            
        h_mri = self.mri_enc(mri) # (B, fusion_dim)

        # Concatenate and Gate
        combined = torch.cat([h_omics, h_wsi, h_mri], dim=1)
        gates = self.fusion_gate(combined) # (B, 3)
        
        # Weighted Fusion
        fused = (gates[:, 0:1] * h_omics) + \
                (gates[:, 1:2] * h_wsi) + \
                (gates[:, 2:3] * h_mri)
        
        hazard = self.hazard_head(fused)
        return hazard, gates

if __name__ == "__main__":
    # Test Forward Pass
    model = PathoGenXModel()
    o = torch.randn(8, 2000)
    w = torch.randn(8, 50, 1024)
    m = torch.randn(8, 512)
    
    haz, gates = model(o, w, m)
    print(f"Hazard Output: {haz.shape}") # (8, 1)
    print(f"Modality Weights: {gates[0]}") # (3,)
