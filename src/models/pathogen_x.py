import torch
import torch.nn as nn
from typing import Tuple

from src.models.encoders import PathologyEncoder, GenomicEncoder, RadiologyEncoder
from src.models.fusion import LMF_TriModal
from src.models.heads import CoxSurvivalHead

class PathoGenX(nn.Module):
    """
    PathoGen-X Main Model Wrapper.
    
    Architecture:
    1. Unimodal Encoders:
        - Pathology: Gated Attention (Slide-level).
        - Genomics: SNN.
        - Radiology: Projection.
    2. Fusion:
        - Low-rank Multimodal Fusion (LMF).
    3. Prediction Head:
        - Cox Survival Head (MLP).
    """
    def __init__(self, 
                 dim_wsi: int = 1024, 
                 dim_gene: int = 2000, 
                 dim_rad: int = 512, 
                 rank: int = 64, 
                 dropout: float = 0.25):
        super().__init__()
        
        # 1. Encoders
        self.wsi_encoder = PathologyEncoder(input_dim=dim_wsi, hidden_dim=256, dropout=dropout)
        self.gene_encoder = GenomicEncoder(input_dim=dim_gene, output_dim=256, dropout=0.1)
        self.rad_encoder = RadiologyEncoder(input_dim=dim_rad, output_dim=512)
        
        # 2. Fusion
        # WSI: 1024 -> Rank
        # Gene: 256 -> Rank
        # Rad: 512 -> Rank
        self.fusion_layer = LMF_TriModal(dim_wsi=1024, dim_gene=256, dim_rad=512, rank=rank)
        
        # 3. Head
        self.head = CoxSurvivalHead(input_dim=rank, hidden_dim=rank // 2)

    def forward(self, 
                x_wsi: torch.Tensor, 
                x_gene: torch.Tensor, 
                x_rad: torch.Tensor) -> torch.Tensor:
        """
        Input:
            x_wsi: (Batch, N_patches, 1024)
            x_gene: (Batch, 2000)
            x_rad: (Batch, 512)
        Output:
            Logits (Risk Score): (Batch, 1)
        """
        # Encode Modalities
        h_wsi = self.wsi_encoder(x_wsi)    # (B, 1024)
        h_gene = self.gene_encoder(x_gene) # (B, 256)
        h_rad = self.rad_encoder(x_rad)    # (B, 512)
        
        # Fuse
        z_fused = self.fusion_layer(h_wsi, h_gene, h_rad) # (B, Rank)
        
        # Predict
        logits = self.head(z_fused)        # (B, 1)
        
        return logits
