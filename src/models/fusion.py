import torch
import torch.nn as nn
from typing import Tuple

class LMF_TriModal(nn.Module):
    """
    Low-rank Multimodal Fusion (LMF) for WSI, Genomics, and Radiology.
    
    Instead of full tensor fusion (WSI x GENE x RAD), we use low-rank approximations.
    """
    def __init__(self, dim_wsi: int = 1024, dim_gene: int = 256, dim_rad: int = 512, rank: int = 32):
        super().__init__()
        self.rank = rank
        
        # 1. Project Modalities to Rank Space (No Bias)
        self.wsi_factor = nn.Linear(dim_wsi, rank, bias=False)
        self.gene_factor = nn.Linear(dim_gene, rank, bias=False)
        self.rad_factor = nn.Linear(dim_rad, rank, bias=False)
        
        # 2. Output Projection (Simulated by the Head taking the fused tensor)
        # But LMF typically sums the fused tensor to get output or passes it to classification head.
        # Here we just output the fused representation (Z).
        
        # Initialize weights specially for LMF factors
        nn.init.xavier_normal_(self.wsi_factor.weight)
        nn.init.xavier_normal_(self.gene_factor.weight)
        nn.init.xavier_normal_(self.rad_factor.weight)

    def forward(self, h_wsi: torch.Tensor, h_gene: torch.Tensor, h_rad: torch.Tensor) -> torch.Tensor:
        """
        Input:
            h_wsi: (Batch, 1024)
            h_gene: (Batch, 256)
            h_rad: (Batch, 512)
        Output:
            Fused Tensor Z: (Batch, Rank)
        """
        # Step 1: Modality-specific factors
        # Add 1 for the bias trick if desired, but we'll stick to simple projection for now
        # Or append 1 to input features for implicit bias handling.
        # Here we assume inputs are already processed encoders output.
        
        p_wsi = self.wsi_factor(h_wsi)    # (B, R)
        p_gene = self.gene_factor(h_gene) # (B, R)
        p_rad = self.rad_factor(h_rad)    # (B, R)
        
        # Step 2: Fusion via Element-wise Product
        z = p_wsi * p_gene * p_rad        # (B, R)
        
        return z
