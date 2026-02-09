import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

class PathologyEncoder(nn.Module):
    """
    Encodes a bag of patch embeddings into a single global slide representation
    using Gated Attention Pooling.
    
    Input: (Batch, N_patches, 1024)
    Output: (Batch, 1024)
    """
    def __init__(self, input_dim: int = 1024, hidden_dim: int = 256, dropout: float = 0.25):
        super().__init__()
        self.attention_a = nn.Linear(input_dim, hidden_dim)
        self.attention_b = nn.Linear(input_dim, hidden_dim)
        self.attention_c = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, return_attn: bool = False) -> torch.Tensor:
        # x: (B, N, 1024)
        a = torch.tanh(self.attention_a(x))   # (B, N, 256)
        b = torch.sigmoid(self.attention_b(x)) # (B, N, 256) (Gating)
        A = self.attention_c(a * b)            # (B, N, 1)
        
        # Softmax over patches
        A = F.softmax(A, dim=1)                # (B, N, 1)
        
        # Weighted sum
        M = torch.sum(x * A, dim=1)            # (B, 1024)
        out = self.dropout(M)
        
        if return_attn:
            return out, A
        return out

class GenomicEncoder(nn.Module):
    """
    Self-Normalizing Neural Network (SNN) for genomic feature encoding.
    
    Input: (Batch, 2000)
    Output: (Batch, 256)
    """
    def __init__(self, input_dim: int = 2000, output_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.SELU(),
            nn.AlphaDropout(dropout),
            nn.Linear(1024, 512),
            nn.SELU(),
            nn.AlphaDropout(dropout),
            nn.Linear(512, output_dim),
            nn.SELU()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class RadiologyEncoder(nn.Module):
    """
    Projection block for Radiology features.
    
    Input: (Batch, 512)
    Output: (Batch, 512)
    """
    def __init__(self, input_dim: int = 512, output_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
