import torch
import torch.nn as nn
from typing import Dict

from src.models.encoders import PathologyEncoder, GenomicEncoder
from src.models.heads import CoxSurvivalHead

class Baseline_PathoHR(nn.Module):
    """
    Baseline 1: Unimodal PathoHR (WSI Only)
    
    Replicates the PathoHR paper (Unimodal Deep Learning).
    
    Input: WSI Patches (B, N, 1024)
    Output: Risk Score
    """
    def __init__(self, dim_wsi: int = 1024, dropout: float = 0.25):
        super().__init__()
        self.encoder = PathologyEncoder(input_dim=dim_wsi, hidden_dim=256, dropout=dropout)
        # Head takes global embedding (1024)
        self.head = CoxSurvivalHead(input_dim=1024, hidden_dim=512)

    def forward(self, x_wsi: torch.Tensor, *args, **kwargs) -> Dict[str, torch.Tensor]:
        h_wsi = self.encoder(x_wsi) # (B, 1024)
        logits = self.head(h_wsi)   # (B, 1)
        return {'logits': logits}

class Baseline_SNN(nn.Module):
    """
    Baseline 2: Unimodal SNN (Genomics Only)
    
    Establishes the predictive power of clinical/genomic data alone.
    
    Input: Gene Expression (B, 2000)
    Output: Risk Score
    """
    def __init__(self, dim_gene: int = 2000, dropout: float = 0.1):
        super().__init__()
        self.encoder = GenomicEncoder(input_dim=dim_gene, output_dim=256, dropout=dropout)
        # Head takes gene embedding (256)
        self.head = CoxSurvivalHead(input_dim=256, hidden_dim=128)

    def forward(self, x_gene: torch.Tensor, *args, **kwargs) -> Dict[str, torch.Tensor]:
        h_gene = self.encoder(x_gene) # (B, 256)
        logits = self.head(h_gene)    # (B, 1)
        return {'logits': logits}

class Baseline_Concat_BiModal(nn.Module):
    """
    Baseline 3: Early Fusion (Concatenation)
    
    Naive multi-modal approach: Concatenates feature vectors.
    
    Input: WSI Patches + Gene Expression
    Output: Risk Score
    """
    def __init__(self, dim_wsi: int = 1024, dim_gene: int = 2000):
        super().__init__()
        self.wsi_enc = PathologyEncoder(input_dim=dim_wsi)
        self.gene_enc = GenomicEncoder(input_dim=dim_gene, output_dim=256)
        
        # Concat Dimension: 1024 (WSI) + 256 (Gene) = 1280
        self.head = CoxSurvivalHead(input_dim=1280, hidden_dim=512)

    def forward(self, x_wsi: torch.Tensor, x_gene: torch.Tensor, *args, **kwargs) -> Dict[str, torch.Tensor]:
        h_wsi = self.wsi_enc(x_wsi)   # (B, 1024)
        h_gene = self.gene_enc(x_gene) # (B, 256)
        
        # Concatenate Features
        h_fused = torch.cat([h_wsi, h_gene], dim=1) # (B, 1280)
        
        logits = self.head(h_fused)   # (B, 1)
        return {'logits': logits}

class Baseline_CrossAttn(nn.Module):
    """
    Baseline 4: Attention Fusion (Simulating PathoHR-M from PathoHR paper)
    
    Query: Genomics (Context)
    Key/Value: WSI (Source)
    
    Input: WSI Patches + Gene Expression
    """
    def __init__(self, dim_wsi: int = 1024, dim_gene: int = 2000, embed_dim: int = 256):
        super().__init__()
        self.wsi_enc = PathologyEncoder(input_dim=dim_wsi) # Returns (B, 1024)
        self.gene_enc = GenomicEncoder(input_dim=dim_gene, output_dim=embed_dim) # Returns (B, 256)
        
        # Projections to common dimension for attention
        self.proj_wsi = nn.Linear(1024, embed_dim) # Project WSI to 256
        # Gene is already 256
        
        # Cross Attention
        self.cross_attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(0.1)
        
        self.head = CoxSurvivalHead(input_dim=embed_dim, hidden_dim=128)

    def forward(self, x_wsi: torch.Tensor, x_gene: torch.Tensor, *args, **kwargs) -> Dict[str, torch.Tensor]:
        # Encodings
        h_wsi_raw = self.wsi_enc(x_wsi)    # (B, 1024)
        h_gene = self.gene_enc(x_gene)     # (B, 256)
        
        # Prepare for Attention
        # Query: Gene (Context) -> (B, 1, 256)
        query = h_gene.unsqueeze(1)
        
        # Key/Value: WSI (Projected) -> (B, 1, 256)
        # Note: Ideally cross-attention attends over PATCHES. 
        # But PathoHR-M often attends over global embeddings if computational cost is concern.
        # If we had sequence of embeddings, we'd use that.
        # Here we follow "Concept" of attending global vectors for fair comparison with pooled encs.
        
        key_value = self.proj_wsi(h_wsi_raw).unsqueeze(1) # (B, 1, 256)
        
        # Attention
        attn_out, _ = self.cross_attn(query, key_value, key_value)
        
        
        # Residual + Norm
        h_fused = self.norm(query + self.dropout(attn_out)) # (B, 1, 256)
        h_fused = h_fused.squeeze(1) # (B, 256)
        
        logits = self.head(h_fused)
        return {'logits': logits}

