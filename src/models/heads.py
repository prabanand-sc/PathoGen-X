import torch
import torch.nn as nn
from typing import Tuple

class CoxSurvivalHead(nn.Module):
    """
    Survival prediction head (Cox Loss compatible).
    
    Input: (Batch, Hidden_Dim)
    Output: (Batch, 1) - Log Hazard Ratio
    """
    def __init__(self, input_dim: int = 32, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Returns Logits (Log Hazard)
        return self.net(x)
