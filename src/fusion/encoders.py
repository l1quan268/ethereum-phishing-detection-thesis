"""Encoder tung View (h_v, 64 chieu). View 1 va View 2 import tu thu muc cua View do; View 3 la cho trong."""
from __future__ import annotations

import torch
from torch import nn

from src.view1_account.encoder import View1MLPEncoder  # 55 -> 128 -> 64, khong LayerNorm (giong MLP View 1)
from src.view2_sequence.encoder import View2SequenceEncoder

__all__ = ["View1MLPEncoder", "View2SequenceEncoder", "View3GraphEncoder"]


class View3GraphEncoder(nn.Module):
    """Interface / slot for View 3 ego-graph encoder (GCN/GAT) returning h3 in R^{B x 64}."""

    def __init__(
        self,
        in_dim: int = 64,
        hidden_dim: int = 64,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, x3: torch.Tensor) -> torch.Tensor:
        return self.net(x3)
