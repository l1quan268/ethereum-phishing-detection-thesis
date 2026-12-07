"""View-specific encoders returning L2/LayerNorm-normalized 64-d embeddings."""
from __future__ import annotations

import torch
from torch import nn

from src.view2_sequence.encoder import View2SequenceEncoder

__all__ = ["View1MLPEncoder", "View2SequenceEncoder", "View3GraphEncoder"]


class View1MLPEncoder(nn.Module):
    """MLP encoder for preprocessed View 1 features (primary config: no_age_rec)."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        mid_dim: int = 128,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, mid_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mid_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, x1: torch.Tensor) -> torch.Tensor:
        return self.net(x1)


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
