"""Encoder tung View (h_v, 64 chieu). Ca 3 View deu import tu thu muc cua View do; giu View3EmbeddingEncoder cho --v3-npz."""
from __future__ import annotations

import torch
from torch import nn

from src.view1_account.encoder import View1MLPEncoder  # 55 -> 128 -> 64, khong LayerNorm (giong MLP View 1)
from src.view2_sequence.encoder import View2SequenceEncoder
from src.view3_egograph.encoder import View3GraphEncoder

__all__ = ["View1MLPEncoder", "View2SequenceEncoder", "View3GraphEncoder", "View3EmbeddingEncoder"]


class View3EmbeddingEncoder(nn.Module):
    """Tuy chon cho --v3-npz (embedding dong bang) -> h3 in R^{B x 64}."""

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
