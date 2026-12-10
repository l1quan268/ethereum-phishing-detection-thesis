"""Attention Fusion (RESEARCH_DESIGN_VI Sec 2.6) and unified 7-combo Classifier."""
from __future__ import annotations

import torch
from torch import nn

VALID_COMBOS = ("1", "2", "3", "12", "13", "23", "123")


def combo_to_mask(combo: str) -> tuple[bool, bool, bool]:
    if combo not in VALID_COMBOS:
        raise ValueError(f"view_combination phai thuoc {VALID_COMBOS}, nhan duoc {combo!r}")
    return ("1" in combo, "2" in combo, "3" in combo)


class AttentionFusion(nn.Module):
    """
    alpha_v = softmax(q^T tanh(W h_v)) voi view_mask truoc softmax;
    h = sum_v alpha_v * h_v.
    """

    def __init__(self, dim: int = 64, attn_dim: int = 64):
        super().__init__()
        self.W = nn.Linear(dim, attn_dim)
        self.q = nn.Linear(attn_dim, 1, bias=False)

    def forward(
        self,
        hs: list[torch.Tensor],
        view_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # H: [B, 3, dim], view_mask: [B, 3] bool
        h_stack = torch.stack(hs, dim=1)
        scores = self.q(torch.tanh(self.W(h_stack))).squeeze(-1)
        scores = scores.masked_fill(~view_mask, -1e9)
        has_any = view_mask.any(dim=1, keepdim=True)
        alpha = torch.softmax(scores, dim=1) * has_any
        fused = (alpha.unsqueeze(-1) * h_stack).sum(dim=1)
        return fused, alpha


class FusionClassifier(nn.Module):
    """
    Mo hinh Fusion thong nhat cho ca 7 cau hinh (1, 2, 3, 12, 13, 23, 123).
    Giu nguyen dung luong AttentionFusion va Classifier head khi ablation.
    """

    def __init__(
        self,
        combo: str = "123",
        v1_encoder: nn.Module | None = None,
        v2_encoder: nn.Module | None = None,
        v3_encoder: nn.Module | None = None,
        dim: int = 64,
        dropout: float = 0.2,
        v1_layernorm: bool = False,
    ):
        super().__init__()
        self.combo = combo
        self.use_v1, self.use_v2, self.use_v3 = combo_to_mask(combo)
        if self.use_v1 and v1_encoder is None:
            raise ValueError("Can v1_encoder cho cau hinh co View 1")
        if self.use_v2 and v2_encoder is None:
            raise ValueError("Can v2_encoder cho cau hinh co View 2")
        if self.use_v3 and v3_encoder is None:
            raise ValueError("Can v3_encoder cho cau hinh co View 3")

        self.v1_encoder = v1_encoder
        self.v2_encoder = v2_encoder
        self.v3_encoder = v3_encoder
        self.v1_norm = nn.LayerNorm(dim) if (self.use_v1 and v1_layernorm) else None
        self.dim = dim
        self.fusion = AttentionFusion(dim=dim, attn_dim=dim)
        self.head = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
        )

    def encode_views(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if "v1" in batch:
            bsz, dev = batch["v1"].shape[0], batch["v1"].device
        elif "v2_mask" in batch:
            bsz, dev = batch["v2_mask"].shape[0], batch["v2_mask"].device
        elif "v3_center" in batch:
            bsz, dev = batch["v3_center"].shape[0], batch["v3_center"].device
        elif "v3" in batch:
            bsz, dev = batch["v3"].shape[0], batch["v3"].device
        else:
            raise ValueError("Batch khong co dau vao view nao")

        zeros = torch.zeros(bsz, self.dim, device=dev)
        h1 = self.v1_encoder(batch["v1"]) if self.use_v1 else zeros
        if self.v1_norm is not None:
            h1 = self.v1_norm(h1)
        h2 = self.v2_encoder(batch["v2_x"], batch["v2_mask"]) if self.use_v2 else zeros
        if self.use_v3:
            h3 = self.v3_encoder(batch) if "v3_center" in batch else self.v3_encoder(batch["v3"])
        else:
            h3 = zeros

        view_mask = torch.zeros(bsz, 3, dtype=torch.bool, device=dev)
        if self.use_v1:
            view_mask[:, 0] = True
        if self.use_v2:
            if "has_v2" in batch:
                view_mask[:, 1] = batch["has_v2"].to(device=dev, dtype=torch.bool)
            else:
                view_mask[:, 1] = batch["v2_mask"].sum(dim=1) > 0
        if self.use_v3:
            if "has_v3" in batch:
                view_mask[:, 2] = batch["has_v3"].to(device=dev, dtype=torch.bool)
            else:
                view_mask[:, 2] = True

        fused, alpha = self.fusion([h1, h2, h3], view_mask)
        return fused, alpha, view_mask

    def forward(self, batch: dict) -> torch.Tensor:
        fused, _, _ = self.encode_views(batch)
        return self.head(fused).squeeze(-1)
