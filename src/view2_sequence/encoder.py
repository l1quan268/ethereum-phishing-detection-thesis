"""Shared View 2 sequence encoder, dataset, and collate_fn for standalone GRU and Fusion."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset

TOKENS = ["dir", "src", "amt", "cnt", "dt", "newcp", "err", "method"]


class View2SequenceEncoder(nn.Module):
    """GRU + masked attention pooling + LayerNorm(hidden) encoder returning h2 in R^{B x hidden}."""

    def __init__(
        self,
        vocab_sizes: dict[str, int],
        emb: int = 32,
        hidden: int = 64,
        dropout: float = 0.2,
        max_pos: int = 512,
    ):
        super().__init__()
        self.hidden_dim = hidden
        self.emb = nn.ModuleDict({k: nn.Embedding(vocab_sizes[k], emb, padding_idx=0) for k in TOKENS})
        self.pos = nn.Embedding(max_pos, emb)
        self.drop = nn.Dropout(dropout)
        self.gru = nn.GRU(emb, hidden, batch_first=True)
        self.att = nn.Linear(hidden, 1)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, x: dict[str, torch.Tensor], mask: torch.Tensor) -> torch.Tensor:
        h = sum(self.emb[k](x[k]) for k in TOKENS)
        seq_len = mask.shape[1]
        h = h + self.pos(torch.arange(seq_len, device=mask.device)).unsqueeze(0)
        h, _ = self.gru(self.drop(h))
        scores = self.att(h).squeeze(-1).masked_fill(mask == 0, -1e9)
        has_v2 = mask.sum(1, keepdim=True) > 0
        weights = torch.softmax(scores, dim=1) * has_v2
        pooled = (weights.unsqueeze(-1) * h).sum(1)
        return self.norm(pooled)

    def encode(self, x: dict[str, torch.Tensor], mask: torch.Tensor) -> torch.Tensor:
        return self.forward(x, mask)


class View2Dataset(Dataset):
    """Dataset View 2 can chinh theo thu tu sample_id cho Fusion va danh gia."""

    def __init__(
        self,
        data: dict[str, np.ndarray],
        index: pd.DataFrame,
        sample_ids: Sequence[str] | None = None,
        labels: Sequence[int] | np.ndarray | None = None,
    ):
        idx_sids = index["sample_id"].astype(str).tolist()
        sid_to_pos = {sid: i for i, sid in enumerate(idx_sids)}
        if sample_ids is None:
            order = list(range(len(idx_sids)))
            self.sample_ids = idx_sids
        else:
            self.sample_ids = [str(s) for s in sample_ids]
            missing = [s for s in self.sample_ids if s not in sid_to_pos]
            if missing:
                raise KeyError(f"Thieu {len(missing)} sample_id trong View2 index, vd: {missing[:3]}")
            order = [sid_to_pos[s] for s in self.sample_ids]

        self.order = np.asarray(order, dtype=np.int64)
        self.x = {k: np.asarray(data[k], dtype=np.int64)[self.order] for k in TOKENS}
        self.mask = np.asarray(data["mask"], dtype=np.int64)[self.order]
        self.labels = None if labels is None else np.asarray(labels)
        if self.labels is not None and len(self.labels) != len(self.sample_ids):
            raise ValueError("Do dai labels khong khop sample_ids")

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, i: int) -> dict:
        m = torch.as_tensor(self.mask[i], dtype=torch.long)
        item = {
            "sample_id": self.sample_ids[i],
            "x": {k: torch.as_tensor(self.x[k][i], dtype=torch.long) for k in TOKENS},
            "mask": m,
            "has_v2": bool(m.sum().item() > 0),
        }
        if self.labels is not None:
            item["label"] = self.labels[i]
        return item


def collate_fn(batch: list[dict]) -> dict:
    """Gop batch va cat dong theo do dai lon nhat trong batch, tra ve them has_v2."""
    masks = torch.stack([b["mask"] for b in batch])
    lb = max(int(masks.sum(1).max().item()), 1)
    out = {
        "sample_id": [b["sample_id"] for b in batch],
        "x": {k: torch.stack([b["x"][k][:lb] for b in batch]) for k in TOKENS},
        "mask": masks[:, :lb],
        "has_v2": masks.sum(1) > 0,
    }
    if "label" in batch[0]:
        out["label"] = torch.as_tensor([b["label"] for b in batch])
    return out
