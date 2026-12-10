"""Dataset va collate_fn can chinh theo sample_id cho Fusion (View 1 + View 2 + View 3)."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

from src.view2_sequence.encoder import TOKENS
from src.view3_egograph.dataset import View3GraphStore, collate_graphs


class MultiViewDataset(Dataset):
    """Can chinh tuyet doi View 1, View 2, View 3 theo thu tu sample_id."""

    def __init__(
        self,
        sample_ids: Sequence[str],
        x1: np.ndarray | None = None,
        v2_data: dict[str, np.ndarray] | None = None,
        v2_index: pd.DataFrame | None = None,
        x3: np.ndarray | None = None,
        has_v3: np.ndarray | None = None,
        v3_store: View3GraphStore | None = None,
        labels: Sequence[int] | np.ndarray | None = None,
    ):
        self.sample_ids = [str(s) for s in sample_ids]
        n = len(self.sample_ids)
        self.x1 = None if x1 is None else np.asarray(x1, dtype=np.float32)
        if self.x1 is not None and len(self.x1) != n:
            raise ValueError("Do dai x1 khong khop sample_ids")

        if v2_data is not None and v2_index is not None:
            idx_sids = v2_index["sample_id"].astype(str).tolist()
            sid_to_pos = {sid: i for i, sid in enumerate(idx_sids)}
            missing = [s for s in self.sample_ids if s not in sid_to_pos]
            if missing:
                raise KeyError(f"Thieu {len(missing)} sample_id trong View 2 index, vd: {missing[:3]}")
            order = np.asarray([sid_to_pos[s] for s in self.sample_ids], dtype=np.int64)
            self.v2_x = {k: np.asarray(v2_data[k], dtype=np.int64)[order] for k in TOKENS}
            self.v2_mask = np.asarray(v2_data["mask"], dtype=np.int64)[order]
        else:
            self.v2_x = None
            self.v2_mask = None

        self.x3 = None if x3 is None else np.asarray(x3, dtype=np.float32)
        if self.x3 is not None and len(self.x3) != n:
            raise ValueError("Do dai x3 khong khop sample_ids")
        self.has_v3 = None if has_v3 is None else np.asarray(has_v3, dtype=bool)
        self.v3_store = v3_store
        if self.v3_store is not None:
            miss3 = [s for s in self.sample_ids if s not in self.v3_store.pos]
            if miss3:
                raise KeyError(f"Thieu {len(miss3)} sample_id trong View 3 graphs, vd: {miss3[:3]}")
        self.labels = None if labels is None else np.asarray(labels, dtype=np.int64)
        if self.labels is not None and len(self.labels) != n:
            raise ValueError("Do dai labels khong khop sample_ids")

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, i: int) -> dict:
        item: dict = {"sample_id": self.sample_ids[i]}
        if self.x1 is not None:
            item["v1"] = torch.as_tensor(self.x1[i], dtype=torch.float32)
        if self.v2_x is not None and self.v2_mask is not None:
            m = torch.as_tensor(self.v2_mask[i], dtype=torch.long)
            item["v2_x"] = {k: torch.as_tensor(self.v2_x[k][i], dtype=torch.long) for k in TOKENS}
            item["v2_mask"] = m
            item["has_v2"] = bool(m.sum().item() > 0)
        if self.v3_store is not None:
            item["v3_graph"] = self.v3_store.graph(self.sample_ids[i])
        elif self.x3 is not None:
            item["v3"] = torch.as_tensor(self.x3[i], dtype=torch.float32)
            item["has_v3"] = bool(self.has_v3[i]) if self.has_v3 is not None else True
        if self.labels is not None:
            item["label"] = int(self.labels[i])
        return item


def fusion_collate_fn(batch: list[dict]) -> dict:
    """Collate cho MultiViewDataset: cat dong View 2 va gan co has_v2."""
    out: dict = {"sample_id": [b["sample_id"] for b in batch]}
    if "v1" in batch[0]:
        out["v1"] = torch.stack([b["v1"] for b in batch])
    if "v2_mask" in batch[0]:
        masks = torch.stack([b["v2_mask"] for b in batch])
        lb = max(int(masks.sum(1).max().item()), 1)
        out["v2_x"] = {k: torch.stack([b["v2_x"][k][:lb] for b in batch]) for k in TOKENS}
        out["v2_mask"] = masks[:, :lb]
        out["has_v2"] = masks.sum(1) > 0
    if "v3_graph" in batch[0]:
        out.update(collate_graphs([b["v3_graph"] for b in batch]))
    elif "v3" in batch[0]:
        out["v3"] = torch.stack([b["v3"] for b in batch])
        out["has_v3"] = torch.as_tensor([b["has_v3"] for b in batch], dtype=torch.bool)
    if "label" in batch[0]:
        out["label"] = torch.as_tensor([b["label"] for b in batch], dtype=torch.long)
    return out


class StratifiedPUBatchSampler(Sampler):
    """
    Batch cho nnPU giong View 1 (v02_train.stratified_batches): moi epoch hoan vi rieng L (s=1) va U (s=0),
    chia thanh k doan, batch i = doan i cua L + doan i cua U -> moi batch co mau co nhan, moi mau dung 1 lan.
    """

    def __init__(self, s: Sequence[int] | np.ndarray, batch_size: int, seed: int = 0):
        self.s = np.asarray(s, dtype=int)
        self.L, self.U = np.flatnonzero(self.s == 1), np.flatnonzero(self.s == 0)
        if len(self.L) == 0 or len(self.U) == 0:
            raise ValueError("can ca mau co nhan va khong nhan")
        self.k = max(1, min(int(np.ceil(len(self.s) / batch_size)), len(self.L)))
        self.gen = torch.Generator().manual_seed(int(seed))

    def __len__(self) -> int:
        return self.k

    def __iter__(self):
        pl = self.L[torch.randperm(len(self.L), generator=self.gen).numpy()]
        pu = self.U[torch.randperm(len(self.U), generator=self.gen).numpy()]
        for a, b in zip(np.array_split(pl, self.k), np.array_split(pu, self.k)):
            yield np.concatenate([a, b]).tolist()
