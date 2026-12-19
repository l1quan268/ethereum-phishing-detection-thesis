"""
Nap do thi View 3 (view3_graphs.npz), chuan hoa fit tren Train, Dataset va collate_fn.

Khong can PyTorch Geometric: batch = noi cac do thi nho, chi so canh duoc cong offset (giong PyG Batch).
Dau ra collate_fn (khoa 'v3_*' de ghep vao fusion sau nay):
  v3_x [N, NODE_DIM], v3_edge_index [2, E] (chi so toan cuc), v3_edge_attr [E, EDGE_DIM], v3_edge_ch [E],
  v3_batch [N] (do thi cua tung nut), v3_center [B] (chi so nut tam), has_v3 [B] (co >= 1 doi tac)

Dac trung nut `truncated` (cot TRUNCATED_COL) bi DAT = 0 khi nap (mac dinh, drop_truncated=True) vi:
  1. Ro ri tuong lai: co duoc gan 1 lan cho moi doi tac theo lich su den t* LON NHAT trong cac vi tam
     co chung doi tac do (v00_collect_neighbors.collect_one / neighbor_store.meta), roi dung cho moi vi tam,
     ke ca vi co t* som hon -> vi pham point-in-time.
  2. Duong tat phu thuoc cach thu du lieu: co = 1 nghia la "> --max-records ban ghi" (nguong do minh dat
     luc thu); trunc_share cua BE ~0.76-0.80, cua P ~0.33-0.45.
Nhom 6 dac trung nut "do pho bien cua doi tac" (POPULARITY_FEATS: log_n_tx, log_deg_in, log_deg_out,
log_val_in_eth, log_val_out_eth, log_active_days) cung bi DAT = 0 khi nap (mac dinh, drop_popularity=True) vi:
  chan doan cho thay View 3 chu yeu dua vao viec doi tac "quen hay la": phep dem doi tac chung (khong mo hinh)
  da dat PR-AUC 0.91-0.92 o ca 3 bo, va Fusion 123 don alpha ~ 0.99 vao View 3.
  drop_popularity=False (--keep-popularity / --v3-keep-popularity) = bien the giu nguyen, ket qua hau to _v3pop.

Ban chinh con dung 7 dac trung nut: is_center, has_history, log_age_days, share_erc20, share_internal,
err_rate, is_contract. Dac trung CANH (EDGE_FEATS) giu nguyen. File .npz KHONG bi sua (chi sua ban sao trong
bo nho). Kich thuoc x van la NODE_DIM = 14 (7 cot co gia tri + 7 cot hang 0); cot hang 0 co do lech chuan 0
-> fit_scaler doi thanh 1 nen khong chia cho 0. drop_truncated=False / drop_popularity=False de chay ablation.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from src.view3_egograph.common import EDGE_DIM, NODE_DIM, NODE_FEATS

TRUNCATED_COL = NODE_FEATS.index("truncated")   # = 13
POPULARITY_FEATS = ["log_n_tx", "log_deg_in", "log_deg_out", "log_val_in_eth", "log_val_out_eth", "log_active_days"]
POPULARITY_COLS = [NODE_FEATS.index(f) for f in POPULARITY_FEATS]

# cot nhi phan / ty le: khong chuan hoa
NODE_BINARY = [0, 1, 8, 9, 11, 12, 13]
EDGE_BINARY = [5, 6, 7, 8, 9, 10, 11]


class View3GraphStore:
    def __init__(self, npz_path: str | Path, drop_truncated: bool = True, drop_popularity: bool = True):
        z = dict(np.load(npz_path, allow_pickle=False))
        self.sample_ids = [str(s) for s in z["sample_id"]]
        self.pos = {s: i for i, s in enumerate(self.sample_ids)}
        self.x, self.ei, self.ea, self.ech = z["x"], z["edge_index"], z["edge_attr"], z["edge_ch"]
        self.drop_truncated = bool(drop_truncated)
        if self.drop_truncated:                              # ro ri tuong lai + duong tat thu du lieu (xem docstring)
            self.x = self.x.copy()
            self.x[:, TRUNCATED_COL] = 0.0
        self.drop_popularity = bool(drop_popularity)
        if self.drop_popularity:                             # duong tat "doi tac quen / la" (xem docstring)
            if not self.drop_truncated:
                self.x = self.x.copy()
            self.x[:, POPULARITY_COLS] = 0.0
        self.nptr, self.eptr = z["node_ptr"], z["edge_ptr"]
        self.n_neighbors = z["n_neighbors"]
        self.node_mu = np.zeros(NODE_DIM, np.float32); self.node_sd = np.ones(NODE_DIM, np.float32)
        self.edge_mu = np.zeros(EDGE_DIM, np.float32); self.edge_sd = np.ones(EDGE_DIM, np.float32)

    def fit_scaler(self, train_ids: Sequence[str]) -> "View3GraphStore":
        """Trung binh / do lech chuan cot lien tuc, CHI tren do thi cua Train (nut doi tac va moi canh)."""
        rows_n, rows_e = [], []
        for s in train_ids:
            i = self.pos[str(s)]
            rows_n.append(self.x[self.nptr[i] + 1:self.nptr[i + 1]])
            rows_e.append(self.ea[self.eptr[i]:self.eptr[i + 1]])
        xn = np.concatenate(rows_n) if rows_n else np.zeros((0, NODE_DIM), np.float32)
        xe = np.concatenate(rows_e) if rows_e else np.zeros((0, EDGE_DIM), np.float32)
        if len(xn):
            self.node_mu, self.node_sd = xn.mean(0), xn.std(0)
        if len(xe):
            self.edge_mu, self.edge_sd = xe.mean(0), xe.std(0)
        self.node_mu[NODE_BINARY], self.node_sd[NODE_BINARY] = 0.0, 1.0
        self.edge_mu[EDGE_BINARY], self.edge_sd[EDGE_BINARY] = 0.0, 1.0
        self.node_sd = np.where(self.node_sd < 1e-6, 1.0, self.node_sd).astype(np.float32)
        self.edge_sd = np.where(self.edge_sd < 1e-6, 1.0, self.edge_sd).astype(np.float32)
        return self

    def graph(self, sid: str) -> dict:
        i = self.pos[str(sid)]
        x = (self.x[self.nptr[i]:self.nptr[i + 1]] - self.node_mu) / self.node_sd
        x[0] = self.x[self.nptr[i]]                         # nut tam giu nguyen (vector co dinh)
        e = (self.ea[self.eptr[i]:self.eptr[i + 1]] - self.edge_mu) / self.edge_sd
        return {"x": x.astype(np.float32), "edge_index": self.ei[:, self.eptr[i]:self.eptr[i + 1]],
                "edge_attr": e.astype(np.float32), "edge_ch": self.ech[self.eptr[i]:self.eptr[i + 1]],
                "has_v3": bool(self.n_neighbors[i] > 0)}


class View3Dataset(Dataset):
    def __init__(self, store: View3GraphStore, sample_ids: Sequence[str], labels=None):
        self.store = store
        self.sample_ids = [str(s) for s in sample_ids]
        miss = [s for s in self.sample_ids if s not in store.pos]
        if miss:
            raise KeyError(f"Thieu {len(miss)} sample_id trong view3_graphs, vd: {miss[:3]}")
        self.labels = None if labels is None else np.asarray(labels, dtype=np.int64)

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, i):
        item = {"sample_id": self.sample_ids[i], "v3": self.store.graph(self.sample_ids[i])}
        if self.labels is not None:
            item["label"] = int(self.labels[i])
        return item


def collate_graphs(graphs: list[dict]) -> dict:
    xs, eis, eas, echs, bat, cen = [], [], [], [], [], []
    off = 0
    for b, g in enumerate(graphs):
        n = len(g["x"])
        xs.append(g["x"]); eis.append(g["edge_index"] + off); eas.append(g["edge_attr"]); echs.append(g["edge_ch"])
        bat.append(np.full(n, b, np.int64)); cen.append(off)
        off += n
    return {
        "v3_x": torch.as_tensor(np.concatenate(xs), dtype=torch.float32),
        "v3_edge_index": torch.as_tensor(np.concatenate(eis, axis=1), dtype=torch.long),
        "v3_edge_attr": torch.as_tensor(np.concatenate(eas), dtype=torch.float32),
        "v3_edge_ch": torch.as_tensor(np.concatenate(echs), dtype=torch.long),
        "v3_batch": torch.as_tensor(np.concatenate(bat), dtype=torch.long),
        "v3_center": torch.as_tensor(cen, dtype=torch.long),
        "has_v3": torch.as_tensor([g["has_v3"] for g in graphs], dtype=torch.bool),
    }


def view3_collate_fn(batch: list[dict]) -> dict:
    out = {"sample_id": [b["sample_id"] for b in batch]}
    out.update(collate_graphs([b["v3"] for b in batch]))
    if "label" in batch[0]:
        out["label"] = torch.as_tensor([b["label"] for b in batch], dtype=torch.long)
    return out
