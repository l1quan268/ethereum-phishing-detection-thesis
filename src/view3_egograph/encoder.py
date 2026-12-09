"""
View3GraphEncoder - ego-graph 1-hop, 3 kenh (gui / nhan / tat ca) theo y tuong TGAT-MPGCN, viet bang PyTorch thuan.

Moi kenh: 2 lop attention co dac trung canh (kieu GATv2: diem = a^T LeakyReLU(W_d h_dst + W_s h_src + W_e e)),
thong diep = alpha * (W_m h_src + W_me e), gop MAX (mac dinh, theo TGAT-MPGCN) hoac SUM, ket noi tat + LayerNorm.
Canh duoc dung 2 chieu (them canh nguoc, cot 'rev' = 1) de thong tin tu doi tac di ve nut tam.
Doc ra moi kenh: [vector nut tam || max-pool cac nut tham gia kenh] -> noi 3 kenh -> Linear -> LayerNorm(hidden) = h3.
Giao keo: dau ra [B, hidden] (mac dinh 64), giong View 1 / View 2 trong src/fusion/.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from src.view3_egograph.common import EDGE_DIM, NODE_DIM


def scatter_softmax(score: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    m = torch.full((n,), float("-inf"), device=score.device, dtype=score.dtype)
    m = m.scatter_reduce(0, index, score, reduce="amax", include_self=True)
    ex = torch.exp(score - m[index])
    den = torch.zeros(n, device=score.device, dtype=score.dtype).index_add_(0, index, ex)
    return ex / den[index].clamp_min(1e-12)


def scatter_max(src: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    """Max theo nhom; nhom rong -> 0."""
    out = torch.full((n, src.shape[1]), float("-inf"), device=src.device, dtype=src.dtype)
    out = out.scatter_reduce(0, index.unsqueeze(1).expand_as(src), src, reduce="amax", include_self=True)
    return torch.where(torch.isinf(out), torch.zeros_like(out), out)


class EdgeAttentionLayer(nn.Module):
    def __init__(self, dim: int, edge_dim: int, dropout: float = 0.2, aggr: str = "max"):
        super().__init__()
        if aggr not in ("max", "sum"):
            raise ValueError(aggr)
        self.aggr = aggr
        self.w_dst, self.w_src = nn.Linear(dim, dim, bias=False), nn.Linear(dim, dim, bias=False)
        self.w_e = nn.Linear(edge_dim, dim, bias=False)
        self.att = nn.Linear(dim, 1, bias=False)
        self.w_m, self.w_me = nn.Linear(dim, dim), nn.Linear(edge_dim, dim, bias=False)
        self.out = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, ei: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        n = h.shape[0]
        if ei.shape[1] == 0:
            return h
        src, dst = ei[0], ei[1]
        s = self.att(F.leaky_relu(self.w_dst(h)[dst] + self.w_src(h)[src] + self.w_e(e), 0.2)).squeeze(-1)
        alpha = scatter_softmax(s, dst, n)
        msg = alpha.unsqueeze(-1) * (self.w_m(h)[src] + self.w_me(e))
        if self.aggr == "max":
            agg = scatter_max(msg, dst, n)
        else:
            agg = torch.zeros_like(h).index_add_(0, dst, msg)
        return self.norm(h + self.drop(F.relu(self.out(agg))))


class View3GraphEncoder(nn.Module):
    def __init__(self, node_dim: int = NODE_DIM, edge_dim: int = EDGE_DIM, hidden: int = 64, layers: int = 2,
                 dropout: float = 0.2, aggr: str = "max", n_channels: int = 3):
        super().__init__()
        self.hidden_dim = hidden
        self.n_channels = n_channels
        self.inp = nn.Linear(node_dim, hidden)
        self.layers = nn.ModuleList([nn.ModuleList([EdgeAttentionLayer(hidden, edge_dim + 1, dropout, aggr)
                                                    for _ in range(layers)]) for _ in range(n_channels)])
        self.proj = nn.Linear(2 * hidden * n_channels, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)

    def forward(self, batch: dict) -> torch.Tensor:
        x, ei, ea, ech = batch["v3_x"], batch["v3_edge_index"], batch["v3_edge_attr"], batch["v3_edge_ch"]
        bat, cen = batch["v3_batch"], batch["v3_center"]
        n, B = x.shape[0], cen.shape[0]
        h0 = F.relu(self.inp(x))
        reads = []
        for c in range(self.n_channels):
            m = ech == c
            e_c, ei_c = ea[m], ei[:, m]
            ei2 = torch.cat([ei_c, ei_c.flip(0)], dim=1)                          # dung 2 chieu
            rev = torch.cat([torch.zeros(e_c.shape[0], 1, device=x.device), torch.ones(e_c.shape[0], 1, device=x.device)])
            e2 = torch.cat([torch.cat([e_c, e_c], 0), rev], dim=1)
            h = h0
            for layer in self.layers[c]:
                h = layer(h, ei2, e2)
            part = torch.zeros(n, dtype=torch.bool, device=x.device)
            if ei_c.shape[1]:
                part[ei_c.reshape(-1)] = True
            part[cen] = True                                                      # nut tam luon tham gia
            hp = torch.where(part.unsqueeze(1), h, torch.full_like(h, float("-inf")))
            pooled = scatter_max(hp, bat, B)
            reads.append(torch.cat([h[cen], pooled], dim=1))
        return self.norm(self.proj(self.drop(torch.cat(reads, dim=1))))


class View3Classifier(nn.Module):
    """Encoder + head, dung de chay View 3 rieng (to hop '3')."""

    def __init__(self, hidden: int = 64, dropout: float = 0.2, **kw):
        super().__init__()
        self.encoder = View3GraphEncoder(hidden=hidden, dropout=dropout, **kw)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def encode(self, batch: dict) -> torch.Tensor:
        return self.encoder(batch)

    def forward(self, batch: dict) -> torch.Tensor:
        return self.head(self.encoder(batch)).squeeze(-1)
