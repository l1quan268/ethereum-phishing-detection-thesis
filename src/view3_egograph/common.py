"""
View 3 (ego-graph 1-hop, muc B) - ham dung chung, KHONG phu thuoc API hay file cua repo.

Dinh nghia (docs/VIEW3_BASELINE_VI.md):
  - Doi tac (counterparty) cua vi tam = dia chi o dau ben kia cua giao dich co vi tam tham gia, truoc t*.
  - Chon toi da K doi tac / vi tam: giao dich gan t* nhat truoc, hoa -> nhieu giao dich hon, hoa -> dia chi.
    Ham select_top_k() duoc dung CHUNG cho v00_list_neighbors.py va v01_build_graphs.py.
  - Do thi 1-hop: nut 0 = vi tam, nut 1..n = doi tac.
      kenh 0 (gui) : canh tam -> doi tac
      kenh 1 (nhan): canh doi tac -> tam
      kenh 2 (tat ca): moi canh tam-doi tac + canh giua cac doi tac (muc B)
  - Dac trung doi tac lay tu lich su RIENG cua doi tac, chi phan truoc t* cua vi tam va BO moi giao dich
    co vi tam tham gia (quan he voi vi tam chi di qua canh tam-doi tac, von da tuan theo quy tac cua tung bo).
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd

ZERO_ADDR = "0x0000000000000000000000000000000000000000"
HOUR = 3600.0
DAY = 86_400.0
SRC_CODE = {"normal": 0, "internal": 1, "erc20": 2}

EDGE_FEATS = ["log_eth", "log_tok", "log_cnt", "log_h_last", "log_h_first",
              "dir_out", "dir_in", "src_normal", "src_internal", "src_erc20", "err_rate", "is_nn"]
NODE_FEATS = ["is_center", "has_history", "log_age_days", "log_n_tx", "log_deg_in", "log_deg_out",
              "log_val_in_eth", "log_val_out_eth", "share_erc20", "share_internal", "log_active_days",
              "err_rate", "is_contract", "truncated"]
EDGE_DIM, NODE_DIM = len(EDGE_FEATS), len(NODE_FEATS)
CH_SEND, CH_RECV, CH_ALL = 0, 1, 2


def _int(x, default: int = 0) -> int:
    try:
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return default
        return int(float(x)) if not isinstance(x, (int, np.integer)) else int(x)
    except (TypeError, ValueError):
        try:
            return int(str(x), 0)
        except (TypeError, ValueError):
            return default


def _norm_src(s) -> str | None:
    s = str(s).lower()
    if s in SRC_CODE:
        return s
    if "erc20" in s or s in ("token", "tokentx"):
        return "erc20"
    if "internal" in s:
        return "internal"
    if s in ("tx", "txlist", "external"):
        return "normal"
    return None                                   # loai khac (vd NFT) -> bo


# ------------------------------------------------------------------ su kien cua vi tam
def center_rows(ev: pd.DataFrame, center: str) -> pd.DataFrame:
    """Events (da cat t*, Set B da bo PS boi dataset_loader) -> bang (cp, dir, src, ts, eth, tok, err)."""
    cols = ["cp", "dir", "src", "ts", "eth", "tok", "err"]
    if ev is None or len(ev) == 0:
        return pd.DataFrame(columns=cols)
    a = center.lower()
    fr = ev["from_address"].astype(str).str.lower()
    to = ev["to_address"].astype(str).str.lower()
    src = ev["source"].map(_norm_src)
    out_mask = (fr == a) & (to != a)
    in_mask = (to == a) & (fr != a)
    cp = np.where(out_mask, to, np.where(in_mask, fr, ""))
    d = np.where(out_mask, "out", np.where(in_mask, "in", ""))
    raw = ev["value_raw"].map(_int).astype("float64")
    dec = ev["token_decimal"].map(lambda x: _int(x, 18)) if "token_decimal" in ev else 18
    is_tok = src == "erc20"
    tok = np.where(is_tok, raw / np.power(10.0, np.maximum(np.asarray(dec, dtype=float), 0)), 0.0)
    eth = np.where(is_tok, 0.0, raw / 1e18)
    err = ev["is_error"].map(_int) if "is_error" in ev else 0
    df = pd.DataFrame({"cp": cp, "dir": d, "src": src, "ts": ev["timestamp"].astype("int64").to_numpy(),
                       "eth": eth, "tok": tok, "err": np.asarray(err, dtype=float)})
    bad = {"", "nan", "none", ZERO_ADDR, a}
    df = df[(df["dir"] != "") & df["src"].notna() & ~df["cp"].isin(bad)]
    return df[cols].reset_index(drop=True)


def select_top_k(rows: pd.DataFrame, k: int) -> list[str]:
    """K doi tac: ts lon nhat giam dan, roi so giao dich giam dan, roi dia chi tang dan (on dinh)."""
    if len(rows) == 0:
        return []
    g = rows.groupby("cp")["ts"].agg(["max", "size"]).reset_index()
    g = g.sort_values(["max", "size", "cp"], ascending=[False, False, True], kind="mergesort")
    return g["cp"].head(int(k)).tolist()


def _edge_vec(eth, tok, cnt, ts_last, ts_first, t_star, d: str | None, src: str, err_rate, is_nn: bool):
    v = np.zeros(EDGE_DIM, dtype=np.float32)
    v[0], v[1], v[2] = math.log1p(max(eth, 0.0)), math.log1p(max(tok, 0.0)), math.log1p(cnt)
    v[3] = math.log1p(max(t_star - ts_last, 0) / HOUR)
    v[4] = math.log1p(max(t_star - ts_first, 0) / HOUR)
    if d == "out":
        v[5] = 1.0
    elif d == "in":
        v[6] = 1.0
    v[7 + SRC_CODE[src]] = 1.0
    v[10], v[11] = err_rate, float(is_nn)
    return v


def center_edges(rows: pd.DataFrame, neighbors: list[str], t_star: int):
    """Canh tam-doi tac, gop theo (doi tac, chieu, nguon). Tra ve list (cp, dir, vec)."""
    nb = set(neighbors)
    r = rows[rows["cp"].isin(nb)]
    out = []
    for (cp, d, s), g in r.groupby(["cp", "dir", "src"], sort=True):
        out.append((cp, d, _edge_vec(g["eth"].sum(), g["tok"].sum(), len(g), g["ts"].max(), g["ts"].min(),
                                     t_star, d, s, float(g["err"].mean()), False)))
    return out


# ------------------------------------------------------------------ lich su doi tac
HIST_COLS = ["hash", "ts", "from", "to", "src", "eth", "tok", "err"]


def neighbor_node_features(hist: pd.DataFrame | None, center: str, t_star: int, meta: dict | None) -> np.ndarray:
    """Dac trung nut doi tac tu lich su rieng cua no, chi ts < t* va bo giao dich co vi tam."""
    v = np.zeros(NODE_DIM, dtype=np.float32)
    meta = meta or {}
    created = meta.get("created_ts")
    is_contract = bool(meta.get("is_contract", False)) and (created is None or (not pd.isna(created) and int(created) < t_star))
    v[12] = float(is_contract)
    if hist is None:
        return v                                                     # has_history = 0
    v[1] = 1.0
    v[13] = float(bool(meta.get("truncated", False)))
    a = center.lower()
    h = hist[(hist["ts"] < t_star) & (hist["from"] != a) & (hist["to"] != a)]
    if len(h) == 0:
        return v
    me = str(meta.get("address", "")).lower()
    fr, to = h["from"].to_numpy(), h["to"].to_numpy()
    is_out = fr == me if me else np.zeros(len(h), bool)
    is_in = to == me if me else np.zeros(len(h), bool)
    first = meta.get("first_ts")
    first = int(h["ts"].min()) if first is None or pd.isna(first) else min(int(first), int(h["ts"].min()))
    v[2] = math.log1p(max(t_star - first, 0) / DAY)
    v[3] = math.log1p(len(h))
    v[4] = math.log1p(len(set(fr[is_in])))
    v[5] = math.log1p(len(set(to[is_out])))
    v[6] = math.log1p(float(h["eth"].to_numpy()[is_in].sum()))
    v[7] = math.log1p(float(h["eth"].to_numpy()[is_out].sum()))
    src = h["src"].to_numpy()
    v[8] = float((src == "erc20").mean())
    v[9] = float((src == "internal").mean())
    v[10] = math.log1p(len(np.unique(h["ts"].to_numpy() // int(DAY))))
    v[11] = float(h["err"].mean())
    return v


def neighbor_edges(hists: dict[str, pd.DataFrame], neighbors: list[str], center: str, t_star: int):
    """Canh giua cac doi tac (ca hai dau deu trong tap doi tac), ts < t*, bo giao dich co vi tam.
    Mot giao dich xuat hien trong lich su ca hai dau -> khu trung theo (hash, from, to, src, eth, tok)."""
    nb = set(neighbors)
    a = center.lower()
    parts = []
    for n in neighbors:
        h = hists.get(n)
        if h is None or len(h) == 0:
            continue
        m = (h["ts"] < t_star) & h["from"].isin(nb) & h["to"].isin(nb) & (h["from"] != h["to"]) \
            & (h["from"] != a) & (h["to"] != a)
        if m.any():
            parts.append(h.loc[m, HIST_COLS])
    if not parts:
        return []
    e = pd.concat(parts, ignore_index=True).drop_duplicates(["hash", "from", "to", "src", "eth", "tok"])
    out = []
    for (u, w), g in e.groupby(["from", "to"], sort=True):
        srcs = g["src"].value_counts()
        out.append((u, w, _edge_vec(g["eth"].sum(), g["tok"].sum(), len(g), g["ts"].max(), g["ts"].min(),
                                    t_star, None, srcs.index[0], float(g["err"].mean()), True)))
    return out


# ------------------------------------------------------------------ dung do thi cho 1 vi tam
def build_graph(ev: pd.DataFrame, center: str, t_star: int, k: int,
                get_hist=None, get_meta=None, level: str = "B") -> dict:
    """
    Tra ve dict mang numpy:
      x [n_nodes, NODE_DIM], edge_index [2, E] (chi so cuc bo, huong goc), edge_attr [E, EDGE_DIM], edge_ch [E]
      n_neighbors, n_nn_edges, n_trunc
    get_hist(addr, t_star) -> DataFrame HIST_COLS hoac None; get_meta(addr) -> dict. level "A" bo lich su doi tac.
    """
    rows = center_rows(ev, center)
    nbrs = select_top_k(rows, k)
    pos = {a: i + 1 for i, a in enumerate(nbrs)}
    use_hist = level == "B" and get_hist is not None
    hists, metas = {}, {}
    for a in nbrs:
        metas[a] = (get_meta(a) if get_meta is not None else None) or {}
        metas[a].setdefault("address", a)
        hists[a] = get_hist(a, t_star) if use_hist else None
    x = np.zeros((len(nbrs) + 1, NODE_DIM), dtype=np.float32)
    x[0, 0] = 1.0
    for a in nbrs:
        x[pos[a]] = neighbor_node_features(hists[a], center, t_star, metas[a] if use_hist else {"address": a})
    src_i, dst_i, attr, ch = [], [], [], []
    for cp, d, vec in center_edges(rows, nbrs, t_star):
        u, w = (0, pos[cp]) if d == "out" else (pos[cp], 0)
        for c in ((CH_SEND if d == "out" else CH_RECV), CH_ALL):
            src_i.append(u); dst_i.append(w); attr.append(vec); ch.append(c)
    n_nn = 0
    if use_hist:
        for u, w, vec in neighbor_edges(hists, nbrs, center, t_star):
            src_i.append(pos[u]); dst_i.append(pos[w]); attr.append(vec); ch.append(CH_ALL); n_nn += 1
    E = len(src_i)
    return {
        "x": x,
        "edge_index": np.asarray([src_i, dst_i], dtype=np.int64).reshape(2, E),
        "edge_attr": np.asarray(attr, dtype=np.float32).reshape(E, EDGE_DIM),
        "edge_ch": np.asarray(ch, dtype=np.int64),
        "n_neighbors": len(nbrs),
        "n_nn_edges": n_nn,
        "n_trunc": int(sum(bool(metas[a].get("truncated", False)) for a in nbrs)) if use_hist else 0,
    }


def pack_graphs(graphs: Iterable[dict], sample_ids: list[str]) -> dict:
    """Gop nhieu do thi vao mang phang + con tro (luu .npz, khong can torch)."""
    graphs = list(graphs)
    node_ptr, edge_ptr = [0], [0]
    for g in graphs:
        node_ptr.append(node_ptr[-1] + len(g["x"]))
        edge_ptr.append(edge_ptr[-1] + g["edge_index"].shape[1])
    cat = lambda key, shape: (np.concatenate([g[key] for g in graphs], axis=0) if graphs else np.zeros(shape))
    return {
        "sample_id": np.asarray(sample_ids).astype(str),
        "x": cat("x", (0, NODE_DIM)).astype(np.float32),
        "edge_index": (np.concatenate([g["edge_index"] for g in graphs], axis=1) if graphs else np.zeros((2, 0))).astype(np.int64),
        "edge_attr": cat("edge_attr", (0, EDGE_DIM)).astype(np.float32),
        "edge_ch": cat("edge_ch", (0,)).astype(np.int64),
        "node_ptr": np.asarray(node_ptr, dtype=np.int64),
        "edge_ptr": np.asarray(edge_ptr, dtype=np.int64),
        "n_neighbors": np.asarray([g["n_neighbors"] for g in graphs], dtype=np.int64),
        "n_nn_edges": np.asarray([g["n_nn_edges"] for g in graphs], dtype=np.int64),
        "n_trunc": np.asarray([g["n_trunc"] for g in graphs], dtype=np.int64),
    }
