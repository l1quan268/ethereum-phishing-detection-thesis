#!/usr/bin/env python3
"""
V02 - Huan luyen View 2: GRU + attention pooling tren chuoi V01, loss PN va nnPU theo PU mask chung.

Dau vao : data/processed/view2/<tag>/set_<X>/view2_sequences.npz, view2_index.csv   (V01)
          src.benchmark.pu_masks.load_pu_view(set, label_rate, seed)   -> s_observed (chi train)
          src.benchmark.pu_masks.load_eval_labels(set)                 -> y_true, age_bucket (val/test)
Dau ra  : reports/view2/v02_<tag>_<X>.csv           1 dong / (c, seed, loss): chi so test + val
          reports/view2/v02_<tag>_<X>_summary.csv   trung binh +- do lech chuan qua seed
          reports/view2/v02_<tag>_<X>_groups.csv    ROC-AUC / PR-AUC test theo nhom tuoi va nhom do dai chuoi
          data/processed/view2/<tag>/set_<X>/preds/  diem du doan (+ embedding neu --save-emb), khoa theo sample_id

Giao thuc (dong bo voi src/fusion/trainer.py PUTrainer, View 1 v02_train, View 3 v02_train_gat):
RQ1 (--split random): neu khong truyen --split-file, tu doc file chia chung
          <splits-dir>/set_<X>/random_seed<seed>.csv (+ du lieu V01 cua split do neu co) va tao PU mask bang
          make_pu_masks nhu --split-file. Chi khi khong co file moi lui ve chia noi bo random_group_split (canh bao).
          Dau ra them hau to _random. Che do temporal xuat them _months.csv (chi so test theo tung thang t*).
Luoi chay mac dinh: c in {1, 0.5, 0.25} x seed in {0, 1, 2}; c = 1 chi PN (pi_U = 0 -> nnPU vo nghia),
c < 1 chay PN va nnPU.
Mo hinh : moi token (dir, src, amt, cnt, dt, newcp, err, method) -> embedding rieng, CONG lai (nhu BERT4ETH),
          -> GRU 1 chieu -> attention pooling co mask -> MLP -> 1 logit.
Loss    : l(z, +1) = softplus(-z), l(z, -1) = softplus(z).
          PN   : --pn-weight count (mac dinh, tham chieu) = BCE trung binh moi mau, pos_weight = 1
                 --pn-weight balanced (do nhay)          = BCE voi pos_weight = n(s=0) / n(s=1) cua train (nhu View 1)
          nnPU : pi mean_P l(g,+1) + max(0, mean_U l(g,-1) - pi mean_P l(g,-1))   [Kiryo et al., NeurIPS 2017]
                 phan am < 0 -> buoc theo -grad(phan am) (beta = 0, gamma = 1).
          pi (--prior-mode formula, mac dinh) = (1 - c) pi_full / (1 - c pi_full), pi_full = ty le P cua train;
          --prior-mode true_u = ty le P an thuc trong U (oracle, chi de doi chieu); --prior de ghi de.
Batch   : nnPU dung StratifiedPUBatchSampler (moi batch co ca s=1 va s=0); PN xao tron thuong (nhu PUTrainer).
Chon epoch: theo PR-AUC tren val (nhan tham chieu), bang nhau (+-1e-12) -> giu epoch som hon;
          --fixed-epochs N de bo chon theo val (khuyen nghi cho bo C, vi val cua C bi lech do dai chuoi).
Nguong  : toi da F1 tren val; hieu chinh xac suat: Platt tren val.
Chay    : python -m scripts.run --name view2_gru_A --outputs reports/view2/v02_extended_dup1_A_summary.csv
              -- src.view2_sequence.v02_train_gru --set A
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.view2_sequence.encoder import TOKENS, View2SequenceEncoder

ROOT = Path(__file__).resolve().parents[2]
LEN_BINS = [(-1, 2, "<=2"), (2, 20, "3-20"), (20, 10**9, ">20")]


# ----------------------------------------------------------------- chi so (numpy)
def average_precision(y, p):
    o = np.argsort(-p, kind="mergesort"); y = y[o]
    tp = np.cumsum(y)
    return float(((tp / np.arange(1, len(y) + 1)) * y).sum() / max(y.sum(), 1))


def roc_auc(y, p):
    r = pd.Series(p).rank().to_numpy(); n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def f1_bin(y, yh):
    tp = ((y == 1) & (yh == 1)).sum(); fp = ((y == 0) & (yh == 1)).sum(); fn = ((y == 1) & (yh == 0)).sum()
    return 2 * tp / max(2 * tp + fp + fn, 1)


def best_threshold(y, p, rule: str = "macro_f1"):
    """Nguong toi uu tren val. macro_f1 (mac dinh, thong nhat voi View 1) hoac f1_p (F1 lop P)."""
    cand = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 99)))
    if rule == "f1_p":
        return float(max(cand, key=lambda t: f1_bin(y, (p >= t).astype(int))))
    def mf1(t):
        yh = (p >= t).astype(int)
        return (f1_bin(y, yh) + f1_bin(1 - y, 1 - yh)) / 2
    return float(max(cand, key=mf1))


def ece(y, p, bins=10):
    b = np.clip((p * bins).astype(int), 0, bins - 1)
    return float(sum(abs(p[b == k].mean() - y[b == k].mean()) * (b == k).mean() for k in range(bins) if (b == k).any()))


def platt(z, y, iters=500, lr=0.1):
    a, c = 1.0, 0.0
    for _ in range(iters):
        q = 1 / (1 + np.exp(-(a * z + c)))
        a -= lr * ((q - y) * z).mean(); c -= lr * (q - y).mean()
    return a, c


def metrics(y, z, thr, cal):
    p = 1 / (1 + np.exp(-z)); pc = 1 / (1 + np.exp(-(cal[0] * z + cal[1])))
    yh = (p >= thr).astype(int)
    yh05 = (p >= 0.5).astype(int)
    f1_p_05 = f1_bin(y, yh05)
    return {"pr_auc": average_precision(y, p), "roc_auc": roc_auc(y, p),
            "f1_p": f1_bin(y, yh), "macro_f1": (f1_bin(y, yh) + f1_bin(1 - y, 1 - yh)) / 2,
            "recall_p": float(yh[y == 1].mean()) if (y == 1).any() else np.nan,
            "precision_p": float(y[yh == 1].mean()) if yh.any() else 0.0,
            "macro_f1_05": (f1_p_05 + f1_bin(1 - y, 1 - yh05)) / 2, "f1_p_05": f1_p_05,
            "recall_p_05": float(yh05[y == 1].mean()) if (y == 1).any() else np.nan,
            "precision_p_05": float(y[yh05 == 1].mean()) if yh05.any() else 0.0,
            "ece": ece(y, p), "brier": float(((p - y) ** 2).mean()),
            "ece_platt": ece(y, pc), "brier_platt": float(((pc - y) ** 2).mean()), "base_rate": float(y.mean())}


# ----------------------------------------------------------------- mo hinh
def build_model(vocab_sizes: dict, emb: int, hidden: int, dropout: float):
    from torch import nn

    class SeqModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = View2SequenceEncoder(vocab_sizes, emb=emb, hidden=hidden, dropout=dropout)
            self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

        def encode(self, x: dict, mask):
            return self.encoder(x, mask)                                         # [B, hidden]

        def forward(self, x, mask):
            return self.head(self.encode(x, mask)).squeeze(-1)

    return SeqModel()


def pu_loss(z, s, loss: str, prior: float, pn_weight: str = "count", pos_weight: float = 1.0):
    """
    PN-count (tham chieu)  : BCE trung binh moi mau (giong PUTrainer / View 1 --pn-weight count).
    PN-balanced (do nhay)  : BCE voi pos_weight = n(s=0)/n(s=1) cua train (giong View 1 --pn-weight balanced).
    nnPU                   : giong het src.fusion.trainer.pu_loss (beta = 0, gamma = 1).
    """
    import torch.nn.functional as F
    zp, zu = z[s == 1], z[s == 0]
    if loss == "pn" or prior <= 0:
        if pn_weight == "count":
            return F.binary_cross_entropy_with_logits(z, s.float()), False
        if pn_weight != "balanced":
            raise ValueError(f"pn_weight khong hop le: {pn_weight}")
        return F.binary_cross_entropy_with_logits(z, s.float(), pos_weight=z.new_tensor([pos_weight])), False
    if len(zp) == 0 or len(zu) == 0:
        return z.sum() * 0, False
    r_pos = prior * F.softplus(-zp).mean()
    r_neg = F.softplus(zu).mean() - prior * F.softplus(zp).mean()
    if r_neg.item() < 0:
        return -r_neg, True                       # buoc nguoc (gamma = 1, beta = 0)
    return r_pos + r_neg, False


def _resolve_device(device: str):
    import torch
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


# ----------------------------------------------------------------- 1 lan chay
def run_one(data: dict, idx: pd.DataFrame, s_train: np.ndarray, loss: str, prior: float, seed: int,
            vocab_sizes: dict, a, split: np.ndarray | None = None) -> tuple[dict, np.ndarray, np.ndarray]:
    import torch
    torch.manual_seed(seed); np.random.seed(seed)
    dev = _resolve_device(getattr(a, "device", "auto"))
    model = build_model(vocab_sizes, a.emb, a.hidden, a.dropout).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    X = {k: torch.as_tensor(data[k], dtype=torch.long) for k in TOKENS}
    M = torch.as_tensor(data["mask"], dtype=torch.long)
    sp = idx.split.values if split is None else split
    tr = np.where(sp == "train")[0]; va = np.where(sp == "val")[0]
    s_t = torch.as_tensor(s_train, dtype=torch.long)
    y = idx.y_true.values.astype(int)

    def batch(b):
        """cat cot theo do dai lon nhat trong batch (chuoi can trai) -> nhanh hon nhieu"""
        Lb = max(int(M[b].sum(1).max()), 1)
        return {k: X[k][b, :Lb].to(dev) for k in TOKENS}, M[b, :Lb].to(dev)

    def predict(rows, emb=False):
        model.eval(); out, embs = [], []
        with torch.no_grad():
            for i in range(0, len(rows), 512):
                xb, mb = batch(torch.as_tensor(rows[i:i + 512]))
                e = model.encode(xb, mb)
                out.append(model.head(e).squeeze(-1).detach().cpu().numpy())
                if emb:
                    embs.append(e.detach().cpu().numpy())
        return (np.concatenate(out), np.concatenate(embs) if emb else None)

    pn_weight = getattr(a, "pn_weight", "count")
    s_tr = np.asarray(s_train)[tr]
    pos_weight = max(int((s_tr == 0).sum()), 1) / max(int((s_tr == 1).sum()), 1) if pn_weight == "balanced" else 1.0
    sampler = None
    if loss == "nnpu" and getattr(a, "nnpu_batching", "stratified") == "stratified":
        from src.fusion.dataset import StratifiedPUBatchSampler
        sampler = StratifiedPUBatchSampler(s_tr, a.batch_size, seed)   # chi so vi tri trong tr

    best, best_state, best_ep, bad, n_back = -1.0, None, 0, 0, 0
    rng = np.random.default_rng(seed)
    epochs = a.fixed_epochs or a.max_epochs
    for ep in range(1, epochs + 1):
        model.train()
        if sampler is not None:
            batches = [tr[np.asarray(bi, dtype=int)] for bi in sampler]
        else:
            perm = tr[rng.permutation(len(tr))]
            batches = [perm[i:i + a.batch_size] for i in range(0, len(tr), a.batch_size)]
        for bi in batches:
            b = torch.as_tensor(bi)
            xb, mb = batch(b)
            z = model(xb, mb)
            l, back = pu_loss(z, s_t[b].to(dev), loss, prior, pn_weight, pos_weight)
            n_back += int(back)
            opt.zero_grad(); l.backward(); opt.step()
        if a.fixed_epochs:
            continue
        zv, _ = predict(va)
        ap = average_precision(y[va], 1 / (1 + np.exp(-zv)))
        if ap > best + 1e-12:                         # bang nhau -> giu epoch som hon (nhu PUTrainer)
            best, best_ep, bad = ap, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_ep = epochs
    z_all, e_all = predict(np.arange(len(idx)), emb=True)
    return {"best_epoch": best_ep, "nnpu_back_steps": n_back}, z_all, e_all


# ----------------------------------------------------------------- RQ1
def random_group_split(idx: pd.DataFrame, seed: int) -> np.ndarray:
    """Chia ngau nhien theo group_id, giu kich thuoc train/val/test nhu chia theo thoi gian."""
    rng = np.random.default_rng(1000 + seed)
    sizes = idx.split.value_counts()
    g = idx.groupby("group_id").size()
    order = rng.permutation(g.index.values)
    cum = g.loc[order].cumsum().values
    n_tr, n_va = sizes.get("train", 0), sizes.get("val", 0)
    lab = np.where(cum <= n_tr, "train", np.where(cum <= n_tr + n_va, "val", "test"))
    return idx.group_id.map(dict(zip(order, lab))).values


def resample_labels(y: np.ndarray, split: np.ndarray, c: float, seed: int) -> np.ndarray:
    """SCAR: giu nhan cho round(c * so P train), con lai vao U (cung quy tac voi PU mask chung)."""
    s = np.zeros(len(y), dtype=int)
    p = np.where((split == "train") & (y == 1))[0]
    k = int(round(c * len(p)))
    if k:
        s[np.random.default_rng(2000 + seed * 100 + int(round(c * 100))).choice(p, k, replace=False)] = 1
    return s


def month_metrics(P: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (c, l, sd, m), x in P[P.split == "test"].groupby(["c", "loss", "seed", "month"]):
        y = x.y_true.values.astype(int); p = 1 / (1 + np.exp(-x.score.values))
        out.append({"c": c, "loss": l, "seed": sd, "month": m, "n": len(x), "n_p": int(y.sum()),
                    "roc_auc": roc_auc(y, p), "pr_auc": average_precision(y, p) if y.sum() else np.nan,
                    "base_rate": float(y.mean())})
    M = pd.DataFrame(out).groupby(["c", "loss", "month"])[["n", "n_p", "roc_auc", "pr_auc", "base_rate"]].agg(["mean", "std"])
    M.columns = [f"{x}_{y}" for x, y in M.columns]
    return M.round(4).reset_index()


def load_months(set_name: str, samples_dir: Path):
    f = samples_dir / f"samples_{set_name}.csv"
    if not f.exists():
        return None
    S = pd.read_csv(f)
    if not {"sample_id", "t_star_ts"} <= set(S.columns):
        return None
    t = pd.to_datetime(S.t_star_ts.astype("int64"), unit="s", utc=True).dt.strftime("%Y-%m")
    return dict(zip(S.sample_id, t))


# ----------------------------------------------------------------- nhom
def group_metrics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    df = df.assign(len_bin=pd.cut(df.seq_len, [b[0] for b in LEN_BINS] + [LEN_BINS[-1][1]],
                                  labels=[b[2] for b in LEN_BINS]).astype(str))
    for col in ("age_bucket", "len_bin"):
        for g, x in df.groupby(col):
            y = x.y_true.values.astype(int); p = 1 / (1 + np.exp(-x.score.values))
            rows.append({"group_type": col, "group": g, "n": len(x), "n_p": int(y.sum()),
                         "roc_auc": roc_auc(y, p), "pr_auc": average_precision(y, p) if y.sum() else np.nan,
                         "base_rate": float(y.mean())})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="A", choices=["A", "B", "C"])
    ap.add_argument("--tag", default="extended_dup1", help="thu muc V01, vd extended_dup1 / strict_dup1")
    ap.add_argument("--label-rates", default="1.0,0.5,0.25")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--losses", default="pn,nnpu")
    ap.add_argument("--prior", type=float, default=None, help="ghi de pi cho nnPU (bo qua --prior-mode)")
    ap.add_argument("--prior-mode", default="formula", choices=["formula", "true_u"],
                    help="formula (mac dinh, nhu PUTrainer) | true_u (oracle, chi de doi chieu)")
    ap.add_argument("--pn-weight", default="count", choices=["count", "balanced"],
                    help="count (mac dinh, tham chieu) | balanced (do nhay, pos_weight = n_u / n_p)")
    ap.add_argument("--nnpu-batching", default="stratified", choices=["stratified", "shuffle"])
    ap.add_argument("--splits-dir", default=str(ROOT / "data/processed/splits"),
                    help="thu muc split chung; --split random tu doc set_<X>/random_seed<seed>.csv")
    ap.add_argument("--emb", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--fixed-epochs", type=int, default=0, help=">0: train dung N epoch, khong chon theo val")
    ap.add_argument("--save-emb", action="store_true")
    ap.add_argument("--thr-rule", default="macro_f1", choices=["macro_f1", "f1_p"],
                    help="quy tac chon nguong tren val (macro_f1 = thong nhat voi View 1)")
    ap.add_argument("--split", default="temporal", choices=["temporal", "random"], help="RQ1: cach chia tap")
    ap.add_argument("--split-file", default=None, help="file split ngoai (ho tro nhan drop)")
    ap.add_argument("--split-col", default="split", help="ten cot split trong --split-file")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--samples-dir", default=str(ROOT / "data/interim/benchmark_daas"))
    ap.add_argument("--data-dir", default=None, help="mac dinh data/processed/view2")
    ap.add_argument("--out-dir", default=None, help="thu muc ghi predictions/emb/run_config (mac dinh trong --data-dir)")
    ap.add_argument("--report-dir", default=str(ROOT / "reports/view2"))
    a = ap.parse_args(argv)

    import torch
    from src.benchmark.pu_masks import load_eval_labels, load_pu_view
    from src.fusion.trainer import resolve_prior
    from src.view2_sequence.v01_build_sequences import load_split_override

    base_data_dir = Path(a.data_dir) if a.data_dir else (ROOT / "data/processed/view2")
    split_stem = Path(a.split_file).stem if a.split_file else None
    lab = load_eval_labels(a.set)[["sample_id", "group_id", "y_true", "age_bucket"]].drop_duplicates("sample_id")
    months = load_months(a.set, Path(a.samples_dir))

    def split_file_for(seed: int) -> str | None:
        """--split-file uu tien; --split random -> file chia chung random_seed<seed>.csv neu co."""
        if a.split_file:
            return a.split_file
        if a.split == "random":
            f = Path(a.splits_dir) / f"set_{a.set}" / f"random_seed{seed}.csv"
            if f.exists():
                return str(f)
            print(f"  [canh bao] khong thay {f} -> lui ve chia noi bo random_group_split (khong khop View 1/3/Fusion)")
        return None

    cache: dict = {}

    def load_inputs(sf: str | None):
        """-> (data, idx, vocab, d) cho 1 file chia (du lieu V01 cua split do neu co)."""
        if sf in cache:
            return cache[sf]
        stem = Path(sf).stem if sf else None
        if stem and (a.data_dir is None or (base_data_dir / a.tag / stem / f"set_{a.set}").exists()):
            d = base_data_dir / a.tag / stem / f"set_{a.set}"
        else:
            d = base_data_dir / a.tag / f"set_{a.set}"
        data = dict(np.load(d / "view2_sequences.npz"))
        idx = pd.read_csv(d / "view2_index.csv")
        idx = idx.merge(lab, on="sample_id", how="left", validate="one_to_one")
        assert idx.y_true.notna().all(), "thieu nhan tham chieu cho mot so sample_id"
        if sf:
            ov = load_split_override(sf, a.split_col)
            idx["split"] = idx["sample_id"].astype(str).map(ov)
            assert idx["split"].notna().all(), f"{sf} thieu mot so sample_id"
        idx["month"] = idx.sample_id.map(months).fillna("na") if months else "na"
        vocab = {k: int(max(data[k].max() + 1, 2)) for k in TOKENS}
        cache[sf] = (data, idx, vocab, d)
        return cache[sf]

    split_desc = split_stem if split_stem else a.split
    dev = _resolve_device(a.device)
    print(f"bo {a.set} | {a.tag} | split={split_desc} | PN {a.pn_weight} | prior {a.prior_mode} | nnPU batch {a.nnpu_batching} "
          f"| device={dev} | torch {torch.__version__} | threads {torch.get_num_threads()}")

    suffix = f"_{split_stem}" if split_stem else ("" if a.split == "temporal" else "_random")
    pdir = f"preds_{split_stem}" if split_stem else ("preds" + suffix)
    if a.out_dir:
        out = Path(a.out_dir) / a.tag / f"set_{a.set}" / pdir
    elif split_stem:
        out = load_inputs(a.split_file)[3] / pdir
    else:
        out = base_data_dir / a.tag / f"set_{a.set}" / pdir
    rows, preds = [], []
    for c in [float(x) for x in a.label_rates.split(",")]:
        for seed in [int(x) for x in a.seeds.split(",")]:
            sf = split_file_for(seed)
            data, idx, vocab, _ = load_inputs(sf)
            if sf:
                from src.benchmark.pu_masks import make_pu_masks
                split = idx.split.values
                tr = split == "train"
                pm = make_pu_masks(idx[["sample_id", "group_id", "split", "y_true"]], rates=[c], seeds=[seed])
                m = pm[pm["split"] == "train"][["sample_id", "s_observed"]].drop_duplicates("sample_id")
                s = idx[["sample_id"]].astype(str).merge(m, on="sample_id", how="left").s_observed.fillna(0).astype(int).values
                s = np.where(tr, s, 0)
                split_source = Path(sf).name
            elif a.split == "random":
                split = random_group_split(idx, seed)
                tr = split == "train"
                s = resample_labels(idx.y_true.values.astype(int), split, c, seed)
                split_source = "internal_random_group_split"
            else:
                split = idx.split.values
                tr = split == "train"
                m = load_pu_view(a.set, label_rate=c, seed=seed)[["sample_id", "s_observed"]].drop_duplicates("sample_id")
                s = idx[["sample_id"]].merge(m, on="sample_id", how="left").s_observed.fillna(0).astype(int).values
                s = np.where(tr, s, 0)
                split_source = "pu_masks"
            va, te = split == "val", split == "test"
            y = idx.y_true.values.astype(int)
            for loss in a.losses.split(","):
                if loss == "nnpu" and c >= 1.0:
                    continue                                    # pi_U = 0 -> nnPU vo nghia
                prior, prior_src = resolve_prior(c, loss, y[tr], s[tr], a.prior_mode, a.prior)
                t0 = time.time()
                info, z, emb = run_one(data, idx, s, loss, prior, seed, vocab, a, split=split)
                thr = best_threshold(y[va], 1 / (1 + np.exp(-z[va])), a.thr_rule)
                cal = platt(z[va], y[va])
                mt = metrics(y[te], z[te], thr, cal)
                cutoff_val = split_stem if split_stem else (f"random_seed{seed}" if a.split == "random" else "temporal_default")
                pn_w = a.pn_weight if loss == "pn" else "-"
                if loss == "pn":
                    p_mode = "none_pn"
                elif a.prior is not None:
                    p_mode = "override"
                else:
                    p_mode = a.prior_mode
                rows.append({"set": a.set, "tag": a.tag, "split_mode": a.split, "cutoff": cutoff_val,
                             "split_source": split_source,
                             "c": c, "seed": seed, "loss": loss, "pn_weight": pn_w,
                             "prior_mode": p_mode, "prior_value": round(prior, 6), "prior_source": prior_src,
                             "prior": round(prior, 4),
                             "nnpu_batching": a.nnpu_batching if loss == "nnpu" else "-",
                             "thr_rule": a.thr_rule, "threshold": round(thr, 6),
                             **info, "val_pr_auc": average_precision(y[va], 1 / (1 + np.exp(-z[va]))),
                             **mt, "secs": round(time.time() - t0, 1)})
                print(f"  c={c} seed={seed} {loss:4s} {pn_w:8s} pi={prior:.3f} ep={info['best_epoch']:2d} "
                      f"test PR-AUC={mt['pr_auc']:.3f} ROC-AUC={mt['roc_auc']:.3f} MacroF1={mt['macro_f1']:.3f} F1_P={mt['f1_p']:.3f} "
                      f"({rows[-1]['secs']}s)")
                pr = idx[["sample_id", "seq_len", "y_true", "age_bucket", "month"]].assign(
                    split=split, score=z, c=c, seed=seed, loss=loss)
                preds.append(pr)
                if a.save_emb:
                    out.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(out / f"emb_c{c}_s{seed}_{loss}.npz", emb=emb.astype(np.float32),
                                        sample_id=idx.sample_id.values.astype(str))

    R = pd.DataFrame(rows)
    rep = Path(a.report_dir); rep.mkdir(parents=True, exist_ok=True)
    base = f"v02_{a.tag}_{a.set}{suffix}"
    R.to_csv(rep / f"{base}.csv", index=False)
    cols = ["pr_auc", "roc_auc", "f1_p", "macro_f1", "recall_p", "precision_p", "ece", "brier", "ece_platt", "base_rate"]
    S = R.groupby(["c", "loss"])[cols].agg(["mean", "std"]).round(4)
    S.columns = [f"{x}_{y}" for x, y in S.columns]
    S = S.reset_index(); S.insert(0, "set", a.set); S.insert(1, "tag", a.tag); S.insert(2, "split_mode", a.split)
    S.to_csv(rep / f"{base}_summary.csv", index=False)
    P = pd.concat(preds, ignore_index=True)
    out.mkdir(parents=True, exist_ok=True)
    P.to_csv(out / "predictions.csv", index=False)
    G = pd.concat([group_metrics(x[x.split == "test"]).assign(c=c, loss=l, seed=sd)
                   for (c, l, sd), x in P.groupby(["c", "loss", "seed"])], ignore_index=True)
    G = G.groupby(["c", "loss", "group_type", "group"])[["n", "n_p", "roc_auc", "pr_auc", "base_rate"]].mean().round(4)
    G.reset_index().to_csv(rep / f"{base}_groups.csv", index=False)
    if a.split == "temporal" and (P.month != "na").any():
        month_metrics(P).to_csv(rep / f"{base}_months.csv", index=False)
    (out / "run_config.json").write_text(json.dumps(vars(a), indent=1), encoding="utf-8")
    print("\n" + S[["c", "loss", "pr_auc_mean", "pr_auc_std", "roc_auc_mean", "f1_p_mean", "recall_p_mean",
                    "ece_mean", "base_rate_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
