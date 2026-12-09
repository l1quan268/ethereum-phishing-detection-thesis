#!/usr/bin/env python3
"""
V01 - Dung chuoi giao dich View 2 cap tai khoan tu benchmark chung (theo BERT4ETH, co dieu chinh).

Dau vao : src.benchmark.dataset_loader.load_benchmark(set)  (da cat timestamp < t*, bo PS o bo B, bo dong trung)
Dau ra  : data/processed/view2/<mode>_dup<0|1>/set_<X>/
            view2_sequences.npz  cac mang token [N, L] (0 = pad) + mask [N, L]   (KHONG chua nhan, dia chi, hash)
            view2_index.csv      sample_id, split, seq_len, n_elem_raw, n_elem_after_dup, truncated
            view2_spec.json      tu vung, nguong chia khoang, tham so (fit tren train)
          reports/view2/v01_<mode>_dup<0|1>_<X>.csv   thong ke do dai chuoi theo split (commit)

Quy tac (doi chieu BERT4ETH gen_seq.py, git-disl/BERT4ETH):
  1. Phan tu = 1 lan chuyen co doi tac: [doi tac, block, ts, gia tri, IN/OUT, cnt=1] nhu BERT4ETH,
     them loai nguon (normal / internal / erc20).  --mode strict: chi normal (dung BERT4ETH);
     --mode extended: normal + internal + erc20 (che do chinh, vi tien lua cua P chu yeu qua internal/ERC-20).
  2. Gop lap (--dup, mac dinh bat) GIONG BERT4ETH: tach theo (chieu, nguon, token), sap tang dan, 2 phan tu
     LIEN KE cung doi tac va cach nhau <= 3 ngay -> gop vao phan tu truoc (cong gia tri, cong cnt, giu ts som).
  3. KHONG loc vi (BERT4ETH bo vi < 3 giao dich / khong co OUT; benchmark cam tu bo mau).
  4. Thu tu TANG DAN theo thoi gian; giu L phan tu gan t* nhat (mac dinh 256).
  5. Gia tri ETH: 12 khoang dung nguong BERT4ETH (don vi micro-ETH). Token ERC-20: 12 khoang theo phan vi
     log10(value / 10^decimals) fit tren train, ma 13..24 de khong trung nghia voi ETH.
  6. cnt: 11 khoang nhu BERT4ETH, SUA loi goc (cnt == 8 roi vao khoang 10).
  7. Thoi gian: khoang cach toi phan tu truoc (giay), chia khoang log co dinh (BERT4ETH luu timestamp goc).
  8. Doi tac KHONG dua vao tensor; chi dung de gop lap va tinh co "doi tac moi" trong chuoi.
  9. method_id: chi normal OUT, tu vung fit tren train (min-count), con lai <unk>.
Chay    : python -m scripts.run --name view2_seq_A --outputs reports/view2/v01_extended_dup1_A.csv
              -- src.view2_sequence.v01_build_sequences --set A
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DAY = 86400

# BERT4ETH gen_seq.py: nguong gia tri (micro-ETH), khoang 1 = 0, 2..12
ETH_EDGES_MICRO = [591, 6195, 21255, 50161, 100120, 208727, 508961, 1360574, 6500000, 143791433950]
DT_EDGES = [0, 60, 600, 3600, 6 * 3600, DAY, 3 * DAY, 7 * DAY, 30 * DAY, 90 * DAY]   # giay
DIR = {"in": 1, "out": 2, "self": 3}
SRC = {"normal": 1, "internal": 2, "erc20": 3}
TOKENS = ["dir", "src", "amt", "cnt", "dt", "newcp", "err", "method"]


def eth_bucket(micro: float) -> int:
    if micro == 0:
        return 1
    for i, e in enumerate(ETH_EDGES_MICRO):
        if micro <= e:
            return i + 2
    return 12


def cnt_bucket(c: int) -> int:
    """BERT4ETH: 0..7 giu nguyen, 8-10 -> 8, 11-20 -> 9, >20 -> 10. Ban goc dung '8 < cnt' (loi voi cnt=8)."""
    if c <= 7:
        return int(c)
    if c <= 10:
        return 8
    if c <= 20:
        return 9
    return 10


def dt_bucket(dt) -> int:
    if dt is None:
        return 1                      # phan tu dau chuoi: khong co khoang cach
    for i, e in enumerate(DT_EDGES[1:]):
        if dt <= e:
            return i + 2
    return len(DT_EDGES) + 1


def _int(v, default=0) -> int:
    try:
        return int(str(v))
    except (TypeError, ValueError):
        return default


# ----------------------------------------------------------------- phan tu
def account_elements(ev: pd.DataFrame, address: str, mode: str) -> list[dict]:
    """Su kien cua 1 vi -> danh sach phan tu (chua gop)."""
    a = address.lower()
    out = []
    for r in ev.itertuples(index=False):
        src = str(r.source).lower()
        if src not in SRC or (mode == "strict" and src != "normal"):
            continue
        fr, to = str(r.from_address or "").lower(), str(r.to_address or "").lower()
        if fr == a and to == a:
            d, cp = "self", a
        elif to == a:
            d, cp = "in", fr
        elif fr == a:
            d, cp = "out", to
        else:
            continue                  # vi chi la trung gian trong trace -> bo
        if src == "erc20":
            dec = _int(getattr(r, "token_decimal", None), 18)
            val = _int(r.value_raw) / (10 ** max(dec, 0))
            tok = str(getattr(r, "token_address", "") or "").lower()
        else:
            val = _int(r.value_raw) / 1e12          # micro-ETH nhu BERT4ETH
            tok = ""
        mid = str(getattr(r, "method_id", "") or "") if (src == "normal" and d == "out") else ""
        out.append({"cp": cp, "ts": int(r.timestamp), "block": _int(r.block_number),
                    "txi": _int(getattr(r, "tx_index", 0)), "val": val, "dir": d, "src": src, "tok": tok,
                    "cnt": 1, "err": _int(getattr(r, "is_error", 0)), "mid": mid})
    return out


def dedup(elems: list[dict]) -> list[dict]:
    """Gop lap kieu BERT4ETH, tach theo (chieu, nguon, token)."""
    groups: dict[tuple, list[dict]] = {}
    for e in elems:
        groups.setdefault((e["dir"], e["src"], e["tok"]), []).append(e)
    merged = []
    for g in groups.values():
        s = [dict(e) for e in sorted(g, key=lambda x: (x["ts"], x["block"], x["txi"]))]
        for i in range(len(s) - 1, 0, -1):
            if s[i]["cp"] == s[i - 1]["cp"] and s[i]["ts"] - s[i - 1]["ts"] <= 3 * DAY:
                s[i - 1]["val"] += s[i]["val"]
                s[i - 1]["cnt"] += s[i]["cnt"]
                s[i - 1]["err"] = max(s[i - 1]["err"], s[i]["err"])
                del s[i]
        merged += s
    return merged


def order_truncate(elems: list[dict], max_len: int) -> list[dict]:
    s = sorted(elems, key=lambda x: (x["ts"], x["block"], x["txi"], SRC[x["src"]]))
    return s[-max_len:]


# ----------------------------------------------------------------- fit tren train
def fit_spec(train_seqs: list[list[dict]], min_method_count: int) -> dict:
    tok_vals = [np.log10(e["val"]) for s in train_seqs for e in s if e["src"] == "erc20" and e["val"] > 0]
    tok_edges = np.unique(np.quantile(tok_vals, np.linspace(0, 1, 12)[1:-1])).tolist() if tok_vals else []
    mc = Counter(e["mid"] for s in train_seqs for e in s if e["mid"])
    vocab = {"<pad>": 0, "<none>": 1, "<unk>": 2}
    for m, c in sorted(mc.items(), key=lambda kv: (-kv[1], kv[0])):
        if c >= min_method_count:
            vocab[m] = len(vocab)
    return {"token_edges_log10": tok_edges, "method_vocab": vocab}


def encode(seq: list[dict], spec: dict, max_len: int) -> dict[str, np.ndarray]:
    arr = {k: np.zeros(max_len, dtype=np.int32) for k in TOKENS}
    seen, prev = set(), None
    edges, vocab = spec["token_edges_log10"], spec["method_vocab"]
    for i, e in enumerate(seq):
        arr["dir"][i] = DIR[e["dir"]]
        arr["src"][i] = SRC[e["src"]]
        if e["src"] == "erc20":
            arr["amt"][i] = 13 if e["val"] <= 0 else 14 + int(np.searchsorted(edges, np.log10(e["val"]), side="left"))
        else:
            arr["amt"][i] = eth_bucket(e["val"])
        arr["cnt"][i] = cnt_bucket(e["cnt"]) + 1          # +1 de 0 danh cho pad
        arr["dt"][i] = dt_bucket(None if prev is None else e["ts"] - prev)
        arr["newcp"][i] = 1 if e["cp"] in seen else 2
        arr["err"][i] = 2 if e["err"] else 1
        arr["method"][i] = vocab.get(e["mid"], 2) if e["mid"] else 1
        seen.add(e["cp"])
        prev = e["ts"]
    arr["mask"] = np.zeros(max_len, dtype=np.uint8)
    arr["mask"][:len(seq)] = 1
    return arr


# ----------------------------------------------------------------- chay 1 bo
def load_split_override(split_file: str | Path, split_col: str = "split") -> dict[str, str]:
    """Doc file split ngoai (sample_id -> split) de dung chung giua cac View."""
    df = pd.read_csv(split_file, dtype={"sample_id": str})
    if "sample_id" not in df.columns or split_col not in df.columns:
        raise ValueError(f"split_file thieu cot sample_id hoac {split_col}")
    if df["sample_id"].duplicated().any():
        raise ValueError("split_file co sample_id bi trung")
    splits = df[split_col].astype(str)
    if not set(splits).issubset({"train", "val", "test", "drop"}):
        raise ValueError(f"gia tri split khong hop le trong {split_col}: {set(splits) - {'train', 'val', 'test', 'drop'}}")
    return dict(zip(df["sample_id"].astype(str), splits))


def build_set(bd, mode: str = "extended", use_dup: bool = True, max_len: int = 256,
              min_method_count: int = 5, split_override: dict[str, str] | None = None) -> tuple[dict, pd.DataFrame, dict]:
    seqs, idx = [], []
    for orig_split in ("train", "val", "test"):
        for row, ev in bd.iter_accounts(orig_split):
            sid = str(row["sample_id"])
            if split_override is not None:
                if sid not in split_override:
                    raise ValueError(f"sample_id {sid} khong co trong split_override")
                split = split_override[sid]
            else:
                split = orig_split
            raw = account_elements(ev, str(row["address"]), mode)
            el = dedup(raw) if use_dup else raw
            s = order_truncate(el, max_len)
            seqs.append(s)
            idx.append({"sample_id": row["sample_id"], "split": split, "seq_len": len(s),
                        "n_elem_raw": len(raw), "n_elem_after_dup": len(el), "truncated": int(len(el) > max_len)})
    index = pd.DataFrame(idx)
    spec = fit_spec([s for s, r in zip(seqs, idx) if r["split"] == "train"], min_method_count)
    enc = [encode(s, spec, max_len) for s in seqs]
    arrays = {k: np.stack([e[k] for e in enc]) if enc else np.zeros((0, max_len)) for k in TOKENS + ["mask"]}
    spec.update(mode=mode, dup=use_dup, max_len=max_len, tokens=TOKENS,
                eth_edges_micro=ETH_EDGES_MICRO, dt_edges_s=DT_EDGES,
                vocab_sizes={"dir": 4, "src": 4, "amt": 14 + len(spec["token_edges_log10"]) + 1,
                             "cnt": 12, "dt": len(DT_EDGES) + 2, "newcp": 3, "err": 3,
                             "method": len(spec["method_vocab"])})
    return arrays, index, spec


def length_report(index: pd.DataFrame, set_name: str, mode: str, dup: bool) -> pd.DataFrame:
    g = index.groupby("split")
    rep = pd.DataFrame({"n": g.size(), "len_median": g.seq_len.median(), "len_p90": g.seq_len.quantile(0.9),
                        "pct_len_le_2": g.seq_len.apply(lambda s: round((s <= 2).mean() * 100, 1)),
                        "pct_empty": g.seq_len.apply(lambda s: round((s == 0).mean() * 100, 1)),
                        "pct_truncated": g.truncated.mean().mul(100).round(1),
                        "dup_ratio": (g.n_elem_after_dup.sum() / g.n_elem_raw.sum().clip(lower=1)).round(3)})
    rep = rep.reindex(["train", "val", "test"]).reset_index()
    rep.insert(0, "set", set_name); rep.insert(1, "mode", mode); rep.insert(2, "dup", int(dup))
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="A", choices=["A", "B", "C"])
    ap.add_argument("--mode", default="extended", choices=["extended", "strict"])
    ap.add_argument("--no-dup", action="store_true", help="tat gop lap 3 ngay")
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--min-method-count", type=int, default=5)
    ap.add_argument("--split-file", default=None, help="file CSV anh xa sample_id -> split (khong sua samples_*.csv)")
    ap.add_argument("--split-col", default="split", help="ten cot split trong --split-file")
    ap.add_argument("--split-tag", default=None, help="nhan thu muc con cho kich ban split (mac dinh = ten file)")
    ap.add_argument("--out-dir", default=str(ROOT / "data/processed/view2"))
    ap.add_argument("--report-dir", default=str(ROOT / "reports/view2"))
    a = ap.parse_args(argv)

    from src.benchmark.dataset_loader import load_benchmark
    use_dup = not a.no_dup
    split_override = load_split_override(a.split_file, a.split_col) if a.split_file else None
    arrays, index, spec = build_set(load_benchmark(a.set), a.mode, use_dup, a.max_len, a.min_method_count,
                                    split_override=split_override)
    tag = f"{a.mode}_dup{int(use_dup)}"
    split_tag = a.split_tag or (Path(a.split_file).stem if a.split_file else None)
    out = (Path(a.out_dir) / tag / split_tag / f"set_{a.set}") if split_tag else (Path(a.out_dir) / tag / f"set_{a.set}")
    out.mkdir(parents=True, exist_ok=True)
    if a.split_file:
        spec["split_file"] = str(a.split_file)
        spec["split_col"] = str(a.split_col)
    np.savez_compressed(out / "view2_sequences.npz", **arrays)
    index.to_csv(out / "view2_index.csv", index=False)
    (out / "view2_spec.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
    rep = length_report(index, a.set, a.mode, use_dup)
    Path(a.report_dir).mkdir(parents=True, exist_ok=True)
    rep_name = f"v01_{tag}_{split_tag}_{a.set}.csv" if split_tag else f"v01_{tag}_{a.set}.csv"
    rep.to_csv(Path(a.report_dir) / rep_name, index=False)
    print(f"bo {a.set} | {tag}" + (f" | {split_tag}" if split_tag else "") + f" | {len(index)} chuoi | L = {a.max_len} -> {out}")
    print(rep.to_string(index=False))


if __name__ == "__main__":
    main()
