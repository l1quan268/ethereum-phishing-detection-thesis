"""Workspace gia lap dung chung cho test View 1 giai doan 2 (khong phai test, khong co ham test_*)."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.benchmark.pu_masks import make_pu_masks, summarize_masks  # noqa: E402
from src.view1_account import spec  # noqa: E402


def frame(n, seed=0):
    rng = np.random.default_rng(seed)
    F = pd.DataFrame(rng.gamma(1.0, 5.0, size=(n, 62)), columns=spec.FEATURE_NAMES)
    for c in ["act_share_internal", "act_share_erc20", "cp_top_share", "act_first_event_in", "rec_share_events_24h"]:
        F[c] = rng.random(n)
    F["eth_net_flow"] = rng.normal(0, 10, n)
    F["act_log_out_in_ratio"] = rng.normal(0, 1, n)
    return F


def labels_table(n_groups=45, set_name="A"):
    rows = []
    for g in range(n_groups):
        sp = "train" if g < 25 else ("val" if g < 35 else "test")
        age = ["<1d", "1-7d", "7-30d", ">=30d"][g % 4]
        for sid, y in [("P", 1), ("BE1", 0), ("BE2", 0)]:
            s = f"G{g:05d}_{sid}"
            rows.append({"sample_id": s, "group_id": f"G{g:05d}", "split": sp, "y_true": y, "age_bucket": age,
                         "address": "0x" + hashlib.sha256(s.encode()).hexdigest()[:40], "set": set_name})
    return pd.DataFrame(rows)


def write_set(root: Path, set_name: str, n_groups=45, seed=0, ps_signal=False, base=None):
    """Mot set: features/meta, PU mask (c=1,0.5,0.25; seed 0-2), mask_summary, eval_labels, samples."""
    lab = labels_table(n_groups, set_name)
    F = frame(len(lab), seed) if base is None else base.copy()
    rng = np.random.default_rng(seed + 100)
    P = (lab.y_true == 1).to_numpy()
    if base is None:
        F.loc[P, "act_n_events"] += 8.0
        F.loc[rng.random(len(F)) < 0.1, "eth_out_mean"] = np.nan
    rng2 = np.random.default_rng(seed + 200)                       # dong rieng: A va B giong nhau o BE
    F["act_share_internal"] = rng2.random(len(F))
    if ps_signal:
        F.loc[P, "act_share_internal"] = 0.9 + 0.1 * rng2.random(P.sum())
    d = root / f"data/processed/view1/set_{set_name}"
    d.mkdir(parents=True, exist_ok=True)
    out = F.copy()
    out.insert(0, "sample_id", lab.sample_id.to_numpy())
    out.to_parquet(d / "features.parquet", index=False)
    lab[["sample_id", "group_id", "split", "age_bucket"]].to_csv(d / "meta.csv", index=False)
    m = root / f"data/processed/pu_masks/set_{set_name}"
    m.mkdir(parents=True, exist_ok=True)
    masks = make_pu_masks(lab, rates=(1.0, 0.5, 0.25), seeds=(0, 1, 2))
    masks.to_csv(m / "pu_masks.csv", index=False)
    summarize_masks(masks, lab).assign(set=set_name).to_csv(m / "mask_summary.csv", index=False)
    lab[["sample_id", "group_id", "split", "y_true", "age_bucket"]].to_csv(m / "eval_labels.csv", index=False)
    s = root / "data/interim/benchmark_daas"
    s.mkdir(parents=True, exist_ok=True)
    lab.to_csv(s / f"samples_{set_name}.csv", index=False)
    return lab, F


def workspace(root: Path, sets=("A", "B"), n_groups=45):
    """A co dau vet PS gia (act_share_internal cao o P); B = cung mau, bo dau vet; C doc lap."""
    root = Path(root)
    labs = {}
    labA, FA = write_set(root, "A", n_groups, 0, ps_signal=True)
    labs["A"] = labA
    if "B" in sets:
        labs["B"], _ = write_set(root, "B", n_groups, 0, ps_signal=False, base=FA)
    if "C" in sets:
        labs["C"], _ = write_set(root, "C", n_groups, 7)
    return labs


def snapshot(root: Path):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(root).rglob("*")) if p.is_file()}
