"""
Xay dung dac trung View 1 cho set A/B/C (offline, khong goi API, khong sua benchmark).

Dau vao : src.benchmark.dataset_loader.load_benchmark(set)  (da cat t*, set B da bo PS, khong nhan)
Dau ra  : data/processed/view1/set_X/features.parquet   sample_id + 62 dac trung (float64), KHONG nhan
          data/processed/view1/set_X/meta.csv            sample_id, group_id, split, age_bucket (phan tang/bao cao)
          data/processed/view1/set_X/feature_spec.json   phien ban, nhom, ablation, SHA-256 benchmark
          reports/view1/feature_report_set_X.csv         NaN/0 theo split, AUC don bien TREN TRAIN, tuong quan voi tuoi
          reports/view1/build_summary.csv                kiem tra + thong ke xu ly du lieu

Nhan tham chieu CHI duoc doc de viet bao cao chan doan (AUC tren train), khong bao gio ghi vao features.

Chay:   python -m src.view1_account.build_features              # A, B, C
Dung :  from src.view1_account.build_features import load_features
        X, meta = load_features("A", config="no_age_rec", split="train")
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.benchmark import dataset_loader as dl  # noqa: E402
from src.view1_account import spec  # noqa: E402
from src.view1_account.features import compute_features  # noqa: E402
from src.view1_account.prepare import prepare_events  # noqa: E402

OUT_DIR = "data/processed/view1"
REPORT_DIR = "reports/view1"
YOUNG = ["<1d", "1-7d", "7-30d"]
SHORTCUT_AUC = 0.95
NONNEG_KINDS = {"count", "amount", "time"}
SIGNED = {"eth_net_flow", "act_log_out_in_ratio"}
UNIT_RATIOS = {"act_share_internal", "act_share_erc20", "eth_share_internal_in", "tok_share_tx_with_token",
               "tok_share_stable_events", "cp_top_share", "exe_share_contract_calls", "exe_failed_ratio",
               "rec_share_events_24h", "act_first_event_in"}


def auc(x: pd.Series, y: pd.Series) -> float:
    m = x.notna()
    x, y = x[m], y[m]
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    r = x.rank(method="average")
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def spearman(x: pd.Series, z: pd.Series) -> float:
    """Tuong quan hang (khong can scipy). Bo cap co NaN; hang so -> NaN."""
    m = x.notna() & z.notna()
    if m.sum() < 3:
        return np.nan
    rx, rz = x[m].rank().to_numpy(float), z[m].rank().to_numpy(float)
    if rx.std() == 0 or rz.std() == 0:
        return np.nan
    return float(np.corrcoef(rx, rz)[0, 1])


def validate(F: pd.DataFrame, samples: pd.DataFrame, expected_n: Optional[int]) -> list:
    err = []
    if expected_n is not None and len(F) != expected_n:
        err.append(f"so mau {len(F)} != {expected_n}")
    if len(F) != len(samples) or set(F.index) != set(samples.sample_id):
        err.append("sample_id khong khop samples")
    if F.index.duplicated().any():
        err.append("sample_id trung")
    if list(F.columns) != spec.FEATURE_NAMES:
        err.append("cot dac trung khac spec")
    if set(F.columns) & set(spec.FORBIDDEN_MODEL_COLUMNS):
        err.append("co cot cam trong dac trung")
    if np.isinf(F.to_numpy()).any():
        err.append("co gia tri vo cung")
    for f in spec.FEATURES:
        col = F[f.name]
        if f.kind == "count" and col.isna().any():
            err.append(f"{f.name}: dac trung dem co NaN")
        if f.kind in NONNEG_KINDS and f.name not in SIGNED and (col < 0).any():
            err.append(f"{f.name}: gia tri am")
        if f.name in UNIT_RATIOS and ((col < 0) | (col > 1 + 1e-9)).any():
            err.append(f"{f.name}: ngoai [0, 1]")
    if (F.act_n_tx > F.act_n_events).any() or (F.act_n_tx_initiated > F.act_n_tx).any():
        err.append("so tx vuot so su kien")
    if (F.act_n_events <= 0).any():
        err.append("mau khong co su kien")
    if (F.age_days <= 0).any() or (F.rec_hours_since_last <= 0).any():
        err.append("co su kien tai/sau t*")
    if (F.age_active_span_days > F.age_days + 1e-9).any():
        err.append("span > tuoi")
    return err


def feature_report(F: pd.DataFrame, meta: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    m = meta.set_index("sample_id").reindex(F.index)
    y = labels.set_index("sample_id")["y_true"].reindex(F.index)
    tr = m.split == "train"
    young = tr & m.age_bucket.isin(YOUNG)
    primary = set(spec.feature_names(spec.PRIMARY_CONFIG))
    rows = []
    for f in spec.FEATURES:
        x = F[f.name]
        r = {"feature": f.name, "group": f.group, "kind": f.kind, "risks": "|".join(f.risks),
             "in_primary_no_age_rec": f.name in primary}
        for sp in dl.SPLITS:
            r[f"nan_rate_{sp}"] = round(float(x[m.split == sp].isna().mean()), 4)
        r["zero_rate_all"] = round(float((x == 0).mean()), 4)
        r["train_median_P"] = float(x[tr & (y == 1)].median())
        r["train_median_BE"] = float(x[tr & (y == 0)].median())
        a = auc(x[tr], y[tr])
        r["train_auc"] = round(a, 4) if a == a else np.nan
        ay = auc(x[young], y[young])
        r["train_auc_age_lt30d"] = round(ay, 4) if ay == ay else np.nan
        rho = spearman(x[tr], F.age_days[tr])
        r["train_spearman_with_age"] = round(rho, 4) if rho == rho else np.nan
        r["shortcut_flag"] = bool(a == a and abs(a - 0.5) >= SHORTCUT_AUC - 0.5)
        rows.append(r)
    return pd.DataFrame(rows)


def build_set(set_name: str, paths: dl.BenchmarkPaths, out_dir: Path, report_dir: Path) -> dict:
    bd = dl.load_benchmark(set_name, paths)
    e, prep_stats = prepare_events(bd.samples, bd.events)
    F = compute_features(e, bd.samples)

    expected = None
    mf = paths.manifest_file()
    if mf.exists():
        c = json.loads(mf.read_text(encoding="utf-8")).get("counts", {}).get(set_name)
        if c:
            expected = sum(v for sp in c.values() for v in sp.values())
    errors = validate(F, bd.samples, expected)

    d = out_dir / f"set_{set_name}"
    d.mkdir(parents=True, exist_ok=True)
    out = F.reset_index()
    out.to_parquet(d / "features.parquet", index=False)
    meta = bd.samples[["sample_id", "group_id", "split", "age_bucket"]]
    meta.to_csv(d / "meta.csv", index=False)
    man_sha = None
    if mf.exists():
        man_sha = json.loads(mf.read_text(encoding="utf-8"))["files"][f"samples_{set_name}"]["sha256"]
    spec_json = {
        "version": spec.VERSION, "set": set_name, "created_utc": datetime.now(timezone.utc).isoformat(),
        "n_samples": len(F), "n_features": F.shape[1], "primary_config": spec.PRIMARY_CONFIG,
        "ablations": {k: spec.feature_names(k) for k in spec.ABLATIONS},
        "features": [{"name": f.name, "group": f.group, "kind": f.kind, "risks": list(f.risks),
                      "description": f.description} for f in spec.FEATURES],
        "stablecoins_usd_approx": {k: v[0] for k, v in spec.STABLECOINS.items()},
        "benchmark_samples_sha256": man_sha, "loader_stats": bd.stats, "prepare_stats": prep_stats,
        "validation_errors": errors,
    }
    (d / "feature_spec.json").write_text(json.dumps(spec_json, indent=2, ensure_ascii=False), encoding="utf-8")

    labels = dl.load_reference_labels(set_name, paths)          # chi cho bao cao chan doan
    rep = feature_report(F, meta, labels)
    report_dir.mkdir(parents=True, exist_ok=True)
    rep.to_csv(report_dir / f"feature_report_set_{set_name}.csv", index=False)
    return {"set": set_name, "F": F, "errors": errors, "prep": prep_stats, "loader": bd.stats, "report": rep,
            "split_counts": meta.split.value_counts().to_dict()}


def load_features(set_name: str, config: str = spec.PRIMARY_CONFIG, split: Optional[str] = None,
                  root: Path = ROOT, out_dir: str = OUT_DIR) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Ma tran dau vao model: CHI cot dac trung cua cau hinh (index = sample_id) + meta de ghep."""
    d = Path(root) / out_dir / f"set_{set_name}"
    F = pd.read_parquet(d / "features.parquet").set_index("sample_id")
    meta = pd.read_csv(d / "meta.csv").set_index("sample_id").reindex(F.index)
    if split is not None:
        keep = meta.split == split
        F, meta = F[keep], meta[keep]
    X = F[spec.feature_names(config)]
    bad = set(X.columns) & set(spec.FORBIDDEN_MODEL_COLUMNS)
    if bad:
        raise ValueError(f"cot cam trong ma tran model: {bad}")
    return X, meta.reset_index()


def main(argv=None) -> int:
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=list(dl.SETS), choices=list(dl.SETS))
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--report-dir", default=REPORT_DIR)
    a = ap.parse_args(argv)
    paths = dl.BenchmarkPaths()
    summary, all_err = [], []
    for s in a.sets:
        print(f"[..] set {s}")
        r = build_set(s, paths, ROOT / a.out_dir, ROOT / a.report_dir)
        F, rep = r["F"], r["report"]
        all_err += [f"{s}: {x}" for x in r["errors"]]
        print(f"  {len(F)} mau x {F.shape[1]} dac trung | split {r['split_counts']}")
        print(f"  cau hinh: " + ", ".join(f"{k}={len(spec.feature_names(k))}" for k in spec.ABLATIONS)
              + f" | chinh = {spec.PRIMARY_CONFIG}")
        print(f"  xu ly: {r['prep']}")
        top = rep.assign(d=(rep.train_auc - 0.5).abs()).sort_values("d", ascending=False).head(6)
        print("  AUC don bien tren train (|AUC-0.5| lon nhat):")
        print(top[["feature", "group", "train_auc", "train_auc_age_lt30d", "train_spearman_with_age",
                   "in_primary_no_age_rec"]].to_string(index=False))
        for k, v in {**r["prep"], **{f"loader_{x}": y for x, y in r["loader"].items() if x != "set"}}.items():
            summary.append({"set": s, "metric": k, "value": v})
        summary += [{"set": s, "metric": "n_samples", "value": len(F)},
                    {"set": s, "metric": "n_features", "value": F.shape[1]},
                    {"set": s, "metric": "n_shortcut_flags_train", "value": int(rep.shortcut_flag.sum())},
                    {"set": s, "metric": "n_shortcut_flags_primary",
                     "value": int((rep.shortcut_flag & rep.in_primary_no_age_rec).sum())},
                    {"set": s, "metric": "validation_errors", "value": "; ".join(r["errors"]) or "none"}]
    rd = ROOT / a.report_dir
    rd.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).to_csv(rd / "build_summary.csv", index=False)
    print(f"\n-> {ROOT / a.out_dir}/set_X/ | {rd}")
    if all_err:
        print("[FAIL] " + "; ".join(all_err))
        return 2
    print("[OK] View 1: du mau, 62 dac trung, khong nhan/dinh danh trong ma tran, kiem tra dat")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
