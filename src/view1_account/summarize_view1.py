"""
Tong hop cuoi View 1 va doi chieu tieu chi thanh cong (khong huan luyen).

  --snapshot-protected : sha256 moi file trong thu muc duoc bao ve -> reports/view1/final/protected_hash_before.csv
  --snapshot-frozen    : sha256 moi KET QUA THUC NGHIEM da freeze (reports/view1, data/processed/view1, tru final/ va
                         tests/) -> reports/view1/final/frozen_hash_before.csv (chup SAU khi xong thuc nghiem, TRUOC tong hop)
  --final              : bang RQ1, RQ2, do nhay prior, tong quat hoa; success_criteria.csv (21 tieu chi, PASS/WARN/FAIL/
                         NOT_RUN, kem kind/finding/reason - xem criteria_view1.py); protected_hash_check.csv;
                         frozen_hash_check.csv; VIEW1_RESULTS.md. File cu trong final/ co noi dung khac duoc luu vao
                         final/archive/<thoi diem>/ truoc khi ghi.

Chay:  python -m src.view1_account.summarize_view1 --snapshot-protected
       python -m src.view1_account.summarize_view1 --snapshot-frozen
       python -m src.view1_account.summarize_view1 --final
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.view1_account import run_store as store  # noqa: E402
from src.view1_account import spec  # noqa: E402

FINAL = "reports/view1/final"
PROTECTED = ("reports/view1/baselines", "data/processed/view1/baselines", "reports/view1/mlp", "data/processed/view1/mlp",
             "reports/view1/mlp_quick", "data/processed/view1/mlp_quick", "data/processed/view1/set_A",
             "data/processed/view1/set_B", "data/processed/view1/set_C", "data/processed/pu_masks",
             "data/interim/benchmark_daas", "reports/benchmark_daas")
FROZEN = ("reports/view1", "data/processed/view1", "data/processed/pu_masks", "data/interim/benchmark_daas",
          "reports/benchmark_daas")
FROZEN_EXCLUDE = ("reports/view1/final", "reports/view1/tests")
METRICS = ["macro_f1", "pr_auc", "roc_auc", "ece", "brier", "recall", "precision"]


def _read(root, p):
    p = Path(root) / p
    return pd.read_csv(p) if p.exists() else None


def snapshot(root: Path) -> pd.DataFrame:
    rows = []
    for d in PROTECTED:
        base = Path(root) / d
        if not base.exists():
            rows.append({"path": d, "sha256": "MISSING_DIR"})
            continue
        for f in sorted(base.rglob("*")):
            if f.is_file() and not f.name.endswith(".tmp") and f.name != store.LOCK_FILE:
                rows.append({"path": f.relative_to(root).as_posix(), "sha256": store.sha256_file(f)})
    return pd.DataFrame(rows)


def snapshot_frozen(root: Path) -> pd.DataFrame:
    rows = []
    for d in FROZEN:
        base = Path(root) / d
        if not base.exists():
            continue
        for f in sorted(base.rglob("*")):
            rel = f.relative_to(root).as_posix()
            if f.is_file() and not rel.startswith(FROZEN_EXCLUDE) and not f.name.endswith(".tmp") and f.name != store.LOCK_FILE:
                rows.append({"path": rel, "sha256": store.sha256_file(f)})
    return pd.DataFrame(rows)


def hash_check(root: Path, before_name: str = "protected_hash_before.csv", snap_fn=None) -> pd.DataFrame:
    before = _read(root, f"{FINAL}/{before_name}")
    if before is None:
        return pd.DataFrame()
    now = (snap_fn or snapshot)(root).set_index("path").sha256
    b = before.set_index("path").sha256
    out = pd.DataFrame({"before": b}).join(now.rename("after"), how="outer")
    # file MOI trong thu muc mlp (vd mlp/smoke da co tu truoc) khong tinh la thay doi; file cu bi sua/xoa moi la loi
    out["status"] = np.where(out.before.isna(), "NEW", np.where(out.after.isna(), "DELETED",
                                                               np.where(out.before == out.after, "SAME", "CHANGED")))
    return out.reset_index().rename(columns={"index": "path"})


def _mean_std(df, keys):
    agg = {}
    for m in METRICS:
        if f"{m}_mean" in df:
            agg[f"{m}_mean"] = (f"{m}_mean", "first")
            agg[f"{m}_std"] = (f"{m}_std", "first")
    agg["n_runs"] = ("n_runs", "first")
    return df.groupby(keys, dropna=False).agg(**agg).reset_index()


def rq1(root) -> pd.DataFrame:
    fr = [x for x in (_read(root, "reports/view1/mlp/summary.csv"), _read(root, "reports/view1/baselines/summary.csv")) if x is not None]
    if not fr:
        return pd.DataFrame()
    s = pd.concat(fr, ignore_index=True)
    s = s[(s.regime == "pn_oracle") & (s.config == spec.PRIMARY_CONFIG) & (s.eval_split == "test")]
    return _mean_std(s, ["set", "model", "subset", "protocol"])


def rq2(root) -> pd.DataFrame:
    pn, nn = _read(root, "reports/view1/mlp/summary.csv"), _read(root, "reports/view1/mlp_nnpu_B/summary.csv")
    fr = [x for x in (pn, nn) if x is not None]
    if not fr:
        return pd.DataFrame()
    s = pd.concat(fr, ignore_index=True)
    s = s[(s.protocol == "temporal") & (s.config == spec.PRIMARY_CONFIG) & (s.eval_split == "test")
          & s.regime.isin(["pn_oracle", "pn_naive", "nnpu_B_oracle", "nnpu_B_est"])]
    t = _mean_std(s, ["set", "label_rate", "regime", "subset"])
    f05 = [x for x in (_read(root, "reports/view1/eval_thresholds/mlp/summary_fixed05.csv"),
                       _read(root, "reports/view1/eval_thresholds/mlp_nnpu_B/summary_fixed05.csv")) if x is not None]
    if f05:
        f = pd.concat(f05, ignore_index=True)
        f = f[(f.protocol == "temporal") & (f.config == spec.PRIMARY_CONFIG) & (f.eval_split == "test")]
        f = f.groupby(["set", "label_rate", "regime", "subset"]).agg(
            macro_f1_at05=("macro_f1_mean", "first"), recall_at05=("recall_mean", "first"),
            pred_pos_rate_at05=("pred_pos_rate_mean", "first")).reset_index()
        t = t.merge(f, on=["set", "label_rate", "regime", "subset"], how="left")
    return t


def prior_sensitivity(root) -> pd.DataFrame:
    r = _read(root, "reports/view1/mlp_nnpu_B/results.csv")
    if r is None:
        return pd.DataFrame()
    r = r[(r.eval_split == "test") & (r.subset == "all") & (r.seed == 0)
          & (r.regime.str.contains("sens") | (r.regime == "nnpu_B_oracle") | (r.regime == "nnpu_B_est"))]
    cols = ["set", "label_rate", "regime", "prior_source", "prior_factor", "prior_value", "prior_oracle"] + \
           [c for c in ("macro_f1", "pr_auc", "roc_auc", "ece", "brier", "recall", "pred_pos_rate") if c in r]
    return r[[c for c in cols if c in r.columns]].sort_values(["set", "label_rate", "prior_value"])


def generalization(root) -> pd.DataFrame:
    fr = []
    for p in ("reports/view1/mlp/summary.csv", "reports/view1/baselines/summary.csv", "reports/view1/mlp_nnpu_B/summary.csv"):
        x = _read(root, p)
        if x is not None:
            fr.append(x)
    if not fr:
        return pd.DataFrame()
    s = pd.concat(fr, ignore_index=True)
    s = s[s.eval_split == "test"]
    g = s.groupby(["model", "protocol", "config", "regime", "label_rate", "subset"])
    out = g.agg(n_sets=("set", "nunique"), macro_f1_across_sets_mean=("macro_f1_mean", "mean"),
                macro_f1_across_sets_std=("macro_f1_mean", "std"), pr_auc_across_sets_mean=("pr_auc_mean", "mean"),
                pr_auc_across_sets_std=("pr_auc_mean", "std"), macro_f1_seed_std_mean=("macro_f1_std", "mean")).reset_index()
    return out


# ------------------------------------------------------------------ tieu chi thanh cong (xem criteria_view1.py)
def criteria(root: Path, hc: pd.DataFrame, fc: pd.DataFrame = None) -> pd.DataFrame:
    from src.view1_account.criteria_view1 import criteria as _criteria
    return _criteria(root, hc, fc)


def write_versioned(path: Path, df: pd.DataFrame, archive_dir: Path) -> None:
    """Ghi CSV; neu file cu ton tai va noi dung khac -> sao luu vao archive_dir truoc (khong mat ban cu)."""
    path = Path(path)
    if path.exists():
        tmp = path.with_name(path.name + ".new.tmp")
        df.to_csv(tmp, index=False)
        same = tmp.read_bytes() == path.read_bytes()
        tmp.unlink()
        if same:
            return
        archive_dir.mkdir(parents=True, exist_ok=True)
        (archive_dir / path.name).write_bytes(path.read_bytes())
    store.write_csv(path, df)


def md_table(df: pd.DataFrame, nd: int = 3) -> str:
    if df is None or not len(df):
        return "_(chua co du lieu)_\n"
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].round(nd)
    head = "| " + " | ".join(map(str, d.columns)) + " |\n| " + " | ".join("---" for _ in d.columns) + " |\n"
    cell = lambda v: "" if pd.isna(v) else str(v).replace("|", "\\|")  # noqa: E731  (giu bang markdown khong vo cot)
    return head + "".join("| " + " | ".join(cell(v) for v in row) + " |\n" for row in d.itertuples(index=False))


def main(argv=None, root: Path = ROOT) -> int:
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot-protected", action="store_true")
    ap.add_argument("--snapshot-frozen", action="store_true")
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args(argv)
    root = Path(root)
    fin = root / FINAL
    if a.snapshot_protected:
        p = fin / "protected_hash_before.csv"
        if p.exists():
            print(f"[CRITICAL] da co {p.relative_to(root).as_posix()} -> khong ghi de (doi ten neu muon chup lai)")
            return 2
        snap = snapshot(root)
        store.write_csv(p, snap)
        miss = snap[snap.sha256 == "MISSING_DIR"]
        print(f"[OK] {len(snap) - len(miss)} file -> {p.relative_to(root).as_posix()}" + (f" | thieu thu muc: {list(miss.path)}" if len(miss) else ""))
        return 0
    if a.snapshot_frozen:
        p = fin / "frozen_hash_before.csv"
        if p.exists():
            print(f"[CRITICAL] da co {p.relative_to(root).as_posix()} -> khong ghi de")
            return 2
        snap = snapshot_frozen(root)
        store.write_csv(p, snap)
        print(f"[OK] {len(snap)} file ket qua da freeze -> {p.relative_to(root).as_posix()}")
        return 0
    if not a.final:
        ap.print_help()
        return 2
    hc = hash_check(root)
    fc = hash_check(root, "frozen_hash_before.csv", snapshot_frozen)
    tables = {"rq1_random_vs_temporal": rq1(root), "rq2_pn_vs_nnpu": rq2(root), "rq2_prior_sensitivity": prior_sensitivity(root),
              "generalization_summary": generalization(root), "protected_hash_check": hc, "frozen_hash_check": fc}
    stamp = store.now_utc().replace(":", "").replace("-", "")[:15]
    for k, df in tables.items():
        if len(df):
            write_versioned(fin / f"{k}.csv", df, fin / "archive" / stamp)
    crit = criteria(root, hc, fc)
    write_versioned(fin / "success_criteria.csv", crit, fin / "archive" / stamp)
    md = ["# View 1 - Ket qua tong hop", "", f"Tao luc {store.now_utc()} boi summarize_view1.py. So lieu lay tu cac file CSV ben canh.", "",
          "## Doi chieu tieu chi thanh cong", "", md_table(crit),
          "## RQ2: PN-oracle, PN-naive, nnPU (Test, no_age_rec, temporal, toan bo)", "",
          md_table(tables["rq2_pn_vs_nnpu"][tables["rq2_pn_vs_nnpu"].subset == "all"] if len(tables["rq2_pn_vs_nnpu"]) else None),
          "## RQ1: random so voi temporal (PN-oracle, Test)", "",
          md_table(tables["rq1_random_vs_temporal"][tables["rq1_random_vs_temporal"].subset == "all"] if len(tables["rq1_random_vs_temporal"]) else None),
          "## Do nhay prior (seed 0, Test)", "", md_table(tables["rq2_prior_sensitivity"])]
    p_md = fin / "VIEW1_RESULTS.md"
    if p_md.exists():
        (fin / "archive" / stamp).mkdir(parents=True, exist_ok=True)
        (fin / "archive" / stamp / "VIEW1_RESULTS.md").write_bytes(p_md.read_bytes())
    store.write_text(p_md, "\n".join(md))
    with pd.option_context("display.width", 250, "display.max_colwidth", 90):
        print(crit[["id", "status", "kind", "criterion", "reason"]].to_string(index=False))
    n = crit.status.value_counts()
    print(f"[OK] 21 tieu chi: " + ", ".join(f"{k} {int(n.get(k, 0))}" for k in ("PASS", "WARN", "FAIL", "NOT_RUN")))
    return 1 if (crit.status == "FAIL").any() else 0


if __name__ == "__main__":
    raise SystemExit(main())
