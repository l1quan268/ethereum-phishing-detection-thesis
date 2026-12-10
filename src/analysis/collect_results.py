#!/usr/bin/env python3
"""
Gop ket qua moi lan chay (View 1/2/3 + Fusion) ve mot schema chung, khu trung theo khoa
(giu ban moi nhat theo mtime), kiem tra do phu RQ1-RQ3, va tao chi muc predictions.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis import (  # noqa: E402
    ALL_COLUMNS,
    KEY_COLUMNS,
    RQ1_FIXED_EVAL_CUTOFFS,
    RQ1_TEMPORAL_CUTOFFS,
    RQ2_RATES,
    RQ3_COMBOS,
)

V1_MODEL_MAP = {"lr": "LR", "xgb": "XGB", "mlp": "MLP_V1"}


def _norm_combo(v) -> str:
    s = str(v).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s


def _rel_posix(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _base_frame(df: pd.DataFrame, path: Path, root: Path) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for col in ALL_COLUMNS:
        out[col] = np.nan
    out["_mtime"] = float(path.stat().st_mtime)
    out["source_file"] = _rel_posix(path, root)
    return out


def _copy_known(out: pd.DataFrame, df: pd.DataFrame, mapping: dict[str, str] | None = None) -> pd.DataFrame:
    mapping = mapping or {}
    for col in ALL_COLUMNS:
        src = mapping.get(col, col)
        if src in df.columns:
            out[col] = df[src].values
    return out


def _load_view1_v02(root: Path) -> list[pd.DataFrame]:
    frames = []
    rep = root / "reports/view1"
    if not rep.exists():
        return frames
    for p in sorted(rep.glob("v02_*.csv")):
        if p.name.endswith(("_summary.csv", "_months.csv")):
            continue
        df = pd.read_csv(p)
        if df.empty:
            continue
        out = _base_frame(df, p, root)
        out = _copy_known(out, df, {"feature_config": "feature_setting"})
        out["model"] = df["model"].astype(str).str.lower().map(lambda m: V1_MODEL_MAP.get(m, m))
        out["view_combination"] = "1"
        frames.append(out)
    return frames


def _load_view1_baselines(root: Path) -> list[pd.DataFrame]:
    p = root / "reports/view1/baselines/results.csv"
    if not p.exists():
        return []
    df = pd.read_csv(p)
    if df.empty or "subset" not in df.columns:
        return []
    df = df[df["subset"] == "all"].copy()
    val_df = df[df["eval_split"] == "val"][["run_id", "pr_auc", "roc_auc", "macro_f1"]].rename(
        columns={"pr_auc": "val_pr_auc", "roc_auc": "val_roc_auc", "macro_f1": "val_macro_f1_tval"}
    )
    te_df = df[df["eval_split"] == "test"].copy()
    if te_df.empty:
        return []
    te_df = te_df.merge(val_df, on="run_id", how="left")
    out = _base_frame(te_df, p, root)
    out = _copy_known(
        out,
        te_df,
        {
            "feature_config": "config",
            "split_mode": "protocol",
            "c": "label_rate",
            "t_val": "threshold",
            "base_rate": "pos_rate",
            "macro_f1_tval": "macro_f1",
            "f1_p_tval": "f1_pos",
            "recall_p_tval": "recall",
            "precision_p_tval": "precision",
        },
    )
    out["model"] = te_df["model"].astype(str).str.lower().map(lambda m: V1_MODEL_MAP.get(m, m))
    out["view_combination"] = "1"
    out["loss"] = "pn"
    out["pn_weight"] = "count"
    out["prior_mode"] = np.where(te_df["label_rate"].astype(float) >= 1.0, "none_pn", te_df["regime"].astype(str))
    out["prior_value"] = 0.0
    out["cutoff"] = [
        "temporal_default" if str(pr) == "temporal" else f"random_seed{int(sd)}"
        for pr, sd in zip(te_df["protocol"], te_df["seed"])
    ]
    return [out]


def _infer_v2_cutoff(df: pd.DataFrame, path: Path) -> list[str]:
    if "cutoff" in df.columns and df["cutoff"].notna().all():
        return df["cutoff"].astype(str).tolist()
    stem = path.stem
    tag = str(df["tag"].iloc[0])
    s = str(df["set"].iloc[0])
    prefix = f"v02_{tag}_{s}"
    suffix = stem[len(prefix):] if stem.startswith(prefix) else ""
    if suffix == "":
        return ["temporal_default"] * len(df)
    if suffix == "_random":
        return [f"random_seed{int(sd)}" for sd in df["seed"]]
    return [suffix.lstrip("_")] * len(df)


def _load_view2(root: Path) -> list[pd.DataFrame]:
    frames = []
    rep = root / "reports/view2"
    if not rep.exists():
        return frames
    for p in sorted(rep.glob("v02_*.csv")):
        if p.name.endswith(("_summary.csv", "_groups.csv", "_months.csv")):
            continue
        df = pd.read_csv(p)
        if df.empty or "seed" not in df.columns:
            continue
        out = _base_frame(df, p, root)
        out = _copy_known(
            out,
            df,
            {
                "feature_config": "tag",
                "t_val": "threshold",
                "macro_f1_tval": "macro_f1",
                "f1_p_tval": "f1_p",
                "recall_p_tval": "recall_p",
                "precision_p_tval": "precision_p",
            },
        )
        out["model"] = "GRU_V2"
        out["view_combination"] = "2"
        out["cutoff"] = _infer_v2_cutoff(df, p)
        if "pn_weight" not in df.columns or df["pn_weight"].isna().any():
            out["pn_weight"] = [
                "balanced" if str(ls).strip() == "pn" else "-" for ls in df["loss"]
            ]
        if "prior_value" not in df.columns or df["prior_value"].isna().any():
            if "prior" in df.columns:
                out["prior_value"] = df["prior"].values
        if "prior_mode" not in df.columns or df["prior_mode"].isna().any():
            out["prior_mode"] = [
                "true_u" if str(ls).strip() == "nnpu" else "none_pn" for ls in df["loss"]
            ]
        frames.append(out)
    return frames


def _load_view3(root: Path) -> list[pd.DataFrame]:
    frames = []
    rep = root / "reports/view3"
    if not rep.exists():
        return frames
    for p in sorted(rep.glob("v02_*.csv")):
        if p.name.endswith("_summary.csv"):
            continue
        df = pd.read_csv(p)
        if df.empty or "seed" not in df.columns:
            continue
        out = _base_frame(df, p, root)
        out = _copy_known(out, df)
        out["model"] = "GAT_V3"
        out["view_combination"] = "3"
        if "level" in df.columns and "k" in df.columns:
            out["feature_config"] = [f"{lv}_k{int(k)}" for lv, k in zip(df["level"], df["k"])]
            out["v3_level"] = df["level"].astype(str).values
        if "prior_value" not in df.columns and "prior" in df.columns:
            out["prior_value"] = df["prior"].values
        if "prior_mode" not in df.columns:
            out["prior_mode"] = [
                "formula" if str(ls).strip() == "nnpu" else "none_pn" for ls in df["loss"]
            ]
        if "pn_weight" in df.columns:
            out["pn_weight"] = [
                "-" if str(ls).strip() == "nnpu" else str(pw)
                for ls, pw in zip(df["loss"], df["pn_weight"])
            ]
        frames.append(out)
    return frames


def _load_fusion(root: Path) -> list[pd.DataFrame]:
    frames = []
    rep = root / "reports/fusion"
    if not rep.exists():
        return frames
    for p in sorted(rep.glob("fusion_*.csv")):
        # Bo qua thu muc smoke/
        if "smoke" in p.parts:
            continue
        df = pd.read_csv(p)
        if df.empty:
            continue
        out = _base_frame(df, p, root)
        out = _copy_known(out, df, {"feature_config": "feature_setting"})
        out["model"] = "Fusion"
        out["view_combination"] = df["view_combination"].map(_norm_combo)
        frames.append(out)
    return frames


def collect_master_runs(root: Path, gru_from_fusion: bool = True) -> tuple[pd.DataFrame, list[str]]:
    fusion_frames = _load_fusion(root)
    gru_frames = []
    if gru_from_fusion:
        for fdf in fusion_frames:
            sub = fdf[(fdf["view_combination"] == "2") & (fdf["feature_config"] == "no_age_rec")].copy()
            if not sub.empty:
                sub["model"] = "GRU_V2"
                sub["view_combination"] = "2"
                sub["feature_config"] = "fusion_combo2"
                gru_frames.append(sub)
    else:
        gru_frames = _load_view2(root)

    frames = (
        _load_view1_v02(root)
        + _load_view1_baselines(root)
        + gru_frames
        + _load_view3(root)
        + fusion_frames
    )
    if not frames:
        return pd.DataFrame(columns=ALL_COLUMNS), []

    df = pd.concat(frames, ignore_index=True)
    for col in ("set", "model", "view_combination", "feature_config", "split_mode", "cutoff", "loss", "pn_weight"):
        df[col] = df[col].fillna("").astype(str).str.strip()
    df["view_combination"] = df["view_combination"].map(_norm_combo)
    df["c"] = pd.to_numeric(df["c"], errors="coerce").round(4)
    df["seed"] = pd.to_numeric(df["seed"], errors="coerce").astype("Int64")

    df["run_id"] = [
        "|".join(str(row[k]) for k in KEY_COLUMNS)
        for _, row in df[KEY_COLUMNS].iterrows()
    ]

    # Khu trung theo KEY_COLUMNS, giu ban co _mtime moi nhat va ghi canh bao
    warnings: list[str] = []
    df = df.sort_values(["_mtime", "source_file"], kind="mergesort").reset_index(drop=True)
    dup_mask = df.duplicated(subset=KEY_COLUMNS, keep="last")
    if dup_mask.any():
        dup_keys = df.loc[dup_mask, "run_id"].unique().tolist()
        for rid in dup_keys:
            sub = df[df["run_id"] == rid]
            kept = sub.iloc[-1]["source_file"]
            dropped = sub.iloc[:-1]["source_file"].tolist()
            msg = f"[WARN] Trung khoa {rid}: giu {kept}, bo {dropped}"
            warnings.append(msg)
            print(msg, file=sys.stderr)
        df = df[~dup_mask].copy()

    df = df.drop(columns=["_mtime"]).sort_values(KEY_COLUMNS).reset_index(drop=True)
    for col in ALL_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    return df[ALL_COLUMNS], warnings


def _primary_mask(df: pd.DataFrame) -> pd.Series:
    return (
        ((df["model"].isin(["LR", "XGB", "MLP_V1", "Fusion"])) & (df["feature_config"] == "no_age_rec"))
        | ((df["model"] == "GRU_V2") & (df["feature_config"].isin(["fusion_combo2", "extended_dup1"])))
        | ((df["model"] == "GAT_V3") & (df["feature_config"] == "B_k64"))
    )


def build_coverage(master: pd.DataFrame) -> pd.DataFrame:
    rows = []
    m = master[_primary_mask(master)].copy() if not master.empty else master

    def check(rq: str, s: str, model: str, combo: str, split_mode: str, cutoff: str, c: float, loss: str, n_exp: int):
        if m.empty:
            n_found, seeds_found = 0, ""
        else:
            q = (
                (m["set"] == s)
                & (m["model"] == model)
                & (m["view_combination"] == combo)
                & (m["split_mode"] == split_mode)
                & np.isclose(m["c"].astype(float), c)
                & (m["loss"] == loss)
            )
            if cutoff == "random*":
                q &= m["cutoff"].str.startswith("random_seed")
            else:
                q &= m["cutoff"] == cutoff
            sub = m[q]
            n_found = int(len(sub))
            seeds_found = ",".join(str(x) for x in sorted(sub["seed"].dropna().unique().tolist()))
        status = "COMPLETE" if n_found >= n_exp else ("PARTIAL" if n_found > 0 else "MISSING")
        rows.append({
            "rq": rq, "set": s, "model": model, "view_combination": combo,
            "split_mode": split_mode, "cutoff": cutoff, "c": c, "loss": loss,
            "n_expected": n_exp, "n_found": n_found, "seeds_found": seeds_found, "status": status,
        })

    rq1_models = [
        ("LR", "1", 1), ("XGB", "1", 1), ("MLP_V1", "1", 3),
        ("GRU_V2", "2", 3), ("GAT_V3", "3", 3), ("Fusion", "123", 3), ("Fusion", "12", 3),
    ]
    for s in ("A", "B", "C"):
        for model, combo, n_exp in rq1_models:
            for cut in RQ1_TEMPORAL_CUTOFFS:
                check("RQ1", s, model, combo, "temporal", cut, 1.0, "pn", n_exp)
            check("RQ1", s, model, combo, "random", "random*", 1.0, "pn", 3)
            for cut in RQ1_FIXED_EVAL_CUTOFFS:
                check("RQ1_fixed_eval", s, model, combo, "temporal", cut, 1.0, "pn", n_exp)

        for model, combo, _ in rq1_models:
            losses = ("pn",) if model in ("LR", "XGB") else ("pn", "nnpu")
            for c in RQ2_RATES:
                for ls in losses:
                    if ls == "nnpu" and c >= 1.0:
                        continue
                    check("RQ2", s, model, combo, "temporal", "temporal_default", c, ls, 3)

        for combo in RQ3_COMBOS:
            check("RQ3", s, "Fusion", combo, "temporal", "temporal_default", 1.0, "pn", 3)

    return pd.DataFrame(rows)


def _extract_set_from_parts(parts: tuple[str, ...]) -> str:
    for pt in parts:
        m = re.fullmatch(r"set_([ABC])", pt)
        if m:
            return m.group(1)
    return ""


def build_predictions_index(root: Path, gru_from_fusion: bool = True) -> pd.DataFrame:
    rows = []

    # 1. Fusion predictions.parquet (dong thoi nhan ban combo "2" thanh GRU_V2 neu gru_from_fusion=True)
    fus_root = root / "data/processed/fusion"
    if fus_root.exists():
        for p in sorted(fus_root.glob("**/predictions.parquet")):
            rel = _rel_posix(p, root)
            s = _extract_set_from_parts(p.parts)
            df = pd.read_parquet(p, columns=["view_combination", "cutoff", "c", "seed", "loss"])
            df["view_combination"] = df["view_combination"].map(_norm_combo)
            for (cmb, cut, c, sd, ls), grp in df.groupby(["view_combination", "cutoff", "c", "seed", "loss"]):
                rec = {
                    "path": rel, "set": s, "model": "Fusion", "view_combination": cmb,
                    "cutoff": str(cut), "c": float(c), "seed": int(sd), "loss": str(ls),
                    "n_rows": int(len(grp)),
                }
                rows.append(rec)
                if gru_from_fusion and cmb == "2":
                    rows.append({**rec, "model": "GRU_V2"})

    # 2. View 1 preds/*.csv
    v1_root = root / "data/processed/view1/v02"
    if v1_root.exists():
        for p in sorted(v1_root.glob("**/preds/*.csv")):
            rel = _rel_posix(p, root)
            parts = p.relative_to(v1_root).parts
            split_name = parts[0] if len(parts) >= 3 else ""
            s = _extract_set_from_parts(parts)
            df = pd.read_csv(p, usecols=["model", "loss", "c", "seed"])
            if df.empty:
                continue
            m0 = str(df["model"].iloc[0]).lower()
            rows.append({
                "path": rel, "set": s, "model": V1_MODEL_MAP.get(m0, m0), "view_combination": "1",
                "cutoff": split_name, "c": float(df["c"].iloc[0]), "seed": int(df["seed"].iloc[0]),
                "loss": str(df["loss"].iloc[0]), "n_rows": int(len(df)),
            })

    # 3. View 2 legacy predictions.csv (chi nap khi --legacy-gru-v2)
    v2_root = root / "data/processed/view2"
    if not gru_from_fusion and v2_root.exists():
        for p in sorted(v2_root.glob("**/predictions.csv")):
            rel = _rel_posix(p, root)
            s = _extract_set_from_parts(p.parts)
            pdir = p.parent.name
            if pdir == "preds":
                cut = "temporal_default"
            elif pdir == "preds_random":
                cut = "random"
            elif pdir.startswith("preds_"):
                cut = pdir[len("preds_"):]
            else:
                cut = pdir
            df = pd.read_csv(p, usecols=["c", "seed", "loss"])
            for (c, sd, ls), grp in df.groupby(["c", "seed", "loss"]):
                cut_val = f"random_seed{int(sd)}" if cut == "random" else cut
                rows.append({
                    "path": rel, "set": s, "model": "GRU_V2", "view_combination": "2",
                    "cutoff": cut_val, "c": float(c), "seed": int(sd), "loss": str(ls),
                    "n_rows": int(len(grp)),
                })

    # 4. View 3 predictions.csv
    v3_root = root / "data/processed/view3"
    if v3_root.exists():
        for p in sorted(v3_root.glob("**/predictions.csv")):
            rel = _rel_posix(p, root)
            s = _extract_set_from_parts(p.parts)
            cut = p.parent.name
            df = pd.read_csv(p, usecols=["c", "seed", "loss"])
            for (c, sd, ls), grp in df.groupby(["c", "seed", "loss"]):
                rows.append({
                    "path": rel, "set": s, "model": "GAT_V3", "view_combination": "3",
                    "cutoff": cut, "c": float(c), "seed": int(sd), "loss": str(ls),
                    "n_rows": int(len(grp)),
                })

    cols = ["path", "set", "model", "view_combination", "cutoff", "c", "seed", "loss", "n_rows"]
    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows, columns=cols).sort_values(cols[:8]).reset_index(drop=True)


def run_collect(
    root: Path, out_dir: Path, gru_from_fusion: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    out_dir.mkdir(parents=True, exist_ok=True)
    master, _ = collect_master_runs(root, gru_from_fusion=gru_from_fusion)
    coverage = build_coverage(master)
    preds_idx = build_predictions_index(root, gru_from_fusion=gru_from_fusion)

    master.to_csv(out_dir / "master_runs.csv", index=False)
    master.to_parquet(out_dir / "master_runs.parquet", index=False)
    coverage.to_csv(out_dir / "coverage.csv", index=False)
    preds_idx.to_csv(out_dir / "predictions_index.csv", index=False)
    return master, coverage, preds_idx


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(ROOT), help="Thu muc goc repo")
    ap.add_argument("--out-dir", default=None, help="Mac dinh <root>/reports/results")
    ap.add_argument("--legacy-gru-v2", action="store_true",
                    help="Doc GRU_V2 tu reports/view2/v02_*.csv cu thay vi Fusion combo 2")
    a = ap.parse_args(argv)

    root = Path(a.root).resolve()
    out_dir = Path(a.out_dir) if a.out_dir else (root / "reports/results")
    if not out_dir.is_absolute():
        out_dir = root / out_dir

    master, coverage, preds_idx = run_collect(root, out_dir, gru_from_fusion=not a.legacy_gru_v2)
    print(f"[collect] master_runs: {len(master)} runs -> {out_dir / 'master_runs.csv'}")
    print(f"[collect] predictions_index: {len(preds_idx)} entries -> {out_dir / 'predictions_index.csv'}")
    if not coverage.empty:
        summary = coverage.groupby(["rq", "set", "status"]).size().unstack(fill_value=0)
        print("\n=== COVERAGE SUMMARY ===")
        print(summary.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
