#!/usr/bin/env python3
"""
Sinh Bang 0-6 dung cau truc docs/KE_HOACH_BANG_KET_QUA_RQ1_RQ3.md (cung dong, cot, thu tu), 3 dinh dang
.csv / .md (o = mean ± std qua seed) / .tex vao <root>/results/tables/T{0..6}_*.  O thieu so lieu = "—".
  python -m src.analysis.make_tables --root reports/_smoke [--data-root .] [--preds-root ...]
Tien ich: bootstrap_ci(preds, metric, n=1000, by="group_id", preds_b=None) -> KTC 95% PR-AUC / chenh lech 2 mo hinh.

--legacy: bang cu T0-T8 tu master_runs.csv (--root = thu muc repo, --set).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis import (  # noqa: E402
    RQ1_FIXED_EVAL_CUTOFFS,
    RQ1_TEMPORAL_CUTOFFS,
    RQ2_RATES,
    RQ3_COMBOS,
)


def average_precision(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    if len(y) == 0 or int(y.sum()) == 0:
        return float("nan")
    order = np.argsort(-p, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys)
    return float(((tp / np.arange(1, len(ys) + 1)) * ys).sum() / max(int(ys.sum()), 1))


def fmt_mean_sd(vals, digits: int = 3) -> str:
    arr = pd.to_numeric(pd.Series(list(vals)), errors="coerce").dropna().to_numpy(dtype=float)
    if len(arr) == 0:
        return "—"
    if len(arr) == 1:
        return f"{arr[0]:.{digits}f}"
    return f"{arr.mean():.{digits}f} ± {arr.std(ddof=1):.{digits}f}"


def _tex_escape(s: object) -> str:
    txt = str(s)
    txt = txt.replace("\\", "\\textbackslash{}")
    for ch in ("_", "%", "&", "#"):
        txt = txt.replace(ch, "\\" + ch)
    for a, b in (("±", "$\\pm$"), ("Δ", "$\\Delta$"), ("≤", "$\\le$"), ("↓", "$\\downarrow$"),
                 ("−", "$-$"), ("—", "---"), ("–", "--"), ("·", "$\\cdot$")):
        txt = txt.replace(a, b)
    return txt


def export_table(df: pd.DataFrame, out_dir: Path, name: str, caption: str, note: str) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_p = out_dir / f"{name}.csv"
    md_p = out_dir / f"{name}.md"
    tex_p = out_dir / f"{name}.tex"

    df.to_csv(csv_p, index=False)

    # Markdown
    cols = list(df.columns)
    lines = [
        f"### {caption}",
        "",
        "| " + " | ".join(str(c) for c in cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    if note:
        lines.extend(["", f"*{note}*"])
    md_p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # LaTeX booktabs
    align = "l" * len(cols)
    tlines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{_tex_escape(caption)}}}",
        f"\\begin{{tabular}}{{{align}}}",
        "\\toprule",
        " & ".join(_tex_escape(c) for c in cols) + " \\\\",
        "\\midrule",
    ]
    for _, row in df.iterrows():
        tlines.append(" & ".join(_tex_escape(row[c]) for c in cols) + " \\\\")
    tlines.extend(["\\bottomrule", "\\end{tabular}"])
    if note:
        tlines.append(f"\\par\\vspace{{2pt}}{{\\footnotesize {_tex_escape(note)}}}")
    tlines.append("\\end{table}")
    tex_p.write_text("\n".join(tlines) + "\n", encoding="utf-8")
    return [csv_p.name, md_p.name, tex_p.name]


def filter_primary(master: pd.DataFrame) -> pd.DataFrame:
    if master.empty:
        return master.copy()
    df = master.copy()
    df["view_combination"] = df["view_combination"].astype(str).str.replace(r"\.0$", "", regex=True)
    cfg_ok = (
        ((df["model"].isin(["LR", "XGB", "MLP_V1", "Fusion"])) & (df["feature_config"] == "no_age_rec"))
        | ((df["model"] == "GRU_V2") & (df["feature_config"].isin(["fusion_combo2", "extended_dup1"])))
        | ((df["model"] == "GAT_V3") & (df["feature_config"] == "B_k64"))
    )
    pn_ok = (df["loss"] != "pn") | (df["pn_weight"] == "count") | ((df["model"] == "GRU_V2") & (df["pn_weight"] == "balanced"))
    return df[cfg_ok & pn_ok].copy()


def _model_specs(df: pd.DataFrame) -> list[tuple[str, str, str]]:
    specs = [
        ("LR", "LR", "1"),
        ("XGB", "XGB", "1"),
        ("MLP_V1", "MLP_V1", "1"),
        ("GRU_V2", "GRU_V2", "2"),
        ("GAT_V3", "GAT_V3", "3"),
        ("Fusion 123", "Fusion", "123"),
    ]
    has_12 = not df[(df["model"] == "Fusion") & (df["view_combination"] == "12")].empty
    has_123 = not df[(df["model"] == "Fusion") & (df["view_combination"] == "123")].empty
    if has_12 and not has_123:
        specs.append(("Fusion 12 (no V3)", "Fusion", "12"))
    elif has_12:
        specs.append(("Fusion 12", "Fusion", "12"))
    return specs


def _select_slice(df: pd.DataFrame, s: str, model: str, combo: str, split_mode: str, cutoff: str, c: float, loss: str) -> pd.DataFrame:
    q = (
        (df["set"] == s)
        & (df["model"] == model)
        & (df["view_combination"] == combo)
        & (df["split_mode"] == split_mode)
        & np.isclose(df["c"].astype(float), c)
        & (df["loss"] == loss)
    )
    if cutoff == "random*":
        q &= df["cutoff"].astype(str).str.startswith("random_seed")
    else:
        q &= df["cutoff"].astype(str) == cutoff
    return df[q]


def build_t0(root: Path) -> pd.DataFrame | None:
    parts = []
    p1 = root / "reports/benchmark_daas/shared_splits_summary.csv"
    if p1.exists():
        d1 = pd.read_csv(p1)
        d1["group"] = d1["kind"] if "kind" in d1.columns else "shared"
        parts.append(d1[["set", "scenario", "group", "n_train", "n_val", "n_test", "p_train", "p_val", "p_test"]])
    p2 = root / "reports/benchmark_daas/fixed_eval_splits_summary.csv"
    if p2.exists():
        d2 = pd.read_csv(p2)
        d2["group"] = "fixed_eval"
        cols = ["set", "scenario", "group", "n_train", "n_val", "n_test"] + (["n_drop"] if "n_drop" in d2.columns else []) + ["p_train", "p_val", "p_test"]
        parts.append(d2[cols])
    if not parts:
        return None
    out = pd.concat(parts, ignore_index=True)
    if "n_drop" in out.columns:
        out["n_drop"] = out["n_drop"].fillna(0).astype(int)
    return out


def build_t1(root: Path) -> pd.DataFrame | None:
    p = root / "reports/benchmark_daas/eda_17months_cutoffs.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    rows = []
    for _, r in df.iterrows():
        rows.append({
            "Set": r["set"],
            "Scenario": r["scenario"],
            "T1/T2": f"{r['T1']} / {r['T2']}",
            "Split (%) Tr/Va/Te": f"{r['pct_train']:.1f}/{r['pct_val']:.1f}/{r['pct_test']:.1f}",
            "Token Overlap (ev)": f"{r['token_overlap_ev_te_in_tr']:.3f}",
            "Method Overlap (ev)": f"{r['method_overlap_ev_te_in_tr']:.3f}",
            "PSI(n_events)": f"{r['psi_events_tr_vs_te']:.3f}",
            "KS(share_erc20)": f"{r['ks_erc20_tr_vs_te']:.3f}",
        })
    return pd.DataFrame(rows)


def build_rq1_table(df: pd.DataFrame, s: str, metric: str, cutoffs: list[str], include_random: bool) -> pd.DataFrame:
    rows = []
    for label, model, combo in _model_specs(df):
        row: dict[str, object] = {"Model": label}
        n_vals = []
        for cut in cutoffs:
            sub = _select_slice(df, s, model, combo, "temporal", cut, 1.0, "pn")
            row[cut] = fmt_mean_sd(sub[metric]) if metric in sub else "—"
            if not sub.empty:
                n_vals.append(len(sub))
        if include_random:
            sub_r = _select_slice(df, s, model, combo, "random", "random*", 1.0, "pn")
            row["Random (3 splits)"] = fmt_mean_sd(sub_r[metric]) if metric in sub_r else "—"
            if not sub_r.empty:
                n_vals.append(len(sub_r))
        row["n"] = ",".join(str(x) for x in sorted(set(n_vals))) if n_vals else "0"
        rows.append(row)
    return pd.DataFrame(rows)


def build_t3(df: pd.DataFrame, s: str) -> pd.DataFrame:
    rows = []
    fus_combos = [c for c in ("123", "12") if not df[(df["set"] == s) & (df["model"] == "Fusion") & (df["view_combination"] == c)].empty]
    if not fus_combos:
        fus_combos = ["123"]
    all_cuts = [("temporal", c) for c in RQ1_TEMPORAL_CUTOFFS] + [("random", "random*")] + [("temporal", c) for c in RQ1_FIXED_EVAL_CUTOFFS]
    for combo in fus_combos:
        for sp_mode, cut in all_cuts:
            sub = _select_slice(df, s, "Fusion", combo, sp_mode, cut, 1.0, "pn")
            if sub.empty:
                continue
            val_s = pd.to_numeric(sub["val_pr_auc"], errors="coerce")
            te_s = pd.to_numeric(sub["pr_auc"], errors="coerce")
            gap = val_s - te_s
            rows.append({
                "Model": f"Fusion {combo}",
                "Scenario": "Random (3 splits)" if cut == "random*" else cut,
                "n": int(len(sub)),
                "Val PR-AUC": fmt_mean_sd(val_s),
                "Test PR-AUC": fmt_mean_sd(te_s),
                "Gap (Val - Test)": fmt_mean_sd(gap),
            })
    return pd.DataFrame(rows)


def build_t4(df: pd.DataFrame, s: str) -> pd.DataFrame:
    rows = []
    for label, model, combo in _model_specs(df):
        losses = ["pn"] if model in ("LR", "XGB") else ["pn", "nnpu"]
        for ls in losses:
            row: dict[str, object] = {"Model": label, "Loss": ls.upper()}
            for c in RQ2_RATES:
                if ls == "nnpu" and c >= 1.0:
                    row[f"c={c:.2f}"] = "—"
                    continue
                sub = _select_slice(df, s, model, combo, "temporal", "temporal_default", c, ls)
                row[f"c={c:.2f}"] = fmt_mean_sd(sub["pr_auc"])
            rows.append(row)
    return pd.DataFrame(rows)


def build_t5(df: pd.DataFrame, s: str) -> pd.DataFrame:
    rows = []
    neural = [sp for sp in _model_specs(df) if sp[0] not in ("LR", "XGB")]
    for label, model, combo in neural:
        for c in (0.5, 0.25):
            pn = _select_slice(df, s, model, combo, "temporal", "temporal_default", c, "pn")
            npu = _select_slice(df, s, model, combo, "temporal", "temporal_default", c, "nnpu")
            merged = pd.merge(
                pn[["seed", "pr_auc", "macro_f1_tval", "ece", "brier"]],
                npu[["seed", "pr_auc", "macro_f1_tval", "ece", "brier"]],
                on="seed",
                suffixes=("_pn", "_nnpu"),
            )
            if merged.empty:
                rows.append({
                    "Model": label, "c": f"{c:.2f}", "n": 0,
                    "dPR-AUC (wins)": "—", "dMacro-F1 (wins)": "—",
                    "dECE (lower=win)": "—", "dBrier (lower=win)": "—",
                })
                continue
            n = len(merged)
            d_pr = merged["pr_auc_nnpu"] - merged["pr_auc_pn"]
            d_f1 = merged["macro_f1_tval_nnpu"] - merged["macro_f1_tval_pn"]
            d_ece = merged["ece_nnpu"] - merged["ece_pn"]
            d_bri = merged["brier_nnpu"] - merged["brier_pn"]
            rows.append({
                "Model": label,
                "c": f"{c:.2f}",
                "n": n,
                "dPR-AUC (wins)": f"{fmt_mean_sd(d_pr)} ({int((d_pr > 0).sum())}/{n})",
                "dMacro-F1 (wins)": f"{fmt_mean_sd(d_f1)} ({int((d_f1 > 0).sum())}/{n})",
                "dECE (lower=win)": f"{fmt_mean_sd(d_ece)} ({int((d_ece < 0).sum())}/{n})",
                "dBrier (lower=win)": f"{fmt_mean_sd(d_bri)} ({int((d_bri < 0).sum())}/{n})",
            })
    return pd.DataFrame(rows)


def build_t6(df: pd.DataFrame, s: str) -> pd.DataFrame:
    rows = []
    for label, model, combo in _model_specs(df):
        losses = ["pn"] if model in ("LR", "XGB") else ["pn", "nnpu"]
        for ls in losses:
            for c in RQ2_RATES:
                if ls == "nnpu" and c >= 1.0:
                    continue
                sub = _select_slice(df, s, model, combo, "temporal", "temporal_default", c, ls)
                if sub.empty:
                    continue
                rows.append({
                    "Model": label,
                    "Loss": ls.upper(),
                    "c": f"{c:.2f}",
                    "n": int(len(sub)),
                    "ECE": fmt_mean_sd(sub["ece"]),
                    "Brier": fmt_mean_sd(sub["brier"]),
                })
    return pd.DataFrame(rows)


def build_t7(df: pd.DataFrame, s: str) -> pd.DataFrame:
    role_map = {"12": "drop V3", "13": "drop V2", "23": "drop V1", "123": "Full"}
    ref = _select_slice(df, s, "Fusion", "123", "temporal", "temporal_default", 1.0, "pn")[["seed", "pr_auc"]]
    rows = []
    for combo in RQ3_COMBOS:
        sub = _select_slice(df, s, "Fusion", combo, "temporal", "temporal_default", 1.0, "pn")
        if sub.empty or ref.empty:
            delta_str = "0.000" if (combo == "123" and not sub.empty) else "—"
        else:
            m = sub[["seed", "pr_auc"]].merge(ref, on="seed", suffixes=("", "_ref"))
            delta_str = "0.000" if combo == "123" else fmt_mean_sd(m["pr_auc"] - m["pr_auc_ref"])
        rows.append({
            "Combo": combo,
            "Role": role_map.get(combo, "single View" if len(combo) == 1 else ""),
            "n": int(len(sub)),
            "PR-AUC": fmt_mean_sd(sub["pr_auc"]),
            "ROC-AUC": fmt_mean_sd(sub["roc_auc"]),
            "Macro-F1 (t_val)": fmt_mean_sd(sub["macro_f1_tval"]),
            "ECE": fmt_mean_sd(sub["ece"]),
            "Delta vs 123": delta_str,
        })
    return pd.DataFrame(rows)


def _load_test_predictions_for_entry(root: Path, row: pd.Series) -> pd.DataFrame | None:
    p = root / str(row["path"])
    if not p.exists():
        return None
    if p.suffix == ".parquet":
        df = pd.read_parquet(p)
        sub = df[
            (df["split"] == "test")
            & (df["view_combination"].astype(str).str.replace(r"\.0$", "", regex=True) == str(row["view_combination"]))
            & (df["cutoff"].astype(str) == str(row["cutoff"]))
            & np.isclose(df["c"].astype(float), float(row["c"]))
            & (df["seed"].astype(int) == int(row["seed"]))
            & (df["loss"].astype(str) == str(row["loss"]))
        ].copy()
        if sub.empty:
            return None
        z = sub["score"].to_numpy(dtype=float)
        sub["prob"] = 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))
        return sub[["sample_id", "y_true", "prob"]]
    df = pd.read_csv(p)
    sub = df[
        (df["split"] == "test")
        & np.isclose(df["c"].astype(float), float(row["c"]))
        & (df["seed"].astype(int) == int(row["seed"]))
        & (df["loss"].astype(str) == str(row["loss"]))
    ].copy()
    if sub.empty:
        return None
    if "prob" not in sub.columns:
        if "score_prob" in sub.columns:
            sub["prob"] = sub["score_prob"].astype(float)
        elif "score" in sub.columns:
            z = sub["score"].to_numpy(dtype=float)
            sub["prob"] = 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))
    return sub[["sample_id", "y_true", "prob"]]


def _neighbor_bin(n: float) -> str:
    if n <= 0:
        return "0"
    if n <= 2:
        return "1-2"
    if n <= 10:
        return "3-10"
    return ">10"


def build_t8(root: Path, preds_idx: pd.DataFrame, s: str) -> tuple[pd.DataFrame, list[str]]:
    notes: list[str] = []
    ev_path = root / f"data/processed/pu_masks/set_{s}/eval_labels.csv"
    if preds_idx.empty or not ev_path.exists():
        notes.append(f"T8 skipped: missing predictions_index or {ev_path}")
        return pd.DataFrame(), notes

    ev = pd.read_csv(ev_path, dtype={"sample_id": str})[["sample_id", "age_bucket"]].drop_duplicates("sample_id")
    v3_idx_path = root / f"data/processed/view3/B_k64/set_{s}/view3_index.csv"
    if v3_idx_path.exists():
        v3i = pd.read_csv(v3_idx_path, dtype={"sample_id": str})[["sample_id", "n_neighbors"]].drop_duplicates("sample_id")
        v3i["neighbor_bin"] = v3i["n_neighbors"].map(_neighbor_bin)
        ev = ev.merge(v3i[["sample_id", "neighbor_bin"]], on="sample_id", how="left")
    else:
        notes.append(f"T8: missing {v3_idx_path.relative_to(root).as_posix()} -> neighbor_bin omitted")

    sub_idx = preds_idx[
        (preds_idx["set"] == s)
        & (preds_idx["cutoff"] == "temporal_default")
        & np.isclose(preds_idx["c"].astype(float), 1.0)
        & (preds_idx["loss"] == "pn")
    ]
    if sub_idx.empty:
        return pd.DataFrame(), notes

    rows = []
    group_cols = ["age_bucket"] + (["neighbor_bin"] if "neighbor_bin" in ev.columns else [])
    for (model, combo), grp in sub_idx.groupby(["model", "view_combination"]):
        label = f"Fusion {combo}" if model == "Fusion" else model
        per_seed = []
        for _, r in grp.iterrows():
            pr = _load_test_predictions_for_entry(root, r)
            if pr is None or pr.empty:
                continue
            pr["sample_id"] = pr["sample_id"].astype(str)
            m = pr.merge(ev, on="sample_id", how="left")
            for gcol in group_cols:
                for gval, xg in m.groupby(gcol, dropna=True):
                    per_seed.append({
                        "seed": int(r["seed"]),
                        "group_type": gcol,
                        "group": str(gval),
                        "n_test": int(len(xg)),
                        "n_pos": int(xg["y_true"].sum()),
                        "pr_auc": average_precision(xg["y_true"].to_numpy(), xg["prob"].to_numpy()),
                    })
        if not per_seed:
            continue
        ps = pd.DataFrame(per_seed)
        for (gt, gv), x in ps.groupby(["group_type", "group"]):
            rows.append({
                "Model": label,
                "Subgroup Type": gt,
                "Subgroup": gv,
                "n_test": int(x["n_test"].iloc[0]),
                "n_pos": int(x["n_pos"].iloc[0]),
                "n_seeds": int(len(x)),
                "PR-AUC": fmt_mean_sd(x["pr_auc"]),
            })
    return pd.DataFrame(rows), notes


def bootstrap_pr_auc(root: Path, preds_idx: pd.DataFrame, s: str, n_boot: int, seed: int = 42) -> pd.DataFrame:
    if preds_idx.empty or n_boot <= 0:
        return pd.DataFrame()
    sub = preds_idx[
        (preds_idx["set"] == s)
        & np.isclose(preds_idx["c"].astype(float), 1.0)
        & (preds_idx["loss"] == "pn")
        & (preds_idx["cutoff"].isin(RQ1_TEMPORAL_CUTOFFS))
    ]
    if sub.empty:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    rows = []
    for (model, combo, cut), grp in sub.groupby(["model", "view_combination", "cutoff"]):
        label = f"Fusion {combo}" if model == "Fusion" else model
        for _, r in grp.iterrows():
            pr = _load_test_predictions_for_entry(root, r)
            if pr is None or pr.empty:
                continue
            y = pr["y_true"].to_numpy(dtype=int)
            p = pr["prob"].to_numpy(dtype=float)
            point = average_precision(y, p)
            n = len(y)
            boots = []
            for _ in range(n_boot):
                idx = rng.integers(0, n, size=n)
                boots.append(average_precision(y[idx], p[idx]))
            lo, hi = np.nanpercentile(boots, [2.5, 97.5])
            rows.append({
                "Model": label,
                "Cutoff": cut,
                "Seed": int(r["seed"]),
                "PR-AUC": f"{point:.3f}",
                "CI_95": f"[{lo:.3f}, {hi:.3f}]",
                "n_boot": n_boot,
            })
    return pd.DataFrame(rows)


def run_tables(
    root: Path,
    master: pd.DataFrame,
    preds_idx: pd.DataFrame,
    set_name: str,
    out_dir: Path,
    bootstrap: int = 0,
) -> list[str]:
    df = filter_primary(master)
    if not preds_idx.empty and "view_combination" in preds_idx.columns:
        preds_idx = preds_idx.copy()
        preds_idx["view_combination"] = preds_idx["view_combination"].astype(str).str.replace(r"\.0$", "", regex=True)
    created: list[str] = []
    base_note = (
        f"n = {bootstrap} bootstrap (95% CI, seed=42)"
        if bootstrap > 0
        else "n = 3 seed (voi LR/XGB temporal: n = 1), chua kiem dinh thong ke"
    )

    t0 = build_t0(root)
    if t0 is not None and not t0.empty:
        created.extend(export_table(t0, out_dir, "T0_dataset_stats", "T0: Thong ke tap du lieu A/B/C", "Nguon: shared_splits_summary.csv"))

    t1 = build_t1(root)
    if t1 is not None and not t1.empty:
        created.extend(export_table(t1, out_dir, "T1_eda_cutoffs", "T1: Thong ke EDA 4 kich ban temporal", "Nguon: eda_17months_cutoffs.csv"))

    t2 = build_rq1_table(df, set_name, "pr_auc", RQ1_TEMPORAL_CUTOFFS, include_random=True)
    created.extend(export_table(t2, out_dir, f"T2_rq1_pr_auc_set_{set_name}", f"T2: RQ1 PR-AUC (Set {set_name})", base_note))

    t2_fe = build_rq1_table(df, set_name, "pr_auc", RQ1_FIXED_EVAL_CUTOFFS, include_random=False)
    if (t2_fe["n"] != "0").any():
        created.extend(export_table(t2_fe, out_dir, f"T2_fixed_eval_pr_auc_set_{set_name}", f"T2-FE: RQ1 fixed_eval PR-AUC (Set {set_name})", base_note))

    t2b = build_rq1_table(df, set_name, "macro_f1_tval", RQ1_TEMPORAL_CUTOFFS, include_random=True)
    created.extend(export_table(t2b, out_dir, f"T2b_rq1_macro_f1_set_{set_name}", f"T2b: RQ1 Macro-F1 t_val (Set {set_name})", base_note))

    for other in ("B", "C"):
        if not df[df["set"] == other].empty:
            to = build_rq1_table(df, other, "pr_auc", RQ1_TEMPORAL_CUTOFFS, include_random=True)
            created.extend(export_table(to, out_dir, f"T2b_rq1_pr_auc_set_{other}", f"T2b: RQ1 PR-AUC (Set {other})", base_note))

    t3 = build_t3(df, set_name)
    if not t3.empty:
        created.extend(export_table(t3, out_dir, f"T3_rq1_val_test_gap_set_{set_name}", f"T3: Val vs Test PR-AUC Fusion (Set {set_name})", base_note))

    t4 = build_t4(df, set_name)
    created.extend(export_table(t4, out_dir, f"T4_rq2_pr_auc_set_{set_name}", f"T4: RQ2 PR-AUC theo c va loss (Set {set_name})", base_note))
    if not df[df["set"] == "B"].empty:
        t4b = build_t4(df, "B")
        created.extend(export_table(t4b, out_dir, "T4_rq2_pr_auc_set_B", "T4: RQ2 PR-AUC theo c va loss (Set B)", base_note))

    t5 = build_t5(df, set_name)
    created.extend(export_table(t5, out_dir, f"T5_rq2_nnpu_vs_pn_paired_set_{set_name}", f"T5: Chenh lech ghep cap nnPU - PN (Set {set_name})", base_note))

    t6 = build_t6(df, set_name)
    if not t6.empty:
        created.extend(export_table(t6, out_dir, f"T6_rq2_calibration_set_{set_name}", f"T6: Hieu chuan ECE va Brier (Set {set_name})", base_note))

    t7 = build_t7(df, set_name)
    created.extend(export_table(t7, out_dir, f"T7_rq3_ablation_set_{set_name}", f"T7: RQ3 Ablation 7 to hop (Set {set_name})", base_note))

    t8, t8_notes = build_t8(root, preds_idx, set_name)
    for msg in t8_notes:
        print(f"[tables WARN] {msg}")
    if not t8.empty:
        created.extend(export_table(t8, out_dir, f"T8_subgroup_pr_auc_set_{set_name}", f"T8: PR-AUC theo nhom (Set {set_name})", base_note))

    if bootstrap > 0:
        bci = bootstrap_pr_auc(root, preds_idx, set_name, bootstrap)
        if not bci.empty:
            created.extend(export_table(bci, out_dir, f"T2_bootstrap_ci_set_{set_name}", f"T2-CI: Bootstrap 95% PR-AUC (Set {set_name})", base_note))
    return created


# ===================================================================== Bang 0-6 theo ke hoach
from src.analysis.experiment_plan import (  # noqa: E402
    COMBO_LABELS,
    COMBO_ROLES,
    MIN_P_SUBGROUP,
    SINGLE_COMBOS,
    SUBGROUPS,
    WINDOWS,
    build_t0_data_sizes,
)
from src.fusion.evaluator import roc_auc as _roc_auc  # noqa: E402

DASH = "—"
RQ_MODELS = ("1", "2", "3", "123")


def _fmt(vals, digits: int = 3, signed: bool = False) -> str:
    arr = pd.to_numeric(pd.Series(list(vals)), errors="coerce").dropna().to_numpy(dtype=float)
    if len(arr) == 0:
        return DASH
    f = f"{{:{'+' if signed else ''}.{digits}f}}"
    if len(arr) == 1:
        return f.format(arr[0])
    return f"{f.format(arr.mean())} ± {arr.std(ddof=1):.{digits}f}"


def plan_rows(runs: pd.DataFrame, set_name: str, window: str, combo: str, loss: str, c: float) -> pd.DataFrame:
    """Cac lan chay dung giao thuc cua 1 o (moi seed / moi lan chia 1 dong)."""
    if runs is None or runs.empty:
        return pd.DataFrame()
    m = runs[runs["in_plan"].astype(bool)] if "in_plan" in runs.columns else runs
    q = ((m["set"] == set_name) & (m["window"] == window) & (m["view_combination"] == combo)
         & (m["loss"] == loss) & np.isclose(m["c"].astype(float), c))
    return m[q]


def _by_seed(df: pd.DataFrame, metric: str) -> pd.Series:
    """Gia tri theo seed (Random: trung binh qua 3 lan chia cho cung seed)."""
    if df.empty or metric not in df.columns:
        return pd.Series(dtype=float)
    return pd.to_numeric(df[metric], errors="coerce").groupby(df["seed"].astype(int)).mean().dropna()


def paired_diff(a: pd.DataFrame, b: pd.DataFrame, metric: str = "pr_auc") -> pd.Series:
    """a - b ghep cap theo seed (cung seed o ca hai)."""
    sa, sb = _by_seed(a, metric), _by_seed(b, metric)
    common = sa.index.intersection(sb.index)
    return (sa[common] - sb[common]).sort_index()


def wins_str(diff: pd.Series) -> str:
    """'(x/n)': so seed nnPU thang PN (chenh lech > 0) tren n seed ghep cap."""
    return f"({int((diff > 0).sum())}/{len(diff)})" if len(diff) else ""


def build_plan_t1(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cmb in RQ_MODELS:
        r = {"Mô hình": COMBO_LABELS[cmb]}
        cells = {w: plan_rows(runs, "A", w, cmb, "pn", 1.0) for w in ("Random",) + WINDOWS}
        for w, d in cells.items():
            r[w] = _fmt(d["pr_auc"]) if not d.empty else DASH
        r["Δ_random"] = _fmt(paired_diff(cells["10m_full"], cells["Random"]), signed=True)
        r["Δ_decay"] = _fmt(paired_diff(cells["4m_recent"], cells["4m_early"]), signed=True)
        rows.append(r)
    return pd.DataFrame(rows, columns=["Mô hình", "Random", *WINDOWS, "Δ_random", "Δ_decay"])


def build_plan_t2(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, s, w in [("A — Random (mốc)", "A", "Random"), ("A", "A", "10m_full"), ("B", "B", "10m_full"),
                        ("C", "C", "10m_full")]:
        d = plan_rows(runs, s, w, "123", "pn", 1.0)
        get = (lambda col: d[col] if col in d.columns else []) if not d.empty else (lambda col: [])
        gap = (pd.to_numeric(d["pr_auc"]) - pd.to_numeric(d["val_pr_auc"])) if (not d.empty and "val_pr_auc" in d) else []
        rows.append({"Bộ": label, "PR-AUC (Val)": _fmt(get("val_pr_auc")), "PR-AUC (Test)": _fmt(get("pr_auc")),
                     "Δ (Test − Val)": _fmt(gap, signed=True), "Macro-F1 (t_val)": _fmt(get("macro_f1_tval")),
                     "Recall_P (t_val)": _fmt(get("recall_p_tval")), "ECE ↓": _fmt(get("ece"))})
    return pd.DataFrame(rows)


def build_plan_t3(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cmb in RQ_MODELS:
        pn1 = plan_rows(runs, "A", "10m_full", cmb, "pn", 1.0)
        r = {"Mô hình": COMBO_LABELS[cmb], "c = 1.0": _fmt(pn1["pr_auc"]) if not pn1.empty else DASH}
        for c in (0.5, 0.25):
            pn = plan_rows(runs, "A", "10m_full", cmb, "pn", c)
            nn = plan_rows(runs, "A", "10m_full", cmb, "nnpu", c)
            r[f"c = {c} PN / nnPU"] = (f"{_fmt(pn['pr_auc']) if not pn.empty else DASH} / "
                                      f"{_fmt(nn['pr_auc']) if not nn.empty else DASH}")
        pn25 = plan_rows(runs, "A", "10m_full", cmb, "pn", 0.25)
        nn25 = plan_rows(runs, "A", "10m_full", cmb, "nnpu", 0.25)
        r["Tụt PN (0.25 − 1.0)"] = _fmt(paired_diff(pn25, pn1), signed=True)
        d = paired_diff(nn25, pn25)
        r["Δ (nnPU − PN) @ 0.25"] = f"{_fmt(d, signed=True)} {wins_str(d)}".strip() if len(d) else DASH
        rows.append(r)
    return pd.DataFrame(rows, columns=["Mô hình", "c = 1.0", "c = 0.5 PN / nnPU", "c = 0.25 PN / nnPU",
                                       "Tụt PN (0.25 − 1.0)", "Δ (nnPU − PN) @ 0.25"])


def build_plan_t4(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s in ("A", "B"):
        for cfg, loss, c in [("c = 1.0 · PN", "pn", 1.0), ("c = 0.25 · PN", "pn", 0.25), ("c = 0.25 · nnPU", "nnpu", 0.25)]:
            d = plan_rows(runs, s, "10m_full", "123", loss, c)
            g = (lambda col: d[col]) if not d.empty else (lambda col: [])
            rows.append({"Bộ": s, "Cấu hình": cfg, "PR-AUC": _fmt(g("pr_auc")), "Recall_P": _fmt(g("recall_p_tval")),
                         "Precision_P": _fmt(g("precision_p_tval")), "ECE ↓": _fmt(g("ece"))})
    return pd.DataFrame(rows)


def build_plan_t5(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    full = {s: plan_rows(runs, s, "10m_full", "123", "pn", 1.0) for s in ("A", "B")}
    for cmb in ("1", "2", "3", "12", "13", "23", "123"):
        r = {"Tổ hợp": cmb, "Vai trò": COMBO_ROLES[cmb]}
        for s in ("A", "B"):
            d = plan_rows(runs, s, "10m_full", cmb, "pn", 1.0)
            r[f"{s}: PR-AUC"] = _fmt(d["pr_auc"]) if not d.empty else DASH
            if cmb == "123":
                r[f"{s}: Δ vs 123"] = "0.000" if not d.empty else DASH
            else:
                r[f"{s}: Δ vs 123"] = _fmt(paired_diff(d, full[s]), signed=True)
        nn = plan_rows(runs, "A", "10m_full", cmb, "nnpu", 0.25)
        r["A (c=0.25, nnPU): PR-AUC"] = _fmt(nn["pr_auc"]) if not nn.empty else DASH
        rows.append(r)
    return pd.DataFrame(rows, columns=["Tổ hợp", "Vai trò", "A: PR-AUC", "A: Δ vs 123", "B: PR-AUC", "B: Δ vs 123",
                                       "A (c=0.25, nnPU): PR-AUC"])


def resolve_preds_root(report_root: Path, preds_root=None) -> Path:
    """Thu muc du doan: --preds-root, hoac <root>/fusion neu co preds/*.parquet, hoac data/processed/fusion."""
    if preds_root:
        return Path(preds_root)
    cand = Path(report_root) / "fusion"
    if cand.exists() and any(cand.glob("set_*/*/preds/*.parquet")):
        return cand
    return ROOT / "data/processed/fusion"


def load_run_preds(preds_root: Path, row) -> pd.DataFrame | None:
    """Doc file du doan cua 1 dong ket qua (cot preds_file)."""
    pf = str(row.get("preds_file", "") or "")
    if not pf or pf == "nan":
        return None
    p = Path(preds_root) / f"set_{row['set']}" / str(row["cutoff"]) / "preds" / pf
    return pd.read_parquet(p) if p.exists() else None


def load_sample_meta(report_root: Path, set_name: str, data_root: Path | None = None) -> pd.DataFrame | None:
    p = Path(report_root) / "results" / f"sample_meta_{set_name}.csv"
    if p.exists():
        return pd.read_csv(p, dtype={"sample_id": str})
    if data_root is not None:
        from src.analysis.experiment_plan import build_sample_meta  # noqa: E402
        try:
            return build_sample_meta(set_name, data_root)
        except Exception:  # noqa: BLE001
            return None
    return None


def compute_subgroup_ap(runs: pd.DataFrame, preds_root: Path, meta: pd.DataFrame | None,
                        set_name: str = "A", window: str = "10m_full") -> tuple[dict, dict]:
    """PR-AUC tren Test theo nhom vi (SUBGROUPS) cho 4 mo hinh: ap[nhom][combo][seed], sizes[nhom] = (so P, n)."""
    ap: dict = {g: {c: {} for c in RQ_MODELS} for g in SUBGROUPS}
    sizes: dict = {}
    if meta is None:
        return ap, sizes
    meta = meta.set_index("sample_id")
    for cmb in RQ_MODELS:
        d = plan_rows(runs, set_name, window, cmb, "pn", 1.0)
        for _, row in d.iterrows():
            pr = load_run_preds(preds_root, row)
            if pr is None:
                continue
            te = pr[pr["split"] == "test"].join(meta[["v2_len", "v3_n_neighbors"]], on="sample_id")
            for g, (col, fn) in SUBGROUPS.items():
                sub = te[fn(te[col].astype(float))]
                sizes[g] = (int(sub["y_true"].sum()), int(len(sub)))
                ap[g][cmb][int(row["seed"])] = average_precision(sub["y_true"].to_numpy(), sub["prob"].to_numpy())
    return ap, sizes


def build_plan_t6(runs: pd.DataFrame, preds_root: Path, meta: pd.DataFrame | None) -> pd.DataFrame:
    cols = ["Nhóm ví", "Số P / n", "View 1", "View 2", "View 3", "Fusion 123", "Δ (123 − tốt nhất đơn lẻ)"]
    model_cols = {"1": "View 1", "2": "View 2", "3": "View 3", "123": "Fusion 123"}
    ap, sizes = compute_subgroup_ap(runs, preds_root, meta)
    rows = []
    for g in SUBGROUPS:
        r = {"Nhóm ví": g}
        if g in sizes:
            n_p, n = sizes[g]
            r["Số P / n"] = f"{n_p} / {n}" + (" (ít mẫu)" if n_p < MIN_P_SUBGROUP else "")
        else:
            r["Số P / n"] = DASH
        for cmb, name in model_cols.items():
            r[name] = _fmt(list(ap[g][cmb].values()))
        singles = {c: pd.Series(ap[g][c]) for c in SINGLE_COMBOS if ap[g][c]}
        full = pd.Series(ap[g]["123"])
        if singles and len(full):
            best = max(singles, key=lambda c: singles[c].mean())       # goc nhin don le tot nhat (theo trung binh)
            common = full.index.intersection(singles[best].index)
            r["Δ (123 − tốt nhất đơn lẻ)"] = _fmt(full[common] - singles[best][common], signed=True) if len(common) else DASH
        else:
            r["Δ (123 − tốt nhất đơn lẻ)"] = DASH
        rows.append(r)
    return pd.DataFrame(rows, columns=cols)


def bootstrap_ci(preds: pd.DataFrame, metric="pr_auc", n: int = 1000, by: str = "group_id",
                 preds_b: pd.DataFrame | None = None, seed: int = 0, level: float = 0.95) -> dict:
    """
    KTC bootstrap (lay mau lai THEO NHOM `by`, vd group_id) cho metric tren preds (cot y_true, prob, `by`).
    preds_b != None -> KTC cua chenh lech metric(preds) - metric(preds_b), ghep theo sample_id va dung CUNG
    chi so mau cho ca hai mo hinh. Tra ve {estimate, lo, hi, n_boot, n_groups}.
    """
    fn = {"pr_auc": average_precision, "roc_auc": _roc_auc}.get(metric, metric) if isinstance(metric, str) else metric
    a = preds.reset_index(drop=True)
    if by not in a.columns:
        raise KeyError(f"preds thieu cot {by} (ghep tu sample_meta)")
    if preds_b is not None:
        b = preds_b[["sample_id", "y_true", "prob"]].rename(columns={"y_true": "y_b", "prob": "prob_b"})
        a = a.merge(b, on="sample_id", how="inner", validate="one_to_one")
        if not (a["y_true"].to_numpy() == a["y_b"].to_numpy()).all():
            raise ValueError("y_true cua hai mo hinh khong khop")
    y = a["y_true"].to_numpy(dtype=int)
    pa = a["prob"].to_numpy(dtype=float)
    pb = a["prob_b"].to_numpy(dtype=float) if preds_b is not None else None

    def stat(idx):
        v = fn(y[idx], pa[idx])
        return v - fn(y[idx], pb[idx]) if pb is not None else v

    codes, uniq = pd.factorize(a[by])
    members = [np.flatnonzero(codes == k) for k in range(len(uniq))]
    rng = np.random.default_rng(seed)
    vals = np.empty(n)
    for i in range(n):
        pick = rng.integers(0, len(members), len(members))
        vals[i] = stat(np.concatenate([members[k] for k in pick]))
    vals = vals[np.isfinite(vals)]
    q = (1 - level) / 2
    return {"estimate": float(stat(np.arange(len(y)))), "lo": float(np.quantile(vals, q)),
            "hi": float(np.quantile(vals, 1 - q)), "n_boot": int(len(vals)), "n_groups": int(len(uniq))}


PLAN_TABLES = [
    ("T0_data_sizes", "Bảng 0 — Quy mô dữ liệu (Tổng / P)", "Val và Test cố định cho mọi cửa sổ; Random cùng kích thước 10m_full."),
    ("T1_rq1_pr_auc_windows", "Bảng 1 — PR-AUC theo cách chia và cửa sổ huấn luyện (Bộ A, c = 1.0, PN-count)",
     "Δ_random = 10m_full − Random; Δ_decay = 4m_recent − 4m_early (ghép cặp theo seed; Random = trung bình 3 lần chia cùng seed)."),
    ("T2_rq1_fusion_threshold_sets", "Bảng 2 — Fusion 123 tại ngưỡng thực tế và qua 3 bộ (10m_full, c = 1.0, PN-count)",
     "t_val = ngưỡng Macro-F1 tốt nhất trên Val; ECE 10 bins trên xác suất thô."),
    ("T3_rq2_pn_vs_nnpu", "Bảng 3 — PR-AUC của PN-count và nnPU theo tỉ lệ giữ nhãn (Bộ A, 10m_full)",
     "Ở c = 1.0, nnPU trùng PN (π_U = 0). (x/n) là số seed nnPU thắng PN (ghép cặp cùng seed)."),
    ("T4_rq2_decision_calibration", "Bảng 4 — Ảnh hưởng lên quyết định và xác suất của Fusion 123 (10m_full, Bộ A và B)",
     "Recall_P, Precision_P tại t_val; ECE 10 bins trên xác suất thô."),
    ("T5_rq3_ablation", "Bảng 5 — Ablation 7 tổ hợp (10m_full)",
     "Cột A và B tính ở c = 1.0, PN-count; Δ vs 123 ghép cặp theo seed."),
    ("T6_rq3_subgroups", "Bảng 6 — PR-AUC theo nhóm ví trên Test (Bộ A, 10m_full, c = 1.0, PN-count)",
     f"Chỉ so các mô hình trong cùng một dòng. Nhóm có dưới {MIN_P_SUBGROUP} ví P được đánh dấu \"ít mẫu\". "
     "Tốt nhất đơn lẻ = góc nhìn đơn lẻ có PR-AUC trung bình cao nhất trong nhóm."),
]


def run_plan_tables(report_root: Path, data_root: Path = ROOT, preds_root=None, out_dir=None,
                    runs: pd.DataFrame | None = None) -> list[str]:
    from src.analysis.collect_results import load_plan_runs  # noqa: E402
    report_root = Path(report_root)
    out_dir = Path(out_dir) if out_dir else report_root / "results" / "tables"
    runs = load_plan_runs(report_root) if runs is None else runs
    preds_root = resolve_preds_root(report_root, preds_root)
    tables = {
        "T0_data_sizes": build_t0_data_sizes(data_root),
        "T1_rq1_pr_auc_windows": build_plan_t1(runs),
        "T2_rq1_fusion_threshold_sets": build_plan_t2(runs),
        "T3_rq2_pn_vs_nnpu": build_plan_t3(runs),
        "T4_rq2_decision_calibration": build_plan_t4(runs),
        "T5_rq3_ablation": build_plan_t5(runs),
        "T6_rq3_subgroups": build_plan_t6(runs, preds_root, load_sample_meta(report_root, "A", data_root)),
    }
    created = []
    for name, caption, note in PLAN_TABLES:
        created.extend(export_table(tables[name], out_dir, name, caption, note))
    return created


def main(argv=None) -> int:
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None, help="thu muc bao cao (mac dinh reports/); voi --legacy: thu muc repo")
    ap.add_argument("--data-root", default=str(ROOT), help="thu muc goc chua data/processed (Bang 0, sample_meta)")
    ap.add_argument("--preds-root", default=None, help="thu muc du doan <set_X>/<cutoff>/preds")
    ap.add_argument("--out-dir", default=None, help="Mac dinh <root>/results/tables")
    ap.add_argument("--legacy", action="store_true", help="bang cu T0-T8 tu master_runs.csv")
    ap.add_argument("--set", default="A", choices=["A", "B", "C"])
    ap.add_argument("--master", default=None, help="(legacy) Duong dan master_runs.csv")
    ap.add_argument("--preds-index", default=None, help="(legacy) Duong dan predictions_index.csv")
    ap.add_argument("--bootstrap", type=int, default=0, help="(legacy) So mau bootstrap CI (vd 1000)")
    a = ap.parse_args(argv)

    if not a.legacy:
        root = Path(a.root).resolve() if a.root else ROOT / "reports"
        out_dir = Path(a.out_dir) if a.out_dir else root / "results" / "tables"
        created = run_plan_tables(root, Path(a.data_root), a.preds_root, out_dir)
        print(f"[tables] Da tao {len(created)} file ({len(created) // 3} bang) -> {out_dir.as_posix()}")
        for n in created:
            if n.endswith(".csv"):
                print(f"  {n}")
        return 0

    root = Path(a.root).resolve() if a.root else ROOT
    master_p = Path(a.master) if a.master else (root / "reports/results/master_runs.csv")
    pidx_p = Path(a.preds_index) if a.preds_index else (root / "reports/results/predictions_index.csv")
    out_dir = Path(a.out_dir) if a.out_dir else (root / "reports/results/tables")

    master = pd.read_csv(master_p, dtype={"view_combination": str}) if master_p.exists() else pd.DataFrame()
    preds_idx = pd.read_csv(pidx_p, dtype={"view_combination": str}) if pidx_p.exists() else pd.DataFrame()
    created = run_tables(root, master, preds_idx, a.set, out_dir, bootstrap=a.bootstrap)
    print(f"[tables] Da tao {len(created)} file ({len(created) // 3} bang) -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
