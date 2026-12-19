#!/usr/bin/env python3
"""
Bieu do F1-F8 theo docs/KE_HOACH_BANG_KET_QUA_RQ1_RQ3.md -> <root>/results/figures/F{1..8}_*.png (200 dpi) + .pdf.
  python -m src.analysis.make_figures --root reports/_smoke
Thieu du lieu -> bo qua chuoi / hinh, ghi ly do vao MISSING.txt, khong ve so gia.

--legacy: bieu do cu EDA (E1-E6) va R1-1..R3-5 tu master_runs.csv (--root = thu muc repo).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis import RQ1_TEMPORAL_CUTOFFS, RQ2_RATES, RQ3_COMBOS  # noqa: E402
from src.analysis.make_tables import _load_test_predictions_for_entry, _neighbor_bin, average_precision, filter_primary  # noqa: E402
from src.analysis.style import (  # noqa: E402
    LABEL_COLORS,
    LOSS_COLORS,
    LOSS_MARKERS,
    MODEL_COLORS,
    MODEL_MARKERS,
    SET_COLORS,
    SET_MARKERS,
    VLINE_T1,
    VLINE_T2,
    apply_style,
    save_figure,
    tr,
)

KEY_MONTH_MARKS = [("2023-10", VLINE_T1), ("2024-01", VLINE_T1), ("2024-04", VLINE_T2)]


def _draw_month_marks(ax, months: list[str]) -> None:
    for m, kw in KEY_MONTH_MARKS:
        if m in months:
            ax.axvline(months.index(m), **kw)


def _stats(vals) -> tuple[float, float, int]:
    arr = pd.to_numeric(pd.Series(list(vals)), errors="coerce").dropna().to_numpy(dtype=float)
    if len(arr) == 0:
        return np.nan, 0.0, 0
    return float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, len(arr)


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


# ------------------------------------------------------------------ EDA (E1-E6)
def plot_eda(root: Path, set_name: str, out_dir: Path, lang: str, created: list[str], missing: list[str]) -> None:
    eda_dir = out_dir / "eda"
    m_path = root / "reports/benchmark_daas/eda_17months_monthly.csv"
    c_path = root / "reports/benchmark_daas/eda_17months_cutoffs.csv"

    # E1, E2, E3
    if not m_path.exists():
        missing.extend(["E1..E3 skipped: missing reports/benchmark_daas/eda_17months_monthly.csv"])
    else:
        mdf = pd.read_csv(m_path)
        sub = mdf[mdf["set"] == set_name].sort_values("month").reset_index(drop=True)
        if sub.empty:
            missing.append(f"E1..E3 skipped: no rows for Set {set_name} in eda_17months_monthly.csv")
        else:
            months = sub["month"].astype(str).tolist()
            x = np.arange(len(months))

            # E1: Stacked P/BE + separate panel P rate (no dual y-axis)
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.2, 5.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})
            ax1.bar(x, sub["n_be"], color=LABEL_COLORS["BE"], label="BE")
            ax1.bar(x, sub["n_p"], bottom=sub["n_be"], color=LABEL_COLORS["P"], label="P")
            ax1.set_ylabel(tr(lang, "accounts"))
            ax1.set_title(f"E1: Monthly Account Volume & Phishing Ratio (Set {set_name})")
            ax1.legend(loc="upper left", frameon=False)
            _draw_month_marks(ax1, months)

            ax2.plot(x, sub["p_rate"] * 100.0, color=LABEL_COLORS["P"], marker="o", markersize=4, linewidth=1.6)
            ax2.set_ylabel(tr(lang, "p_rate"))
            ax2.set_xlabel(tr(lang, "month"))
            ax2.set_xticks(x[::2])
            ax2.set_xticklabels(months[::2], rotation=35, ha="right")
            _draw_month_marks(ax2, months)
            fig.tight_layout()
            created.extend(save_figure(fig, eda_dir / "E1_monthly_volume"))

            # E2: Method & token overlap (2 panels)
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.8), sharey=True)
            for ax, col_ev, col_voc, title in [
                (ax1, "method_overlap_ev", "method_overlap_vocab", "method_id"),
                (ax2, "token_overlap_ev", "token_overlap_vocab", "token_address"),
            ]:
                ax.plot(x, sub[col_ev], color="#257de0", marker="o", markersize=4, label="By events")
                ax.plot(x, sub[col_voc], color="#f47230", marker="s", linestyle="--", markersize=4, label="By vocab")
                _draw_month_marks(ax, months)
                ax.set_title(f"{title} overlap")
                ax.set_xlabel(tr(lang, "month"))
                ax.set_xticks(x[::3])
                ax.set_xticklabels(months[::3], rotation=35, ha="right")
                ax.legend(frameon=False, loc="lower right")
            ax1.set_ylabel(tr(lang, "overlap"))
            fig.suptitle(f"E2: Historical Feature Overlap Across 17 Months (Set {set_name})")
            fig.tight_layout()
            created.extend(save_figure(fig, eda_dir / "E2_feature_overlap"))

            # E3: KS(share_erc20) & PSI(n_events) in 2 panels (no dual y-axis)
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.8))
            ax1.plot(x, sub["ks_share_erc20"], color="#6a4ce2", marker="o", markersize=4, linewidth=1.6)
            ax1.set_title("KS(share_erc20)")
            ax1.set_ylabel("KS statistic")
            ax2.plot(x, sub["psi_n_events"], color="#f47230", marker="s", markersize=4, linewidth=1.6)
            ax2.axhline(0.1, color="#888888", linestyle=":", linewidth=1.0, label="PSI = 0.1")
            ax2.set_title("PSI(n_events)")
            ax2.set_ylabel("PSI")
            ax2.legend(frameon=False)
            for ax in (ax1, ax2):
                _draw_month_marks(ax, months)
                ax.set_xlabel(tr(lang, "month"))
                ax.set_xticks(x[::3])
                ax.set_xticklabels(months[::3], rotation=35, ha="right")
            fig.suptitle(f"E3: Monthly Behavioral Distribution Shift vs Early Baseline (Set {set_name})")
            fig.tight_layout()
            created.extend(save_figure(fig, eda_dir / "E3_monthly_drift"))

    # E4 & E5
    if not c_path.exists():
        missing.extend(["E4 skipped: missing eda_17months_cutoffs.csv", "E5 skipped: missing eda_17months_cutoffs.csv"])
    else:
        cdf = pd.read_csv(c_path)
        all_months = sorted(pd.read_csv(m_path)["month"].astype(str).unique().tolist()) if m_path.exists() else [
            f"2023-{m:02d}" for m in range(3, 13)
        ] + [f"2024-{m:02d}" for m in range(1, 8)]
        m_idx = {m: i for i, m in enumerate(all_months)}

        sub_c = cdf[cdf["set"] == set_name].copy()
        if sub_c.empty:
            missing.append(f"E4 skipped: no rows for Set {set_name}")
        else:
            fig, ax = plt.subplots(figsize=(9.2, 3.8))
            n_m = len(all_months)
            for row_i, (_, r) in enumerate(sub_c.iterrows()):
                t1_i = m_idx.get(str(r["T1"]), 0)
                t2_i = m_idx.get(str(r["T2"]), n_m)
                ax.barh(row_i, t1_i, left=0, color="#257de0", height=0.55, label="Train" if row_i == 0 else "")
                ax.barh(row_i, max(t2_i - t1_i, 0), left=t1_i, color="#f2a600", height=0.55, label="Val" if row_i == 0 else "")
                ax.barh(row_i, max(n_m - t2_i, 0), left=t2_i, color="#ec4647", height=0.55, label="Test" if row_i == 0 else "")
                lbl = f"{r['pct_train']:.0f}/{r['pct_val']:.0f}/{r['pct_test']:.0f}% | tok={r['token_overlap_ev_te_in_tr']:.2f}"
                ax.text(n_m + 0.2, row_i, lbl, va="center", fontsize=8.5)
            ax.set_yticks(range(len(sub_c)))
            ax.set_yticklabels(sub_c["scenario"].tolist())
            ax.set_xticks(range(0, n_m, 2))
            ax.set_xticklabels(all_months[::2], rotation=30, ha="right")
            ax.set_xlim(0, n_m + 5.5)
            ax.set_xlabel(tr(lang, "month"))
            ax.set_title(f"E4: Temporal Cutoff Windows & Token Overlap (Set {set_name})")
            ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.13), ncol=3, frameon=False)
            fig.tight_layout()
            created.extend(save_figure(fig, eda_dir / "E4_temporal_cutoffs"))

        # E5: Drift PSI & KS across 4 scenarios for Sets A, B, C
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.8))
        scens = [s for s in RQ1_TEMPORAL_CUTOFFS if s in cdf["scenario"].values]
        xs = np.arange(len(scens))
        for s in ("A", "B", "C"):
            sd = cdf[cdf["set"] == s].set_index("scenario").reindex(scens)
            if sd["psi_events_tr_vs_te"].notna().any():
                ax1.plot(xs, sd["psi_events_tr_vs_te"], color=SET_COLORS[s], marker=SET_MARKERS[s], label=f"Set {s}")
                ax2.plot(xs, sd["ks_erc20_tr_vs_te"], color=SET_COLORS[s], marker=SET_MARKERS[s], label=f"Set {s}")
        ax1.axhline(0.1, color="#888888", linestyle=":", linewidth=1.0)
        ax1.set_title("Train vs Test PSI(n_events)")
        ax1.set_ylabel("PSI")
        ax2.set_title("Train vs Test KS(share_erc20)")
        ax2.set_ylabel("KS statistic")
        for ax in (ax1, ax2):
            ax.set_xticks(xs)
            ax.set_xticklabels(scens, rotation=20, ha="right")
            ax.legend(frameon=False)
        fig.suptitle("E5: Train–Test Distribution Drift Across Cutoffs (Sets A, B, C)")
        fig.tight_layout()
        created.extend(save_figure(fig, eda_dir / "E5_cutoff_drift_sets"))

    # E6: View 2 seq_len & View 3 n_neighbors distributions (log scale)
    ev_p = root / f"data/processed/pu_masks/set_{set_name}/eval_labels.csv"
    v2_cands = [
        root / f"data/processed/view2/extended_dup1/temporal_default/set_{set_name}/view2_index.csv",
        root / f"data/processed/view2/extended_dup1/set_{set_name}/view2_index.csv",
    ]
    v2_p = next((p for p in v2_cands if p.exists()), None)
    v3_p = root / f"data/processed/view3/B_k64/set_{set_name}/view3_index.csv"

    if not ev_p.exists() or (v2_p is None and not v3_p.exists()):
        missing.append(f"E6 skipped: missing eval_labels or view2/view3 index for Set {set_name}")
    else:
        ev = pd.read_csv(ev_p, dtype={"sample_id": str})[["sample_id", "y_true"]].drop_duplicates("sample_id")
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.8))
        if v2_p is not None:
            v2i = pd.read_csv(v2_p, dtype={"sample_id": str}).merge(ev, on="sample_id", how="inner")
            for lbl, yv in [("BE", 0), ("P", 1)]:
                vals = np.log10(np.maximum(v2i[v2i["y_true"] == yv]["seq_len"].to_numpy(float), 0.5))
                ax1.hist(vals, bins=25, alpha=0.55, density=True, color=LABEL_COLORS[lbl], label=lbl)
            ax1.set_title("View 2 Sequence Length (log10)")
            ax1.set_xlabel("log10(seq_len)")
            ax1.set_ylabel("Density")
            ax1.legend(frameon=False)
        else:
            ax1.text(0.5, 0.5, "View 2 index missing", ha="center", va="center")
            missing.append(f"E6 panel 1: missing view2_index.csv for Set {set_name}")

        if v3_p.exists():
            v3i = pd.read_csv(v3_p, dtype={"sample_id": str}).merge(ev, on="sample_id", how="inner")
            for lbl, yv in [("BE", 0), ("P", 1)]:
                vals = np.log10(v3i[v3i["y_true"] == yv]["n_neighbors"].to_numpy(float) + 1.0)
                ax2.hist(vals, bins=20, alpha=0.55, density=True, color=LABEL_COLORS[lbl], label=lbl)
            ax2.set_title("View 3 Neighbor Count (log10(K+1))")
            ax2.set_xlabel("log10(n_neighbors + 1)")
            ax2.set_ylabel("Density")
            ax2.legend(frameon=False)
        else:
            ax2.text(0.5, 0.5, "View 3 index missing", ha="center", va="center")
            missing.append(f"E6 panel 2: missing {v3_p.relative_to(root).as_posix()}")
        fig.suptitle(f"E6: Sequence Length & Ego-Graph Degree Distributions (Set {set_name})")
        fig.tight_layout()
        created.extend(save_figure(fig, eda_dir / "E6_view2_view3_distributions"))


# ------------------------------------------------------------------ RQ1 (R1-1..R1-5)
def plot_rq1(
    root: Path, df: pd.DataFrame, preds_idx: pd.DataFrame, set_name: str,
    out_dir: Path, lang: str, created: list[str], missing: list[str],
) -> None:
    rq1_dir = out_dir / "rq1"
    fus_combo = "123" if not _select_slice(df, set_name, "Fusion", "123", "temporal", "temporal_default", 1.0, "pn").empty else "12"
    fus_label = "Fusion 123" if fus_combo == "123" else "Fusion 12 (no V3)"
    if fus_combo != "123":
        missing.append(f"RQ1 (Set {set_name}): Fusion 123 missing; plotting Fusion 12 (no V3) where available")

    models = [("LR", "1"), ("XGB", "1"), ("MLP_V1", "1"), ("GRU_V2", "2"), ("GAT_V3", "3"), ("Fusion", fus_combo)]
    disp = {("Fusion", fus_combo): fus_label}

    # R1-1: PR-AUC across 4 temporal cutoffs + Random
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    xs_t = np.arange(len(RQ1_TEMPORAL_CUTOFFS))
    x_r = len(RQ1_TEMPORAL_CUTOFFS) + 0.6
    plotted = 0
    for model, combo in models:
        lbl = disp.get((model, combo), model)
        means, sds = [], []
        for cut in RQ1_TEMPORAL_CUTOFFS:
            sub = _select_slice(df, set_name, model, combo, "temporal", cut, 1.0, "pn")
            m, sd, n = _stats(sub["pr_auc"])
            means.append(m); sds.append(sd)
        rm, rsd, rn = _stats(_select_slice(df, set_name, model, combo, "random", "random*", 1.0, "pn")["pr_auc"])
        if np.all(np.isnan(means)) and np.isnan(rm):
            missing.append(f"R1-1: missing series {lbl} (Set {set_name})")
            continue
        plotted += 1
        lw = 2.4 if model == "Fusion" else 1.5
        zo = 5 if model == "Fusion" else 3
        col = MODEL_COLORS.get(lbl, "#333333")
        mk = MODEL_MARKERS.get(lbl, "o")
        ok = ~np.isnan(means)
        if ok.any():
            ax.errorbar(xs_t[ok], np.array(means)[ok], yerr=np.array(sds)[ok], color=col, marker=mk,
                        linewidth=lw, capsize=3, label=lbl, zorder=zo)
        if not np.isnan(rm):
            ax.errorbar([x_r], [rm], yerr=[rsd], color=col, marker=mk, capsize=3, linestyle="none", zorder=zo,
                        label=None if ok.any() else lbl)
    if plotted:
        ax.axvline(len(RQ1_TEMPORAL_CUTOFFS) - 0.2, color="#999999", linestyle="--", linewidth=1.0)
        ax.set_xticks(list(xs_t) + [x_r])
        ax.set_xticklabels(RQ1_TEMPORAL_CUTOFFS + ["Random (3 splits)"], rotation=18, ha="right")
        ax.set_ylabel(tr(lang, "pr_auc"))
        ax.set_title(f"R1-1: PR-AUC Across Temporal Cutoffs vs Random (Set {set_name}; {tr(lang, 'err_note')})")
        ax.legend(ncol=3, frameon=False, loc="lower left")
        fig.tight_layout()
        created.extend(save_figure(fig, rq1_dir / "R1-1_pr_auc_cutoffs"))
    else:
        plt.close(fig)
        missing.append(f"R1-1 skipped: no data for Set {set_name}")

    # R1-2: Monthly test PR-AUC of Fusion and XGB on temporal_default & cut_2023_10_2024_01
    split_files = [
        ("temporal_default", root / f"data/processed/splits/set_{set_name}/temporal_default.csv"),
        ("cut_2023_10_2024_01", root / f"data/processed/splits/set_{set_name}/cut_2023_10_2024_01.csv"),
    ]
    if preds_idx.empty or not all(p.exists() for _, p in split_files):
        missing.append(f"R1-2 skipped: missing predictions_index or split CSVs for Set {set_name}")
    else:
        fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.8), sharey=True)
        any_drawn = False
        for ax, (cut, sp_p) in zip(axes, split_files):
            sp_df = pd.read_csv(sp_p, dtype={"sample_id": str})[["sample_id", "t_star_month"]].drop_duplicates("sample_id")
            for m_key, c_key, lbl in [("Fusion", fus_combo, fus_label), ("XGB", "1", "XGB")]:
                p_sub = preds_idx[
                    (preds_idx["set"] == set_name)
                    & (preds_idx["model"] == m_key)
                    & (preds_idx["view_combination"] == c_key)
                    & (preds_idx["cutoff"] == cut)
                    & np.isclose(preds_idx["c"].astype(float), 1.0)
                    & (preds_idx["loss"] == "pn")
                ]
                if p_sub.empty:
                    missing.append(f"R1-2 ({cut}): missing predictions for {lbl}")
                    continue
                recs = []
                for _, pr_row in p_sub.iterrows():
                    pr = _load_test_predictions_for_entry(root, pr_row)
                    if pr is None or pr.empty:
                        continue
                    pr["sample_id"] = pr["sample_id"].astype(str)
                    mg = pr.merge(sp_df, on="sample_id", how="inner")
                    for mo, xg in mg.groupby("t_star_month"):
                        if xg["y_true"].sum() > 0:
                            recs.append({"month": str(mo), "seed": int(pr_row["seed"]),
                                         "pr_auc": average_precision(xg["y_true"].to_numpy(), xg["prob"].to_numpy())})
                if not recs:
                    continue
                rdf = pd.DataFrame(recs).groupby("month")["pr_auc"].agg(["mean", "std"]).sort_index()
                rdf["std"] = rdf["std"].fillna(0.0)
                xm = np.arange(len(rdf))
                col = MODEL_COLORS[lbl]
                ax.plot(xm, rdf["mean"], color=col, marker=MODEL_MARKERS[lbl], linewidth=1.8, label=lbl)
                ax.fill_between(xm, rdf["mean"] - rdf["std"], rdf["mean"] + rdf["std"], color=col, alpha=0.18)
                ax.set_xticks(xm)
                ax.set_xticklabels(list(rdf.index), rotation=30, ha="right")
                any_drawn = True
            ax.set_title(cut)
            ax.set_xlabel(tr(lang, "month"))
            if ax.get_legend_handles_labels()[0]:
                ax.legend(frameon=False, loc="lower left")
        if any_drawn:
            axes[0].set_ylabel(tr(lang, "pr_auc"))
            fig.suptitle(f"R1-2: Monthly Test PR-AUC (Set {set_name}; ±1 SD)")
            fig.tight_layout()
            created.extend(save_figure(fig, rq1_dir / "R1-2_monthly_test"))
        else:
            plt.close(fig)
            missing.append(f"R1-2 skipped: no matching monthly prediction series for Set {set_name}")

    # R1-3: Dumbbell Temporal vs Random (PR-AUC & Macro-F1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.0), sharey=True)
    y_labels, y_pos = [], []
    row_i = 0
    for model, combo in models:
        lbl = disp.get((model, combo), model)
        t_sub = _select_slice(df, set_name, model, combo, "temporal", "temporal_default", 1.0, "pn")
        r_sub = _select_slice(df, set_name, model, combo, "random", "random*", 1.0, "pn")
        if t_sub.empty and r_sub.empty:
            continue
        y_labels.append(lbl); y_pos.append(row_i)
        for ax, col_m in [(ax1, "pr_auc"), (ax2, "macro_f1_tval")]:
            tm, _, _ = _stats(t_sub[col_m])
            rm, _, _ = _stats(r_sub[col_m])
            if not np.isnan(tm) and not np.isnan(rm):
                ax.plot([tm, rm], [row_i, row_i], color="#888888", linewidth=1.6, zorder=1)
            if not np.isnan(tm):
                ax.scatter([tm], [row_i], color="#ec4647", marker="o", s=55, zorder=3,
                           label="Temporal (default)" if row_i == 0 else "")
            if not np.isnan(rm):
                ax.scatter([rm], [row_i], color="#257de0", marker="s", s=55, zorder=3,
                           label="Random (3 splits)" if row_i == 0 else "")
        row_i += 1
    if y_labels:
        ax1.set_yticks(y_pos); ax1.set_yticklabels(y_labels)
        ax1.set_xlabel(tr(lang, "pr_auc")); ax1.set_title("PR-AUC")
        ax2.set_xlabel(tr(lang, "macro_f1")); ax2.set_title("Macro-F1 ($t_{val}$)")
        ax1.legend(frameon=False, loc="lower left")
        fig.suptitle(f"R1-3: Temporal (default) vs Random Split (Set {set_name})")
        fig.tight_layout()
        created.extend(save_figure(fig, rq1_dir / "R1-3_temporal_vs_random_dumbbell"))
    else:
        plt.close(fig)
        missing.append(f"R1-3 skipped: no temporal/random rows for Set {set_name}")

    # R1-4: Val vs Test PR-AUC of Fusion
    scens = [("temporal", c) for c in RQ1_TEMPORAL_CUTOFFS] + [("random", "random*")]
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    xs = np.arange(len(scens))
    v_m, v_s, t_m, t_s, names = [], [], [], [], []
    for sp_m, cut in scens:
        sub = _select_slice(df, set_name, "Fusion", fus_combo, sp_m, cut, 1.0, "pn")
        if sub.empty:
            continue
        vm, vs, _ = _stats(sub["val_pr_auc"])
        tm, ts, _ = _stats(sub["pr_auc"])
        v_m.append(vm); v_s.append(vs); t_m.append(tm); t_s.append(ts)
        names.append("Random" if cut == "random*" else cut)
    if names:
        x_a = np.arange(len(names))
        ax.errorbar(x_a, v_m, yerr=v_s, color="#257de0", marker="o", linestyle="--", capsize=3, label="Val PR-AUC")
        ax.errorbar(x_a, t_m, yerr=t_s, color="#f47230", marker="s", linewidth=2.0, capsize=3, label="Test PR-AUC")
        ax.set_xticks(x_a); ax.set_xticklabels(names, rotation=18, ha="right")
        ax.set_ylabel("PR-AUC")
        ax.set_title(f"R1-4: {fus_label} Val vs Test PR-AUC (Set {set_name}; {tr(lang, 'err_note')})")
        ax.legend(frameon=False)
        fig.tight_layout()
        created.extend(save_figure(fig, rq1_dir / "R1-4_val_vs_test_fusion"))
    else:
        plt.close(fig)
        missing.append(f"R1-4 skipped: no Fusion Val/Test data for Set {set_name}")

    # R1-5: PR-AUC by age_bucket (Fusion vs XGB)
    ev_p = root / f"data/processed/pu_masks/set_{set_name}/eval_labels.csv"
    if preds_idx.empty or not ev_p.exists():
        missing.append(f"R1-5 skipped: missing predictions_index or eval_labels for Set {set_name}")
    else:
        ev = pd.read_csv(ev_p, dtype={"sample_id": str})[["sample_id", "age_bucket"]].drop_duplicates("sample_id")
        buckets = ["<1d", "1-7d", "7-30d", ">=30d"]
        fig, ax = plt.subplots(figsize=(8.0, 3.9))
        xb = np.arange(len(buckets))
        drawn = 0
        for m_key, c_key, lbl in [("Fusion", fus_combo, fus_label), ("XGB", "1", "XGB")]:
            p_sub = preds_idx[
                (preds_idx["set"] == set_name)
                & (preds_idx["model"] == m_key)
                & (preds_idx["view_combination"] == c_key)
                & (preds_idx["cutoff"] == "temporal_default")
                & np.isclose(preds_idx["c"].astype(float), 1.0)
                & (preds_idx["loss"] == "pn")
            ]
            if p_sub.empty:
                missing.append(f"R1-5: missing temporal_default predictions for {lbl}")
                continue
            b_recs = []
            for _, r in p_sub.iterrows():
                pr = _load_test_predictions_for_entry(root, r)
                if pr is None or pr.empty:
                    continue
                pr["sample_id"] = pr["sample_id"].astype(str)
                mg = pr.merge(ev, on="sample_id", how="inner")
                for bk in buckets:
                    xg = mg[mg["age_bucket"] == bk]
                    if len(xg) and xg["y_true"].sum() > 0:
                        b_recs.append({"bucket": bk, "pr_auc": average_precision(xg["y_true"].to_numpy(), xg["prob"].to_numpy())})
            if not b_recs:
                continue
            bdf = pd.DataFrame(b_recs)
            ms = [float(bdf[bdf["bucket"] == bk]["pr_auc"].mean()) if bk in bdf["bucket"].values else np.nan for bk in buckets]
            sds = [float(bdf[bdf["bucket"] == bk]["pr_auc"].std(ddof=1)) if len(bdf[bdf["bucket"] == bk]) > 1 else 0.0 for bk in buckets]
            ok = ~np.isnan(ms)
            if ok.any():
                ax.errorbar(xb[ok], np.array(ms)[ok], yerr=np.array(sds)[ok], color=MODEL_COLORS[lbl],
                            marker=MODEL_MARKERS[lbl], capsize=3, linewidth=1.8, label=lbl)
                drawn += 1
        if drawn:
            ax.set_xticks(xb); ax.set_xticklabels(buckets)
            ax.set_xlabel("Account age bucket")
            ax.set_ylabel(tr(lang, "pr_auc"))
            ax.set_title(f"R1-5: Test PR-AUC by Account Age Bucket (Set {set_name}; {tr(lang, 'err_note')})")
            ax.legend(frameon=False)
            fig.tight_layout()
            created.extend(save_figure(fig, rq1_dir / "R1-5_age_bucket"))
        else:
            plt.close(fig)
            missing.append(f"R1-5 skipped: no age_bucket predictions for Set {set_name}")


# ------------------------------------------------------------------ RQ2 (R2-1..R2-4)
def plot_rq2(
    root: Path, df: pd.DataFrame, preds_idx: pd.DataFrame, set_name: str,
    out_dir: Path, lang: str, created: list[str], missing: list[str],
) -> None:
    rq2_dir = out_dir / "rq2"
    fus_combo = "123" if not _select_slice(df, set_name, "Fusion", "123", "temporal", "temporal_default", 1.0, "pn").empty else "12"
    fus_label = "Fusion 123" if fus_combo == "123" else "Fusion 12 (no V3)"
    if fus_combo != "123":
        missing.append(f"RQ2 (Set {set_name}): Fusion 123 missing; using Fusion 12 (no V3)")

    neural = [("Fusion", fus_combo, fus_label), ("MLP_V1", "1", "MLP_V1"), ("GRU_V2", "2", "GRU_V2"), ("GAT_V3", "3", "GAT_V3")]
    avail = [x for x in neural if not df[(df["set"] == set_name) & (df["model"] == x[0]) & (df["view_combination"] == x[1])].empty]
    for x in neural:
        if x not in avail:
            missing.append(f"R2-1..R2-3: missing neural model {x[2]} (Set {set_name})")

    # R2-1: PR-AUC vs c, PN vs nnPU, 1 panel per neural model
    if not avail:
        missing.append(f"R2-1 skipped: no neural models for Set {set_name}")
    else:
        fig, axes = plt.subplots(1, len(avail), figsize=(3.6 * len(avail), 3.6), sharey=True)
        if len(avail) == 1:
            axes = [axes]
        xc = np.arange(len(RQ2_RATES))
        for ax, (model, combo, lbl) in zip(axes, avail):
            for ls in ("pn", "nnpu"):
                ms, sds = [], []
                for c in RQ2_RATES:
                    if ls == "nnpu" and c >= 1.0:
                        ms.append(np.nan); sds.append(0.0)
                        continue
                    sub = _select_slice(df, set_name, model, combo, "temporal", "temporal_default", c, ls)
                    m, sd, _ = _stats(sub["pr_auc"])
                    ms.append(m); sds.append(sd)
                ok = ~np.isnan(ms)
                if ok.any():
                    ax.errorbar(xc[ok], np.array(ms)[ok], yerr=np.array(sds)[ok], color=LOSS_COLORS[ls],
                                marker=LOSS_MARKERS[ls], capsize=3, linewidth=1.7, label=ls.upper())
            ax.set_xticks(xc); ax.set_xticklabels([f"{c:.2f}" for c in RQ2_RATES])
            ax.set_xlabel("Label rate c")
            ax.set_title(lbl)
            ax.legend(frameon=False)
        axes[0].set_ylabel(tr(lang, "pr_auc"))
        fig.suptitle(f"R2-1: PR-AUC Under Incomplete Labels PN vs nnPU (Set {set_name}; {tr(lang, 'err_note')})")
        fig.tight_layout()
        created.extend(save_figure(fig, rq2_dir / "R2-1_pr_auc_by_c"))

    # R2-2: Paired nnPU - PN dot plot (3 columns: dPR-AUC, dMacro-F1, -dECE)
    p_rows = []
    for model, combo, lbl in avail:
        for c in (0.5, 0.25):
            pn = _select_slice(df, set_name, model, combo, "temporal", "temporal_default", c, "pn")
            npu = _select_slice(df, set_name, model, combo, "temporal", "temporal_default", c, "nnpu")
            mg = pn[["seed", "pr_auc", "macro_f1_tval", "ece"]].merge(
                npu[["seed", "pr_auc", "macro_f1_tval", "ece"]], on="seed", suffixes=("_pn", "_nnpu")
            )
            if not mg.empty:
                p_rows.append({
                    "row": f"{lbl} (c={c:.2f})",
                    "dpr": (mg["pr_auc_nnpu"] - mg["pr_auc_pn"]).to_numpy(),
                    "df1": (mg["macro_f1_tval_nnpu"] - mg["macro_f1_tval_pn"]).to_numpy(),
                    "dece_neg": (mg["ece_pn"] - mg["ece_nnpu"]).to_numpy(),  # right = nnPU better
                })
    if not p_rows:
        missing.append(f"R2-2 skipped: no paired PN/nnPU runs for Set {set_name}")
    else:
        fig, axes = plt.subplots(1, 3, figsize=(10.6, max(3.6, 0.52 * len(p_rows) + 1.2)), sharey=True)
        specs = [("dpr", "Δ PR-AUC (nnPU − PN)"), ("df1", "Δ Macro-F1 (nnPU − PN)"), ("dece_neg", "−Δ ECE (right = nnPU better)")]
        for ax, (k, title) in zip(axes, specs):
            ax.axvline(0.0, color="#666666", linestyle="--", linewidth=1.0)
            for yi, r in enumerate(p_rows):
                vals = r[k]
                ax.scatter(vals, np.full_like(vals, yi, dtype=float), color="#257de0", alpha=0.8, s=36)
                ax.scatter([vals.mean()], [yi], color="#ec4647", marker="D", s=45, zorder=4)
                wins = int((vals > 0).sum())
                ax.text(vals.max() + 0.003, yi, f"{wins}/{len(vals)}", va="center", fontsize=8)
            ax.set_title(title)
            ax.margins(x=0.22)
        axes[0].set_yticks(range(len(p_rows)))
        axes[0].set_yticklabels([r["row"] for r in p_rows])
        fig.suptitle(f"R2-2: Paired Seed Differences nnPU − PN (Set {set_name})")
        fig.tight_layout()
        created.extend(save_figure(fig, rq2_dir / "R2-2_nnpu_minus_pn_paired"))

    # R2-3: ECE and Brier vs c x loss (2 panels)
    if not avail:
        missing.append(f"R2-3 skipped: no neural models for Set {set_name}")
    else:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
        xc = np.arange(len(RQ2_RATES))
        for model, combo, lbl in avail:
            col = MODEL_COLORS.get(lbl, "#333333")
            for ls, lsty in [("pn", "-"), ("nnpu", "--")]:
                e_m, b_m = [], []
                for c in RQ2_RATES:
                    if ls == "nnpu" and c >= 1.0:
                        e_m.append(np.nan); b_m.append(np.nan)
                        continue
                    sub = _select_slice(df, set_name, model, combo, "temporal", "temporal_default", c, ls)
                    e_m.append(_stats(sub["ece"])[0]); b_m.append(_stats(sub["brier"])[0])
                ok = ~np.isnan(e_m)
                if ok.any():
                    ax1.plot(xc[ok], np.array(e_m)[ok], color=col, linestyle=lsty, marker=LOSS_MARKERS[ls], label=f"{lbl} {ls.upper()}")
                    ax2.plot(xc[ok], np.array(b_m)[ok], color=col, linestyle=lsty, marker=LOSS_MARKERS[ls], label=f"{lbl} {ls.upper()}")
        ax1.set_title("ECE (10 bins, raw prob)"); ax1.set_ylabel("ECE")
        ax2.set_title("Brier score"); ax2.set_ylabel("Brier")
        for ax in (ax1, ax2):
            ax.set_xticks(xc); ax.set_xticklabels([f"{c:.2f}" for c in RQ2_RATES])
            ax.set_xlabel("Label rate c")
        ax2.legend(fontsize=7.8, ncol=2, frameon=False)
        fig.suptitle(f"R2-3: Probability Calibration Under Incomplete Labels (Set {set_name})")
        fig.tight_layout()
        created.extend(save_figure(fig, rq2_dir / "R2-3_calibration_ece_brier"))

    # R2-4: Reliability diagram of Fusion at c = 0.25, PN vs nnPU
    if preds_idx.empty:
        missing.append(f"R2-4 skipped: missing predictions_index for Set {set_name}")
    else:
        fig, ax = plt.subplots(figsize=(5.4, 4.8))
        ax.plot([0, 1], [0, 1], color="#666666", linestyle="--", label="Perfect calibration")
        drawn = 0
        for ls in ("pn", "nnpu"):
            p_sub = preds_idx[
                (preds_idx["set"] == set_name)
                & (preds_idx["model"] == "Fusion")
                & (preds_idx["view_combination"] == fus_combo)
                & (preds_idx["cutoff"] == "temporal_default")
                & np.isclose(preds_idx["c"].astype(float), 0.25)
                & (preds_idx["loss"] == ls)
            ]
            parts = [_load_test_predictions_for_entry(root, r) for _, r in p_sub.iterrows()]
            parts = [p for p in parts if p is not None and not p.empty]
            if not parts:
                missing.append(f"R2-4: missing predictions for {fus_label} c=0.25 {ls}")
                continue
            cat = pd.concat(parts, ignore_index=True)
            probs = cat["prob"].to_numpy(float)
            ys = cat["y_true"].to_numpy(int)
            bins = np.clip((probs * 10).astype(int), 0, 9)
            mp, mf = [], []
            for b in range(10):
                m = bins == b
                if m.any():
                    mp.append(float(probs[m].mean())); mf.append(float(ys[m].mean()))
            ax.plot(mp, mf, color=LOSS_COLORS[ls], marker=LOSS_MARKERS[ls], linewidth=1.8, label=f"{fus_label} {ls.upper()}")
            drawn += 1
        if drawn:
            ax.set_xlabel("Mean predicted probability")
            ax.set_ylabel("Empirical positive fraction")
            ax.set_title(f"R2-4: Reliability Diagram at c=0.25 (Set {set_name})")
            ax.legend(frameon=False)
            fig.tight_layout()
            created.extend(save_figure(fig, rq2_dir / "R2-4_reliability_c025"))
        else:
            plt.close(fig)
            missing.append(f"R2-4 skipped: no c=0.25 Fusion predictions for Set {set_name}")


# ------------------------------------------------------------------ RQ3 (R3-1..R3-5)
def plot_rq3(
    root: Path, df: pd.DataFrame, preds_idx: pd.DataFrame, set_name: str,
    out_dir: Path, lang: str, created: list[str], missing: list[str],
) -> None:
    rq3_dir = out_dir / "rq3"

    # R3-1: PR-AUC of available combos (sorted)
    rows_c = []
    for cmb in RQ3_COMBOS:
        sub = _select_slice(df, set_name, "Fusion", cmb, "temporal", "temporal_default", 1.0, "pn")
        if sub.empty:
            missing.append(f"R3-1: missing combo '{cmb}' (Set {set_name})")
        else:
            m, sd, _ = _stats(sub["pr_auc"])
            rows_c.append({"combo": cmb, "mean": m, "sd": sd})
    if not rows_c:
        missing.append(f"R3-1 skipped: no Fusion combos for Set {set_name}")
    else:
        rc = pd.DataFrame(rows_c).sort_values("mean", ascending=True).reset_index(drop=True)
        fig, ax = plt.subplots(figsize=(7.6, max(3.4, 0.52 * len(rc) + 1.0)))
        colors = ["#257de0" if c == "123" else "#9bbce8" for c in rc["combo"]]
        ax.barh(range(len(rc)), rc["mean"], xerr=rc["sd"], color=colors, capsize=3)
        ax.set_yticks(range(len(rc))); ax.set_yticklabels([f"Combo {c}" for c in rc["combo"]])
        ax.set_xlabel(tr(lang, "pr_auc"))
        ax.set_title(f"R3-1: View Ablation PR-AUC (Set {set_name}; {tr(lang, 'err_note')})")
        ax.set_xlim(max(0.0, float(rc["mean"].min()) - 0.08), min(1.0, float(rc["mean"].max()) + 0.03))
        fig.tight_layout()
        created.extend(save_figure(fig, rq3_dir / "R3-1_ablation_combos"))

    # R3-2: Drop-one-view delta PR-AUC (123 - 12, 123 - 13, 123 - 23)
    ref = _select_slice(df, set_name, "Fusion", "123", "temporal", "temporal_default", 1.0, "pn")[["seed", "pr_auc"]]
    if ref.empty:
        missing.append(f"R3-2 skipped: Fusion 123 missing for Set {set_name}")
    else:
        drops = [("12", "Drop V3 (123 − 12)"), ("13", "Drop V2 (123 − 13)"), ("23", "Drop V1 (123 − 23)")]
        d_rows = []
        for cmb, lbl in drops:
            sub = _select_slice(df, set_name, "Fusion", cmb, "temporal", "temporal_default", 1.0, "pn")[["seed", "pr_auc"]]
            mg = ref.merge(sub, on="seed", suffixes=("_ref", "_sub"))
            if mg.empty:
                missing.append(f"R3-2: missing combo '{cmb}' for drop-one delta")
            else:
                diff = mg["pr_auc_ref"] - mg["pr_auc_sub"]
                m, sd, _ = _stats(diff)
                d_rows.append({"label": lbl, "mean": m, "sd": sd})
        if d_rows:
            fig, ax = plt.subplots(figsize=(6.8, 3.8))
            xd = np.arange(len(d_rows))
            ax.bar(xd, [r["mean"] for r in d_rows], yerr=[r["sd"] for r in d_rows], color="#257de0", capsize=4)
            ax.axhline(0.0, color="#555555", linestyle="--", linewidth=1.0)
            ax.set_xticks(xd); ax.set_xticklabels([r["label"] for r in d_rows])
            ax.set_ylabel("Δ PR-AUC (123 − ablated)")
            ax.set_title(f"R3-2: Marginal Contribution by Dropping One View (Set {set_name})")
            fig.tight_layout()
            created.extend(save_figure(fig, rq3_dir / "R3-2_drop_one_view"))
        else:
            missing.append(f"R3-2 skipped: no paired drop-one combos for Set {set_name}")

    # R3-3: Attention weights alpha_v1, alpha_v2, alpha_v3 of Fusion 123 (fallback note if missing)
    ev_p = root / f"data/processed/pu_masks/set_{set_name}/eval_labels.csv"
    fus_combo_att = "123"
    p_att = preds_idx[
        (preds_idx["set"] == set_name) & (preds_idx["model"] == "Fusion")
        & (preds_idx["view_combination"] == fus_combo_att)
        & (preds_idx["cutoff"] == "temporal_default")
        & np.isclose(preds_idx["c"].astype(float), 1.0) & (preds_idx["loss"] == "pn")
    ] if not preds_idx.empty else pd.DataFrame()
    if p_att.empty or not ev_p.exists():
        missing.append(f"R3-3 skipped: Fusion 123 predictions or eval_labels missing for Set {set_name}")
    else:
        parts = []
        for _, r in p_att.iterrows():
            pq = root / str(r["path"])
            if not pq.exists() or pq.suffix != ".parquet":
                continue
            d = pd.read_parquet(pq)
            sub = d[
                (d["split"] == "test")
                & (d["view_combination"].astype(str).str.replace(r"\.0$", "", regex=True) == "123")
                & np.isclose(d["c"].astype(float), 1.0)
                & (d["seed"].astype(int) == int(r["seed"]))
                & (d["loss"] == "pn")
            ]
            if not sub.empty:
                parts.append(sub)
        if not parts:
            missing.append(f"R3-3 skipped: no Fusion 123 test rows in parquet for Set {set_name}")
        else:
            ev = pd.read_csv(ev_p, dtype={"sample_id": str})[["sample_id", "age_bucket"]].drop_duplicates("sample_id")
            all_a = pd.concat(parts, ignore_index=True)
            all_a["sample_id"] = all_a["sample_id"].astype(str)
            all_a = all_a.merge(ev, on="sample_id", how="left")
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
            acols = ["alpha_v1", "alpha_v2", "alpha_v3"]
            w = 0.25
            for idx_y, (lbl, yv) in enumerate([("BE", 0), ("P", 1)]):
                sub = all_a[all_a["y_true"] == yv]
                vals = [float(sub[c].mean()) for c in acols]
                ax1.bar(np.arange(3) + (idx_y - 0.5) * w, vals, width=w, color=LABEL_COLORS[lbl], label=lbl)
            ax1.set_xticks(range(3)); ax1.set_xticklabels(["α₁ (V1)", "α₂ (V2)", "α₃ (V3)"])
            ax1.set_ylabel("Mean attention weight")
            ax1.set_title("By true label")
            ax1.legend(frameon=False)

            buckets = [b for b in ["<1d", "1-7d", "7-30d", ">=30d"] if b in all_a["age_bucket"].dropna().values]
            xb = np.arange(len(buckets))
            for i_c, (c_col, cname, ccol) in enumerate(zip(acols, ["α₁ (V1)", "α₂ (V2)", "α₃ (V3)"], ["#ee7fac", "#f2a600", "#6a4ce2"])):
                vals = [float(all_a[all_a["age_bucket"] == b][c_col].mean()) for b in buckets]
                ax2.bar(xb + (i_c - 1) * w, vals, width=w, color=ccol, label=cname)
            ax2.set_xticks(xb); ax2.set_xticklabels(buckets)
            ax2.set_title("By age_bucket")
            ax2.legend(frameon=False)
            fig.suptitle(f"R3-3: Fusion 123 Attention Weights on Test (Set {set_name})")
            fig.tight_layout()
            created.extend(save_figure(fig, rq3_dir / "R3-3_attention_weights"))

    # R3-4: PR-AUC by View 3 neighbor bin (combos with vs without V3)
    v3_idx_p = root / f"data/processed/view3/B_k64/set_{set_name}/view3_index.csv"
    if preds_idx.empty or not v3_idx_p.exists():
        missing.append(f"R3-4 skipped: missing predictions_index or {v3_idx_p.relative_to(root).as_posix()}")
    else:
        v3i = pd.read_csv(v3_idx_p, dtype={"sample_id": str})[["sample_id", "n_neighbors"]].drop_duplicates("sample_id")
        v3i["nbin"] = v3i["n_neighbors"].map(_neighbor_bin)
        bins = ["0", "1-2", "3-10", ">10"]
        xb = np.arange(len(bins))
        fig, ax = plt.subplots(figsize=(8.0, 3.9))
        drawn = 0
        for cmb, lbl, col, mk in [
            ("123", "Fusion 123", "#257de0", "o"),
            ("12", "Fusion 12 (no V3)", "#f47230", "s"),
            ("3", "Fusion 3 (V3 only)", "#6a4ce2", "^"),
        ]:
            p_sub = preds_idx[
                (preds_idx["set"] == set_name) & (preds_idx["model"] == "Fusion")
                & (preds_idx["view_combination"] == cmb)
                & (preds_idx["cutoff"] == "temporal_default")
                & np.isclose(preds_idx["c"].astype(float), 1.0) & (preds_idx["loss"] == "pn")
            ]
            if p_sub.empty:
                continue
            recs = []
            for _, r in p_sub.iterrows():
                pr = _load_test_predictions_for_entry(root, r)
                if pr is None or pr.empty:
                    continue
                pr["sample_id"] = pr["sample_id"].astype(str)
                mg = pr.merge(v3i, on="sample_id", how="inner")
                for b in bins:
                    xg = mg[mg["nbin"] == b]
                    if len(xg) and xg["y_true"].sum() > 0:
                        recs.append({"nbin": b, "pr_auc": average_precision(xg["y_true"].to_numpy(), xg["prob"].to_numpy())})
            if not recs:
                continue
            rdf = pd.DataFrame(recs)
            ms = [float(rdf[rdf["nbin"] == b]["pr_auc"].mean()) if b in rdf["nbin"].values else np.nan for b in bins]
            sds = [float(rdf[rdf["nbin"] == b]["pr_auc"].std(ddof=1)) if len(rdf[rdf["nbin"] == b]) > 1 else 0.0 for b in bins]
            ok = ~np.isnan(ms)
            if ok.any():
                ax.errorbar(xb[ok], np.array(ms)[ok], yerr=np.array(sds)[ok], color=col, marker=mk, capsize=3, label=lbl)
                drawn += 1
        if drawn:
            ax.set_xticks(xb); ax.set_xticklabels(bins)
            ax.set_xlabel("View 3 neighbor count (K)")
            ax.set_ylabel(tr(lang, "pr_auc"))
            ax.set_title(f"R3-4: PR-AUC by Ego-Graph Neighbor Bin (Set {set_name})")
            ax.legend(frameon=False)
            fig.tight_layout()
            created.extend(save_figure(fig, rq3_dir / "R3-4_by_v3_neighbors"))
        else:
            plt.close(fig)
            missing.append(f"R3-4 skipped: no Fusion predictions matching view3_index for Set {set_name}")

    # R3-5: Level A vs Level B ablation of View 3 (only if both levels exist in master_runs)
    # Note: need raw unfiltered master or v3_level column; checked via df passed or skip cleanly
    v3_rows = df[(df["set"] == set_name) & (df["model"] == "GAT_V3") & (df["cutoff"] == "temporal_default") & np.isclose(df["c"].astype(float), 1.0) & (df["loss"] == "pn")]
    levels = sorted(v3_rows["v3_level"].dropna().astype(str).unique().tolist()) if "v3_level" in v3_rows.columns else []
    if set(levels) >= {"A", "B"}:
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        ms, sds = [], []
        for lv in ("A", "B"):
            m, sd, _ = _stats(v3_rows[v3_rows["v3_level"].astype(str) == lv]["pr_auc"])
            ms.append(m); sds.append(sd)
        ax.bar([0, 1], ms, yerr=sds, color=["#9bbce8", "#6a4ce2"], capsize=4)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Level A (star)", "Level B (with partner-partner)"])
        ax.set_ylabel(tr(lang, "pr_auc"))
        ax.set_title(f"R3-5: View 3 Level A vs Level B (Set {set_name})")
        fig.tight_layout()
        created.extend(save_figure(fig, rq3_dir / "R3-5_v3_level_ablation"))
    else:
        missing.append(f"R3-5 skipped: View 3 Level A & B ablation data not both present (found={levels})")


def run_figures(
    root: Path,
    master: pd.DataFrame,
    preds_idx: pd.DataFrame,
    only: set[str],
    set_name: str,
    out_dir: Path,
    lang: str = "en",
) -> tuple[list[str], list[str]]:
    apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    created: list[str] = []
    missing: list[str] = []

    if not preds_idx.empty and "view_combination" in preds_idx.columns:
        preds_idx = preds_idx.copy()
        preds_idx["view_combination"] = preds_idx["view_combination"].astype(str).str.replace(r"\.0$", "", regex=True)
    df_primary = filter_primary(master)
    # For R3-5 keep both Level A and B GAT_V3 rows in a copy
    df_all_v3 = master.copy()
    if not df_all_v3.empty:
        df_all_v3["view_combination"] = df_all_v3["view_combination"].astype(str).str.replace(r"\.0$", "", regex=True)

    if "eda" in only:
        plot_eda(root, set_name, out_dir, lang, created, missing)
    if "rq1" in only:
        plot_rq1(root, df_primary, preds_idx, set_name, out_dir, lang, created, missing)
    if "rq2" in only:
        plot_rq2(root, df_primary, preds_idx, set_name, out_dir, lang, created, missing)
    if "rq3" in only:
        # Use df_primary for R3-1..4 and pass df_all_v3 rows for R3-5 check
        v3_extra = df_all_v3[(df_all_v3["model"] == "GAT_V3") & (df_all_v3["feature_config"] == "A_k64")] if not df_all_v3.empty else df_primary.iloc[0:0]
        df_rq3 = pd.concat([df_primary, v3_extra], ignore_index=True) if not v3_extra.empty else df_primary
        plot_rq3(root, df_rq3, preds_idx, set_name, out_dir, lang, created, missing)

    miss_p = out_dir / "MISSING.txt"
    miss_p.write_text("\n".join(missing) + ("\n" if missing else ""), encoding="utf-8")
    for m in missing:
        print(f"[figures WARN] {m}", file=sys.stderr)
    return created, missing


# ===================================================================== F1-F8 theo ke hoach
from src.analysis.experiment_plan import COMBO_LABELS, SUBGROUPS, WINDOWS  # noqa: E402
from src.analysis.make_tables import (  # noqa: E402
    RQ_MODELS,
    compute_subgroup_ap,
    load_run_preds,
    load_sample_meta,
    paired_diff,
    plan_rows,
    resolve_preds_root,
)
from src.analysis.style import PLAN_MODEL_STYLE, PLAN_SERIES  # noqa: E402

PLAN_DPI = 200


def _ms(vals) -> tuple[float, float, int]:
    arr = pd.to_numeric(pd.Series(list(vals)), errors="coerce").dropna().to_numpy(dtype=float)
    if len(arr) == 0:
        return np.nan, np.nan, 0
    return float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, len(arr)


def _style(cmb: str) -> dict:
    return PLAN_MODEL_STYLE[COMBO_LABELS[cmb]]


def _save(fig, out_dir: Path, name: str, created: list) -> None:
    created.extend(save_figure(fig, out_dir / name, dpi=PLAN_DPI))


def plan_f1(runs, out_dir, created, missing, **_):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    xs = np.arange(1, len(WINDOWS) + 1)
    drawn = False
    for k, cmb in enumerate(RQ_MODELS):
        st = _style(cmb)
        stats = [_ms(plan_rows(runs, "A", w, cmb, "pn", 1.0).get("pr_auc", [])) for w in WINDOWS]
        m = np.array([x[0] for x in stats]); sd = np.array([x[1] for x in stats])
        ok = np.isfinite(m)
        off = (k - 1.5) * 0.06
        if ok.any():
            drawn = True
            ax.errorbar(xs[ok] + off, m[ok], yerr=sd[ok], color=st["color"], marker=st["marker"], ls=st["ls"],
                        lw=2, ms=7, capsize=3, label=COMBO_LABELS[cmb])
        rm, rsd, rn = _ms(plan_rows(runs, "A", "Random", cmb, "pn", 1.0).get("pr_auc", []))
        if rn:
            drawn = True
            ax.errorbar([0 + off], [rm], yerr=[rsd], color=st["color"], marker=st["marker"], ls="none", ms=7,
                        capsize=3, mfc="white", mew=2, label=None if ok.any() else COMBO_LABELS[cmb])
    if not drawn:
        plt.close(fig)
        missing.append("F1 bo qua: chua co lan chay RQ1 bo A (c = 1.0, PN)")
        return
    ax.axvline(0.5, color="#999999", lw=1, ls="--")
    ax.set_xticks([0, *xs], ["Random", *WINDOWS])
    ax.set_xlabel("Cửa sổ huấn luyện (Val/Test cố định); Random = điểm rỗng riêng")
    ax.set_ylabel("PR-AUC (Test)")
    ax.set_title("F1 — PR-AUC theo cửa sổ huấn luyện (Bộ A, c = 1.0, PN-count)")
    ax.legend(loc="best", frameon=False)
    _save(fig, out_dir, "F1_rq1_pr_auc_windows", created)


def _month_ap(pr: pd.DataFrame, meta: pd.DataFrame) -> pd.Series:
    te = pr[pr["split"] == "test"].join(meta[["t_star_month"]], on="sample_id")
    out = {}
    for mth, g in te.groupby("t_star_month"):
        if g["y_true"].sum() > 0:
            out[mth] = average_precision(g["y_true"].to_numpy(), g["prob"].to_numpy())
    return pd.Series(out).sort_index()


def plan_f2(runs, out_dir, created, missing, preds_root=None, meta=None, **_):
    if meta is None:
        missing.append("F2 bo qua: thieu sample_meta_A.csv")
        return
    m_idx = meta.set_index("sample_id")
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    drawn = False
    for color, mk, w in [(PLAN_SERIES[0], "o", "10m_full"), (PLAN_SERIES[1], "s", "4m_early")]:
        curves = []
        for _, row in plan_rows(runs, "A", w, "123", "pn", 1.0).iterrows():
            pr = load_run_preds(preds_root, row)
            if pr is not None:
                curves.append(_month_ap(pr, m_idx))
        if not curves:
            continue
        drawn = True
        allm = sorted(set().union(*[c.index for c in curves]))
        for c in curves:
            ax.plot(allm, c.reindex(allm).to_numpy(), color=color, lw=1, alpha=0.35)
        mean = pd.concat(curves, axis=1).reindex(allm).mean(axis=1)
        ax.plot(allm, mean.to_numpy(), color=color, lw=2.5, marker=mk, ms=7, label=f"{w} (trung bình {len(curves)} seed)")
    if not drawn:
        plt.close(fig)
        missing.append("F2 bo qua: chua co du doan Fusion 123 o 10m_full / 4m_early (bo A, c = 1.0, PN)")
        return
    ax.set_xlabel("Tháng t* trong Test")
    ax.set_ylabel("PR-AUC (Test, theo tháng)")
    ax.set_title("F2 — Fusion 123 theo tháng t* (đường mờ = từng seed)")
    ax.legend(frameon=False)
    _save(fig, out_dir, "F2_rq1_fusion_by_month", created)


def plan_f3(runs, out_dir, created, missing, preds_root=None, **_):
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.plot([0, 1], [0, 1], color="#999999", lw=1, ls="--", label="Hiệu chỉnh hoàn hảo")
    drawn = False
    edges = np.linspace(0, 1, 11)
    for color, mk, w in [(PLAN_SERIES[1], "s", "Random"), (PLAN_SERIES[0], "o", "10m_full")]:
        rows = plan_rows(runs, "A", w, "123", "pn", 1.0)
        parts = [load_run_preds(preds_root, r) for _, r in rows.iterrows()]
        parts = [x[x["split"] == "test"] for x in parts if x is not None]
        if not parts:
            continue
        drawn = True
        te = pd.concat(parts, ignore_index=True)
        b = np.clip((te["prob"].to_numpy() * 10).astype(int), 0, 9)
        conf = [te["prob"][b == k].mean() if (b == k).any() else np.nan for k in range(10)]
        freq = [te["y_true"][b == k].mean() if (b == k).any() else np.nan for k in range(10)]
        ece = pd.to_numeric(rows["ece"]).mean()
        ax.plot(conf, freq, color=color, marker=mk, lw=2, ms=7, label=f"{w} (ECE TB = {ece:.3f}, {len(parts)} lần chạy)")
    if not drawn:
        plt.close(fig)
        missing.append("F3 bo qua: chua co du doan Fusion 123 (Random / 10m_full)")
        return
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xticks(edges[::2])
    ax.set_xlabel("Xác suất dự đoán (10 bins)")
    ax.set_ylabel("Tỉ lệ P thực tế")
    ax.set_title("F3 — Biểu đồ hiệu chỉnh Fusion 123 (Test)")
    ax.legend(frameon=False, loc="upper left")
    _save(fig, out_dir, "F3_rq1_reliability_fusion", created)


def plan_f4(runs, out_dir, created, missing, **_):
    cs = [1.0, 0.5, 0.25]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    drawn = False
    for k, cmb in enumerate(RQ_MODELS):
        st = _style(cmb)
        off = (k - 1.5) * 0.04
        pn = [_ms(plan_rows(runs, "A", "10m_full", cmb, "pn", c).get("pr_auc", [])) for c in cs]
        nn = [pn[0]] + [_ms(plan_rows(runs, "A", "10m_full", cmb, "nnpu", c).get("pr_auc", [])) for c in cs[1:]]
        for stats, ls, lab, mfc in [(pn, "-", f"{COMBO_LABELS[cmb]} · PN", None), (nn, "--", f"{COMBO_LABELS[cmb]} · nnPU", "white")]:
            m = np.array([x[0] for x in stats]); sd = np.array([x[1] for x in stats])
            ok = np.isfinite(m)
            if ls == "--" and ok.sum() <= 1:
                continue
            if ok.any():
                drawn = True
                ax.errorbar(np.arange(3)[ok] + off, m[ok], yerr=sd[ok], color=st["color"], marker=st["marker"], ls=ls,
                            lw=2, ms=7, capsize=3, mfc=mfc or st["color"], mew=1.5, label=lab)
    if not drawn:
        plt.close(fig)
        missing.append("F4 bo qua: chua co lan chay bo A 10m_full")
        return
    ax.set_xticks(range(3), [f"c = {c}" for c in cs])
    ax.set_ylabel("PR-AUC (Test)")
    ax.set_title("F4 — PR-AUC theo tỉ lệ giữ nhãn (Bộ A, 10m_full); PN nét liền, nnPU nét đứt")
    ax.legend(frameon=False, fontsize=7.5, ncol=2)
    _save(fig, out_dir, "F4_rq2_pr_auc_by_c", created)


def plan_f5(runs, out_dir, created, missing, **_):
    cs = [1.0, 0.5, 0.25]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6), sharey=True)
    drawn = False
    for ax, s in zip(axes, ("A", "B")):
        for color, mk, ls, loss in [(PLAN_SERIES[0], "o", "-", "pn"), (PLAN_SERIES[1], "s", "--", "nnpu")]:
            stats = [_ms(plan_rows(runs, s, "10m_full", "123", loss if c < 1 else "pn", c).get("recall_p_tval", []))
                     for c in cs]
            m = np.array([x[0] for x in stats]); sd = np.array([x[1] for x in stats])
            ok = np.isfinite(m)
            if ok.any() and not (loss == "nnpu" and ok.sum() <= 1):
                drawn = True
                ax.errorbar(np.arange(3)[ok], m[ok], yerr=sd[ok], color=color, marker=mk, ls=ls, lw=2, ms=7,
                            capsize=3, label="PN-count" if loss == "pn" else "nnPU")
        ax.set_xticks(range(3), [f"c = {c}" for c in cs])
        ax.set_title(f"Bộ {s}")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False)
    if not drawn:
        plt.close(fig)
        missing.append("F5 bo qua: chua co lan chay Fusion 123 10m_full (bo A/B)")
        return
    axes[0].set_ylabel("Recall_P (t_val, Test)")
    fig.suptitle("F5 — Recall_P của Fusion 123 theo c")
    _save(fig, out_dir, "F5_rq2_recall_by_c", created)


def plan_f6(runs, out_dir, created, missing, **_):
    combos = ["1", "2", "3", "12", "13", "23"]
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    x = np.arange(len(combos)); w = 0.38
    drawn = False
    for k, (s, color, hatch) in enumerate([("A", PLAN_SERIES[0], None), ("B", PLAN_SERIES[1], "//")]):
        full = plan_rows(runs, s, "10m_full", "123", "pn", 1.0)
        stats = [_ms(paired_diff(plan_rows(runs, s, "10m_full", c, "pn", 1.0), full)) for c in combos]
        m = np.array([v[0] for v in stats]); sd = np.array([v[1] for v in stats])
        ok = np.isfinite(m)
        if ok.any():
            drawn = True
            ax.bar(x[ok] + (k - 0.5) * w, m[ok], w * 0.92, yerr=sd[ok], color=color, hatch=hatch, edgecolor="white",
                   capsize=3, label=f"Bộ {s}")
    if not drawn:
        plt.close(fig)
        missing.append("F6 bo qua: can ca to hop con va 123 (cung seed) o 10m_full")
        return
    ax.axhline(0, color="#333333", lw=1)
    ax.set_xticks(x, combos)
    ax.set_xlabel("Tổ hợp góc nhìn")
    ax.set_ylabel("Δ PR-AUC so với 123 (ghép cặp seed)")
    ax.set_title("F6 — Ablation: chênh lệch so với Fusion 123 (c = 1.0, PN)")
    ax.legend(frameon=False)
    _save(fig, out_dir, "F6_rq3_ablation_delta", created)


def plan_f7(runs, out_dir, created, missing, preds_root=None, meta=None, **_):
    ap, sizes = compute_subgroup_ap(runs, preds_root, meta)
    groups = list(SUBGROUPS)
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    x = np.arange(len(groups)); w = 0.2
    order = ["1", "2", "3", "123"]
    drawn = False
    for k, cmb in enumerate(order):
        st = _style(cmb)
        stats = [_ms(list(ap[g][cmb].values())) for g in groups]
        m = np.array([v[0] for v in stats]); sd = np.array([v[1] for v in stats])
        ok = np.isfinite(m)
        if ok.any():
            drawn = True
            ax.bar(x[ok] + (k - 1.5) * w, m[ok], w * 0.92, yerr=sd[ok], color=st["color"], edgecolor="white",
                   capsize=2, label=COMBO_LABELS[cmb])
    if not drawn:
        plt.close(fig)
        missing.append("F7 bo qua: chua co du doan bo A 10m_full c = 1.0 PN hoac thieu sample_meta_A.csv")
        return
    labels = [f"{g}\n(P {sizes[g][0]} / n {sizes[g][1]})" if g in sizes else g for g in groups]
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("PR-AUC (Test)")
    ax.set_ylim(bottom=max(0.0, ax.get_ylim()[0]))
    ax.set_title("F7 — PR-AUC theo nhóm ví (Bộ A, 10m_full, c = 1.0, PN)", pad=26)
    ax.legend(frameon=False, ncol=4, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    _save(fig, out_dir, "F7_rq3_subgroups", created)


def plan_f8(runs, out_dir, created, missing, preds_root=None, **_):
    rows = plan_rows(runs, "A", "10m_full", "123", "pn", 1.0)
    parts = [load_run_preds(preds_root, r) for _, r in rows.iterrows()]
    parts = [p for p in parts if p is not None]
    if not parts:
        missing.append("F8 bo qua: chua co du doan Fusion 123 (bo A, 10m_full, c = 1.0, PN)")
        return
    d = pd.concat(parts, ignore_index=True)
    views = [("V1", "alpha_v1", None), ("V2", "alpha_v2", "has_v2"), ("V3", "alpha_v3", "has_v3")]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.7), sharey=True)
    for ax, sp in zip(axes, ("val", "test")):
        g = d[d["split"] == sp]
        for j, (vname, acol, hcol) in enumerate(views):
            gv = g if hcol is None else g[g[hcol].fillna(False).astype(bool)]   # chi mau co goc nhin do
            for k, (lab, yv) in enumerate([("P", 1), ("BE", 0)]):
                vals = gv.loc[gv["y_true"] == yv, acol].to_numpy()
                if len(vals) == 0:
                    continue
                bp = ax.boxplot(vals, positions=[j + (k - 0.5) * 0.36], widths=0.3, patch_artist=True,
                                showfliers=False, medianprops={"color": "#191919", "lw": 1.5})
                bp["boxes"][0].set_facecolor(LABEL_COLORS[lab])
                bp["boxes"][0].set_edgecolor("white")
        ax.set_xticks(range(3), [v[0] for v in views])
        ax.set_title("Val" if sp == "val" else "Test")
    axes[0].set_ylabel("Trọng số attention α")
    handles = [plt.Rectangle((0, 0), 1, 1, color=LABEL_COLORS[k]) for k in ("P", "BE")]
    fig.legend(handles, ["P", "BE"], frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(f"F8 — Phân bố α theo góc nhìn, Fusion 123 (Bộ A, 10m_full, {len(parts)} seed)\n"
                 "chỉ tính mẫu có góc nhìn đó (has_v2 / has_v3)", y=1.06)
    _save(fig, out_dir, "F8_rq3_attention_alpha", created)


PLAN_FIGURES = [plan_f1, plan_f2, plan_f3, plan_f4, plan_f5, plan_f6, plan_f7, plan_f8]


def run_plan_figures(report_root: Path, data_root: Path = ROOT, preds_root=None, out_dir=None,
                     runs: pd.DataFrame | None = None) -> tuple[list[str], list[str]]:
    from src.analysis.collect_results import load_plan_runs  # noqa: E402
    report_root = Path(report_root)
    out_dir = Path(out_dir) if out_dir else report_root / "results" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = load_plan_runs(report_root) if runs is None else runs
    preds_root = resolve_preds_root(report_root, preds_root)
    meta = load_sample_meta(report_root, "A", data_root)
    apply_style()
    created, missing = [], []
    for fn in PLAN_FIGURES:
        fn(runs, out_dir, created, missing, preds_root=preds_root, meta=meta)
    (out_dir / "MISSING.txt").write_text("\n".join(missing) + ("\n" if missing else ""), encoding="utf-8")
    return created, missing


def main(argv=None) -> int:
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None, help="thu muc bao cao (mac dinh reports/); voi --legacy: thu muc repo")
    ap.add_argument("--data-root", default=str(ROOT))
    ap.add_argument("--preds-root", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--legacy", action="store_true", help="bieu do cu EDA + R1-1..R3-5")
    ap.add_argument("--only", default="eda,rq1,rq2,rq3", help="(legacy)")
    ap.add_argument("--set", default="A", choices=["A", "B", "C"], help="(legacy)")
    ap.add_argument("--lang", default="en", choices=["en", "vi"], help="(legacy)")
    ap.add_argument("--master", default=None, help="(legacy)")
    ap.add_argument("--preds-index", default=None, help="(legacy)")
    a = ap.parse_args(argv)

    if not a.legacy:
        root = Path(a.root).resolve() if a.root else ROOT / "reports"
        out_dir = Path(a.out_dir) if a.out_dir else root / "results" / "figures"
        created, missing = run_plan_figures(root, Path(a.data_root), a.preds_root, out_dir)
        print(f"[figures] Da tao {len(created)} file ({len(created) // 2} hinh) -> {out_dir.as_posix()}")
        for c in created:
            if c.endswith(".png"):
                print(f"  {Path(c).name}")
        for m in missing:
            print(f"  [bo qua] {m}")
        return 0

    root = Path(a.root).resolve() if a.root else ROOT
    master_p = Path(a.master) if a.master else (root / "reports/results/master_runs.csv")
    pidx_p = Path(a.preds_index) if a.preds_index else (root / "reports/results/predictions_index.csv")
    out_dir = Path(a.out_dir) if a.out_dir else (root / "reports/results/figures")

    master = pd.read_csv(master_p, dtype={"view_combination": str}) if master_p.exists() else pd.DataFrame()
    preds_idx = pd.read_csv(pidx_p, dtype={"view_combination": str}) if pidx_p.exists() else pd.DataFrame()
    only = {x.strip().lower() for x in a.only.split(",") if x.strip()}
    created, missing = run_figures(root, master, preds_idx, only, a.set, out_dir, lang=a.lang)
    print(f"[figures] Da tao {len(created)} files ({len(created) // 2} hinh) -> {out_dir}")
    print(f"[figures] Warnings/skips ({len(missing)}) -> {out_dir / 'MISSING.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
