#!/usr/bin/env python3
"""
Ve hinh minh hoa EDA 17 thang va cac moc Temporal Cutoff cho RQ1.

Dau vao : reports/benchmark_daas/eda_17months_monthly.csv
          reports/benchmark_daas/eda_17months_cutoffs.csv
Dau ra  : reports/benchmark_daas/figures/eda_17months_overview.png
          reports/benchmark_daas/figures/eda_17months_cutoffs.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "reports/benchmark_daas"
FIG = REP / "figures"


def plot_overview(monthly: pd.DataFrame, out_path: Path) -> None:
    df = monthly[monthly["set"] == "A"].copy().reset_index(drop=True)
    x = np.arange(len(df))
    months = df["month"].tolist()

    fig, axes = plt.subplots(3, 1, figsize=(12, 9.5), sharex=True)
    plt.subplots_adjust(hspace=0.28)

    # Panel A: Monthly P / BE counts
    ax = axes[0]
    ax.bar(x, df["n_be"], label="BE (Benign reference, Real-CATS)", color="#6baed6", alpha=0.9)
    ax.bar(x, df["n_p"], bottom=df["n_be"], label="P (Confirmed Phishing)", color="#e6550d", alpha=0.9)
    ax.set_ylabel("Accounts")
    ax.set_title("A. Monthly Sample Distribution on Set A (17 Months: 2023-03 to 2024-07)", fontweight="bold", loc="left")
    ax.legend(loc="upper left", frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    idx_2401 = months.index("2024-01")
    ax.annotate(f"Peak: {int(df.loc[idx_2401, 'n_total'])}", xy=(idx_2401, df.loc[idx_2401, "n_total"]),
                xytext=(idx_2401 + 0.6, df.loc[idx_2401, "n_total"] + 35),
                arrowprops=dict(arrowstyle="->", color="#333"), fontsize=9, fontweight="bold")

    # Panel B: Feature overlap (method_id & token_address)
    ax = axes[1]
    ax.plot(x[1:], df["method_overlap_ev"].iloc[1:] * 100, marker="o", lw=2, color="#2b8cbe",
            label="method_id overlap (by event %)")
    ax.plot(x[1:], df["token_overlap_ev"].iloc[1:] * 100, marker="s", lw=2, color="#31a354",
            label="token_address overlap (by event %)")
    ax.plot(x[1:], df["method_overlap_vocab"].iloc[1:] * 100, marker="^", lw=1.4, ls="--", color="#08519c", alpha=0.75,
            label="method_id overlap (unique vocab %)")
    ax.set_ylabel("Overlap (%)")
    ax.set_ylim(0, 105)
    ax.set_title("B. Prior-Month Feature Overlap (Seen in Earlier Months vs New)", fontweight="bold", loc="left")
    ax.legend(loc="lower right", frameon=True, ncol=2, fontsize=8.5)
    ax.grid(True, linestyle="--", alpha=0.35)
    idx_2312 = months.index("2023-12")
    val_2312 = df.loc[idx_2312, "method_overlap_ev"] * 100
    ax.annotate(f"2023-12 dip: {val_2312:.1f}%\n(22.3% new methods)", xy=(idx_2312, val_2312),
                xytext=(idx_2312 - 3.2, val_2312 - 28),
                arrowprops=dict(arrowstyle="->", color="#b30000"), fontsize=9, color="#b30000", fontweight="bold")

    # Panel C: Distribution shift (KS & PSI)
    ax = axes[2]
    ax.plot(x, df["ks_share_erc20"], marker="o", lw=2, color="#756bb1", label="KS(share_erc20) vs early baseline")
    ax.plot(x, df["psi_n_events"], marker="D", lw=2, color="#d95f0e", label="PSI(n_events) vs early baseline")
    ax.set_ylabel("Shift Metric")
    ax.set_title("C. Behavioral Distribution Shift Relative to Early Baseline (2023-03..2023-05)", fontweight="bold", loc="left")
    ax.legend(loc="upper left", frameon=True)
    ax.grid(True, linestyle="--", alpha=0.35)
    ks_2401 = df.loc[idx_2401, "ks_share_erc20"]
    ax.annotate(f"2024-01 ERC-20 shift\nKS = {ks_2401:.3f}", xy=(idx_2401, ks_2401),
                xytext=(idx_2401 - 3.3, ks_2401 + 0.03),
                arrowprops=dict(arrowstyle="->", color="#54278f"), fontsize=9, color="#54278f", fontweight="bold")

    for ax in axes:
        for bm, col in [("2023-10", "#999999"), ("2024-01", "#54278f"), ("2024-04", "#006d2c")]:
            ax.axvline(months.index(bm) - 0.5, color=col, linestyle=":", lw=1.3, alpha=0.8)

    axes[2].set_xticks(x)
    axes[2].set_xticklabels(months, rotation=40, ha="right")
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_cutoffs(cutoffs: pd.DataFrame, out_path: Path) -> None:
    df = cutoffs[cutoffs["set"] == "A"].copy().reset_index(drop=True)
    months = [
        "2023-03", "2023-04", "2023-05", "2023-06", "2023-07", "2023-08",
        "2023-09", "2023-10", "2023-11", "2023-12", "2024-01", "2024-02",
        "2024-03", "2024-04", "2024-05", "2024-06", "2024-07",
    ]
    m_idx = {m: i for i, m in enumerate(months)}

    fig, ax = plt.subplots(figsize=(12, 4.2))
    y_pos = np.arange(len(df))[::-1]

    for y, (_, row) in zip(y_pos, df.iterrows()):
        i1 = m_idx[row["T1"]]
        i2 = m_idx[row["T2"]]
        n_m = len(months)
        ax.barh(y, i1, left=0, height=0.52, color="#4292c6", edgecolor="white")
        ax.barh(y, i2 - i1, left=i1, height=0.52, color="#feb24c", edgecolor="white")
        ax.barh(y, n_m - i2, left=i2, height=0.52, color="#ef3b2c", edgecolor="white")

        ax.text(i1 / 2, y, f"Train\n{row['pct_train']:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        ax.text(i1 + (i2 - i1) / 2, y, f"Val\n{row['pct_val']:.1f}%", ha="center", va="center", color="#222", fontsize=8.5, fontweight="bold")
        ax.text(i2 + (n_m - i2) / 2, y, f"Test\n{row['pct_test']:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")

        info = f"tok overlap: {row['token_overlap_ev_te_in_tr']*100:.1f}% | PSI: {row['psi_events_tr_vs_te']:.3f}"
        ax.text(n_m + 0.25, y, info, va="center", fontsize=8.5, color="#333")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{r['scenario']}\n(T1={r['T1']}, T2={r['T2']})" for _, r in df.iterrows()], fontsize=9)
    ax.set_xticks(np.arange(len(months)))
    ax.set_xticklabels(months, rotation=40, ha="right")
    ax.set_xlim(0, len(months) + 4.8)
    ax.set_title("Selected Temporal Cutoff Scenarios on Set A (RQ1)", fontweight="bold", loc="left")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    monthly = pd.read_csv(REP / "eda_17months_monthly.csv")
    cutoffs = pd.read_csv(REP / "eda_17months_cutoffs.csv")
    p1 = FIG / "eda_17months_overview.png"
    p2 = FIG / "eda_17months_cutoffs.png"
    plot_overview(monthly, p1)
    plot_cutoffs(cutoffs, p2)
    print(f"Saved: {p1}")
    print(f"Saved: {p2}")


if __name__ == "__main__":
    main()
