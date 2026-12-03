#!/usr/bin/env python3
"""
V03 - Ve bieu do ket qua View 2 cho bai bao (PDF vector + PNG 300 dpi).

Dau vao : reports/view2/v02_<tag>_<X>.csv          (moi dong 1 lan chay: c, seed, loss, chi so test)
          reports/view2/v02_<tag>_<X>_groups.csv   (chi so test theo nhom tuoi / nhom do dai)
          data/processed/view2/<tag>/set_<X>/view2_index.csv + load_eval_labels  (chi cho hinh 4, tuy chon)
Dau ra  : reports/figures/view2/
          fig1_label_rate_<metric>.pdf/.png  PR-AUC (hoac metric khac) theo c, PN vs nnPU, 3 bo A/B/C, +- 1 do lech chuan
          fig2_sets_c1.pdf/.png              PR-AUC, ROC-AUC, F1 lop P cua 3 bo o c = 1 (PN)
          fig3_groups_<type>.pdf/.png        ROC-AUC theo nhom tuoi / nhom do dai chuoi, 3 bo, c = 1 (PN)
          fig4_seq_len.pdf/.png              phan phoi do dai chuoi P vs BE theo tap (can du lieu V01)
          table_view2_main.csv / .tex        bang so lieu chinh (mean +- std) de dua vao bai
Chay    : python -m src.view2.v03_make_figures            (khong can torch)
Mau     : bang mau phan loai da kiem tra (blue / orange / aqua), kem hinh dang diem va nhan truc tiep
          de doc duoc khi in den trang hoac voi nguoi mu mau.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SETS = ["A", "B", "C"]
SET_LABEL = {"A": "Set A", "B": "Set B (no PS tx)", "C": "Set C (pre-evidence)"}
COL = {"pn": "#257de0", "nnpu": "#f47230", "A": "#257de0", "B": "#f47230", "C": "#00b894"}
MARK = {"pn": "o", "nnpu": "s", "A": "o", "B": "s", "C": "^"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
METRIC_LABEL = {"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "f1_p": "F1 (phishing)", "macro_f1": "Macro-F1",
                "recall_p": "Recall (phishing)", "ece": "ECE", "brier": "Brier"}
AGE_ORDER = ["<1d", "1-7d", "7-30d", ">=30d"]
LEN_ORDER = ["<=2", "3-20", ">20"]


def style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 300,
    })


def save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}")
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"  -> {out / name}.pdf / .png")


def load_runs(rep: Path, tag: str) -> pd.DataFrame:
    parts = [pd.read_csv(rep / f"v02_{tag}_{s}.csv") for s in SETS if (rep / f"v02_{tag}_{s}.csv").exists()]
    if not parts:
        raise SystemExit(f"khong thay reports/view2/v02_{tag}_[A|B|C].csv - chay V02 truoc")
    return pd.concat(parts, ignore_index=True)


def summarize(R: pd.DataFrame, metric: str) -> pd.DataFrame:
    return R.groupby(["set", "loss", "c"])[metric].agg(["mean", "std", "count"]).reset_index()


# ----------------------------------------------------------------- hinh 1
def fig_label_rate(R, metric, out):
    import matplotlib.pyplot as plt
    S = summarize(R, metric)
    sets = [s for s in SETS if s in set(S["set"])]
    fig, axes = plt.subplots(1, len(sets), figsize=(2.45 * len(sets), 2.6), sharey=True)
    axes = np.atleast_1d(axes)
    cs = [1.0, 0.5, 0.25]
    lo = S["mean"].sub(S["std"].fillna(0)).min(); hi = S["mean"].add(S["std"].fillna(0)).max()
    for ax, s in zip(axes, sets):
        for loss in ("pn", "nnpu"):
            d = S[(S["set"] == s) & (S.loss == loss)].set_index("c").reindex(cs).dropna(subset=["mean"])
            if d.empty:
                continue
            x = [cs.index(c) for c in d.index]
            ax.errorbar(x, d["mean"], yerr=d["std"].fillna(0), color=COL[loss], marker=MARK[loss], ms=6,
                        capsize=3, elinewidth=1, mec="white", mew=1.2, label="PN" if loss == "pn" else "nnPU")
        ax.set_xticks(range(3), ["1.0", "0.5", "0.25"])
        ax.set_xlabel("Label frequency c")
        ax.set_title(SET_LABEL[s], color=INK)
        ax.set_ylim(max(0, lo - 0.03), min(1, hi + 0.02))
        ax.set_xlim(-0.3, 2.3)
    axes[0].set_ylabel(METRIC_LABEL.get(metric, metric))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(f"View 2 (GRU): test {METRIC_LABEL.get(metric, metric)} vs. label frequency "
                 f"(mean ± 1 std over seeds; c = 1 is PN only since π = 0)", x=0.02, ha="left",
                 fontsize=9.5, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, out, f"fig1_label_rate_{metric}")


# ----------------------------------------------------------------- hinh 2
def fig_sets(R, out):
    """Dot plot (khong dung cot vi truc y khong bat dau tu 0)."""
    import matplotlib.pyplot as plt
    metrics = ["pr_auc", "roc_auc", "f1_p"]
    d = R[(R.c == 1.0) & (R.loss == "pn")]
    sets = [s for s in SETS if s in set(d["set"])]
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    w = 0.22
    for i, s in enumerate(sets):
        x = d[d["set"] == s]
        m = [x[k].mean() for k in metrics]; e = [x[k].std() for k in metrics]
        pos = np.arange(len(metrics)) + (i - (len(sets) - 1) / 2) * w
        ax.errorbar(pos, m, yerr=e, fmt=MARK[s], color=COL[s], ms=7, mec="white", mew=1.2, capsize=3,
                    elinewidth=1, ls="none", label=SET_LABEL[s])
        for p, v in zip(pos, m):
            ax.text(p + 0.04, v, f"{v:.3f}", ha="left", va="center", fontsize=7, color=INK2)
    ax.set_xticks(range(len(metrics)), [METRIC_LABEL[k] for k in metrics])
    ax.set_xlim(-0.5, len(metrics) - 0.3)
    ax.set_ylabel("Test score (mean ± 1 std)")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, ncol=len(sets), loc="upper center", bbox_to_anchor=(0.5, -0.12))
    base = d.base_rate.mean() if "base_rate" in d else None
    ax.set_title("View 2 (GRU, PN, c = 1) on the three sets", loc="left", color=INK)
    if base is not None:
        fig.text(0.01, -0.06, f"PR-AUC of a random classifier = positive rate ≈ {base:.2f}",
                 fontsize=7.5, color=INK2)
    fig.tight_layout()
    save(fig, out, "fig2_sets_c1")


# ----------------------------------------------------------------- hinh 3
def fig_groups(rep, tag, out, group_type, metric="roc_auc"):
    """Dot plot theo nhom; so mau n ghi duoi nhan truc."""
    import matplotlib.pyplot as plt
    parts = []
    for s in SETS:
        p = rep / f"v02_{tag}_{s}_groups.csv"
        if p.exists():
            parts.append(pd.read_csv(p).assign(set=s))
    if not parts:
        return
    G = pd.concat(parts)
    G = G[(G.c == 1.0) & (G.loss == "pn") & (G.group_type == group_type)]
    order = AGE_ORDER if group_type == "age_bucket" else LEN_ORDER
    sets = [s for s in SETS if s in set(G["set"])]
    fig, ax = plt.subplots(figsize=(4.8, 2.9))
    w = 0.22
    ns = {}
    for i, s in enumerate(sets):
        x = G[G["set"] == s].set_index("group").reindex(order)
        pos = np.arange(len(order)) + (i - (len(sets) - 1) / 2) * w
        ax.plot(pos, x[metric], MARK[s], color=COL[s], ms=7, mec="white", mew=1.2, ls="none", label=SET_LABEL[s])
        for g, n in zip(order, x["n"]):
            ns.setdefault(g, []).append("–" if pd.isna(n) else str(int(n)))
    ax.axhline(0.5, color=AXIS, lw=1, ls="--")
    ax.set_xticks(range(len(order)), [f"{g}\nn = {'/'.join(ns[g])}" for g in order])
    ax.set_xlim(-0.5, len(order) - 0.5)
    ax.set_ylim(0.45, 1.0)
    ax.text(-0.45, 0.505, "random = 0.5", fontsize=7, color=INK2, va="bottom")
    ax.grid(axis="x", visible=False)
    ax.set_xlabel(("Account age at cutoff" if group_type == "age_bucket" else "Sequence length (elements)")
                  + "  (n = test size for A/B/C)")
    ax.set_ylabel(f"Test {METRIC_LABEL[metric]}")
    ax.legend(frameon=False, ncol=len(sets), loc="upper center", bbox_to_anchor=(0.5, -0.38))
    what = "account-age group" if group_type == "age_bucket" else "sequence-length group"
    ax.set_title(f"View 2 (PN, c = 1): {METRIC_LABEL[metric]} by {what}", loc="left", color=INK)
    fig.tight_layout()
    save(fig, out, f"fig3_groups_{group_type}")


# ----------------------------------------------------------------- hinh 4
def fig_seq_len(tag, out, set_name="A"):
    import matplotlib.pyplot as plt
    p = ROOT / "data/processed/view2" / tag / f"set_{set_name}" / "view2_index.csv"
    if not p.exists():
        print(f"  (bo qua hinh 4: thieu {p})"); return
    from src.benchmark.pu_masks import load_eval_labels
    d = pd.read_csv(p).merge(load_eval_labels(set_name)[["sample_id", "y_true"]].drop_duplicates("sample_id"),
                             on="sample_id")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
    bins = np.unique(np.round(np.logspace(0, np.log10(257), 22)))
    for ax, sp in zip(axes, ["train", "val", "test"]):
        for y, name, c in ((1, "Phishing (P)", COL["nnpu"]), (0, "Benign ref. (BE)", COL["pn"])):
            v = d[(d.split == sp) & (d.y_true == y)].seq_len.clip(lower=1)
            ax.hist(v, bins=bins, histtype="step", lw=2, color=c, density=True, label=name)
        ax.set_xscale("log"); ax.set_title(sp, color=INK); ax.set_xlabel("Sequence length (log)")
    axes[0].set_ylabel("Density"); axes[-1].legend(frameon=False, loc="upper right")
    fig.suptitle(f"Set {set_name}: sequence-length distribution by label and split", x=0.02, ha="left",
                 fontsize=9.5, color=INK)
    fig.tight_layout()
    save(fig, out, f"fig4_seq_len_{set_name}")


# ----------------------------------------------------------------- bang
def main_table(R, out):
    keys = ["pr_auc", "roc_auc", "f1_p", "recall_p", "ece"]
    rows = []
    for (s, c, loss), x in R.groupby(["set", "c", "loss"]):
        r = {"Set": s, "c": c, "Loss": "PN" if loss == "pn" else "nnPU", "n_seeds": len(x)}
        for k in keys:
            r[METRIC_LABEL[k]] = f"{x[k].mean():.3f} ± {x[k].std():.3f}"
        rows.append(r)
    T = pd.DataFrame(rows).sort_values(["Set", "c", "Loss"], ascending=[True, False, False])
    out.mkdir(parents=True, exist_ok=True)
    T.to_csv(out / "table_view2_main.csv", index=False)
    (out / "table_view2_main.tex").write_text(T.to_latex(index=False, escape=True), encoding="utf-8")
    print(f"  -> {out / 'table_view2_main'}.csv / .tex")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="extended_dup1")
    ap.add_argument("--metrics", default="pr_auc,roc_auc,f1_p")
    ap.add_argument("--report-dir", default=str(ROOT / "reports/view2"))
    ap.add_argument("--out-dir", default=str(ROOT / "reports/figures/view2"))
    ap.add_argument("--no-seq-len", action="store_true")
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    style()
    rep, out = Path(a.report_dir), Path(a.out_dir)
    R = load_runs(rep, a.tag)
    for m in a.metrics.split(","):
        fig_label_rate(R, m, out)
    fig_sets(R, out)
    fig_groups(rep, a.tag, out, "age_bucket")
    fig_groups(rep, a.tag, out, "len_bin")
    if not a.no_seq_len:
        for s in SETS:
            fig_seq_len(a.tag, out, s)
    main_table(R, out)


if __name__ == "__main__":
    main()
