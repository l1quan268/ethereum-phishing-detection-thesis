"""Bang mau co dinh, marker, kieu duong moc thoi gian va ham luu hinh (PNG 300 dpi + PDF)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MODEL_COLORS = {
    "Fusion 123": "#257de0",
    "Fusion": "#257de0",
    "Fusion 12 (no V3)": "#257de0",
    "Fusion 12": "#257de0",
    "XGB": "#f47230",
    "LR": "#00b894",
    "GRU_V2": "#f2a600",
    "GAT_V3": "#6a4ce2",
    "MLP_V1": "#ee7fac",
}

MODEL_MARKERS = {
    "Fusion 123": "o",
    "Fusion": "o",
    "Fusion 12 (no V3)": "o",
    "Fusion 12": "o",
    "XGB": "s",
    "LR": "^",
    "GRU_V2": "D",
    "GAT_V3": "v",
    "MLP_V1": "P",
}

LABEL_COLORS = {"P": "#ec4647", "BE": "#257de0"}

# Bieu do theo ke hoach (F1-F8): 4 o dau cua bang mau phan loai mac dinh, thu tu co dinh (khong xoay vong),
# luon kem marker / kieu net rieng va chu giai (ma hoa phu cho nguoi mu mau).
PLAN_MODEL_STYLE = {
    "Fusion 123": {"color": "#257de0", "marker": "o", "ls": "-"},
    "View 1 (1)": {"color": "#f47230", "marker": "s", "ls": "--"},
    "View 2 (2)": {"color": "#00b894", "marker": "^", "ls": "-."},
    "View 3 (3)": {"color": "#f2a600", "marker": "D", "ls": ":"},
}
PLAN_SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
LOSS_COLORS = {"pn": "#257de0", "nnpu": "#f47230"}
LOSS_MARKERS = {"pn": "o", "nnpu": "s"}
SET_COLORS = {"A": "#257de0", "B": "#f47230", "C": "#00b894"}
SET_MARKERS = {"A": "o", "B": "s", "C": "^"}

VLINE_T1 = {"color": "#555555", "linestyle": "--", "linewidth": 1.1, "alpha": 0.85}
VLINE_T2 = {"color": "#222222", "linestyle": ":", "linewidth": 1.2, "alpha": 0.85}

TEXT = {
    "en": {
        "month": "Month ($t^*$)",
        "accounts": "Number of accounts",
        "p_rate": "Phishing ratio (%)",
        "overlap": "Overlap with prior months",
        "pr_auc": "Test PR-AUC",
        "macro_f1": "Test Macro-F1 ($t_{val}$)",
        "val_pr": "Val PR-AUC",
        "test_pr": "Test PR-AUC",
        "err_note": "error bars = ±1 SD across seeds",
    },
    "vi": {
        "month": "Tháng ($t^*$)",
        "accounts": "Số lượng ví",
        "p_rate": "Tỷ lệ ví P (%)",
        "overlap": "Độ chồng lấn với quá khứ",
        "pr_auc": "PR-AUC trên Test",
        "macro_f1": "Macro-F1 ($t_{val}$) trên Test",
        "val_pr": "PR-AUC trên Val",
        "test_pr": "PR-AUC trên Test",
        "err_note": "thanh sai số = ±1 SD qua các seed",
    },
}


def tr(lang: str, key: str) -> str:
    return TEXT.get(lang, TEXT["en"]).get(key, key)


def apply_style() -> None:
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 9.0,
        "figure.titlesize": 11.0,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def save_figure(fig: plt.Figure, out_base: Path, dpi: int = 300) -> list[str]:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    png_p = out_base.with_suffix(".png")
    pdf_p = out_base.with_suffix(".pdf")
    fig.savefig(png_p, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf_p, bbox_inches="tight")
    plt.close(fig)
    return [png_p.as_posix(), pdf_p.as_posix()]
