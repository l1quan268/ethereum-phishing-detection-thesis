"""
Bo bao cao View 1 (chi doc ket qua da co; KHONG huan luyen, KHONG ghi vao thu muc ket qua thuc nghiem).

  ci      : CI bootstrap theo nhom (group_id, 1000 lan) cho metric chinh tu predictions DA LUU
            -> reports/view1/final/ci_main_metrics.csv
            O = (nguon, mo hinh, set, regime, c): temporal, no_age_rec, Test; subset all / <30d / >=30d.
            Moi lan bootstrap dung CUNG mot mau nhom cho moi seed cua o -> CI cua TRUNG BINH qua seed.
            Metric: pr_auc, roc_auc, macro_f1_tval (nguong t_val tung run, khoi phuc chinh xac), macro_f1_0.5, ece, brier.
  build   : reports/view1/final/report/ : master_results.csv, criteria_21.{csv,md}, s01..s09_*.csv, figures/*.svg,
            VIEW1_REPORT.md, SLIDE_OUTLINE.md, build_manifest.json (sha256 dau vao/dau ra)
  verify  : mo lai tung dau ra, kiem tra noi dung va sha256 so voi build_manifest.json

Thu tu: ci -> summarize_view1 --final -> build -> verify
Chay:   python -m src.view1_account.report_view1 ci
        python -m src.view1_account.report_view1 build
        python -m src.view1_account.report_view1 verify
"""
from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.view1_account import metrics as M  # noqa: E402
from src.view1_account import run_store as store  # noqa: E402
from src.view1_account import spec  # noqa: E402
from src.view1_account.criteria_view1 import read_csv, read_json  # noqa: E402
from src.view1_account.eval_thresholds import SOURCES, snap_threshold  # noqa: E402
from src.view1_account.stats_bootstrap import _resample_index, fast_roc_auc  # noqa: E402

FINAL = "reports/view1/final"
REPORT = f"{FINAL}/report"
CI_OUT = f"{FINAL}/ci_main_metrics.csv"
N_BOOT, BOOT_SEED, ALPHA = 1000, 0, 0.05
YOUNG = {"<1d", "1-7d", "7-30d"}
CI_SOURCES = {"baselines": ("pn_oracle", "pn_naive"), "mlp": ("pn_oracle", "pn_naive"),
              "mlp_nnpu_B": ("nnpu_B_oracle", "nnpu_B_est")}
NC2 = "reports/view1/diagnostics/negative_control_v2"
STATUSES = {"PASS", "WARN", "FAIL", "NOT_RUN"}


# ------------------------------------------------------------------ CI bootstrap
def _labels(root: Path, s: str) -> pd.DataFrame:
    ev = pd.read_csv(Path(root) / f"data/processed/pu_masks/set_{s}/eval_labels.csv").set_index("sample_id")
    meta = pd.read_csv(Path(root) / f"data/processed/view1/set_{s}/meta.csv").set_index("sample_id")
    return ev[["y_true"]].join(meta[["group_id", "age_bucket"]], how="inner")


def _metric_fns(thr: float) -> Dict[str, object]:
    return {"pr_auc": M.pr_auc, "roc_auc": fast_roc_auc, "ece": M.ece, "brier": M.brier,
            "macro_f1_tval": lambda y, p: M.threshold_metrics(y, p, thr)["macro_f1"],
            "macro_f1_0.5": lambda y, p: M.threshold_metrics(y, p, 0.5)["macro_f1"]}


def ci_cell(y: np.ndarray, P: np.ndarray, thrs: Sequence[float], groups: np.ndarray, n_boot: int = N_BOOT,
            seed: int = BOOT_SEED, alpha: float = ALPHA) -> pd.DataFrame:
    """y (n,), P (n, R) xac suat cua R seed tren CUNG mau. Moi lan: mot mau nhom, metric tung seed, lay trung binh."""
    fns = [_metric_fns(t) for t in thrs]
    names = list(fns[0])
    point = np.array([[fns[r][m](y, P[:, r]) for m in names] for r in range(P.shape[1])])       # (R, K)
    draw = _resample_index(np.asarray(groups), np.random.default_rng(seed))
    boots = np.full((n_boot, len(names)), np.nan)
    for b in range(n_boot):
        i = draw()
        yb = y[i]
        if yb.min() == yb.max():
            continue
        boots[b] = np.mean([[fns[r][m](yb, P[i, r]) for m in names] for r in range(P.shape[1])], axis=0)
    rows = []
    for k, m in enumerate(names):
        v = boots[:, k][np.isfinite(boots[:, k])]
        rows.append({"metric": m, "estimate": float(np.mean(point[:, k])),
                     "seed_sd": float(np.std(point[:, k], ddof=1)) if len(point) > 1 else np.nan,
                     "ci_lo": float(np.quantile(v, alpha / 2)) if len(v) else np.nan,
                     "ci_hi": float(np.quantile(v, 1 - alpha / 2)) if len(v) else np.nan,
                     "n_boot": n_boot, "n_boot_valid": int(len(v))})
    return pd.DataFrame(rows)


def compute_ci(root: Path, n_boot: int = N_BOOT, log=print) -> pd.DataFrame:
    root = Path(root)
    out = []
    for src, regimes in CI_SOURCES.items():
        rep, dat = SOURCES[src]
        res = read_csv(root, f"{rep}/results.csv")
        if res is None or res.empty:
            log(f"[SKIP] {src}: chua co {rep}/results.csv")
            continue
        res = res[(res.protocol == "temporal") & (res.config == spec.PRIMARY_CONFIG) & res.regime.isin(regimes)]
        thr_of = res.groupby("run_id").threshold.first()
        for s in sorted(res["set"].unique()):
            lab = _labels(root, s)
            preds = pd.read_parquet(root / dat / f"predictions_set_{s}.parquet")
            rs = res[res["set"] == s]
            for (m, g, c), cell in rs.groupby(["model", "regime", "label_rate"]):
                runs = cell.drop_duplicates("run_id").sort_values("seed")
                Ps, thrs, idx = [], [], None
                for r in runs.itertuples():
                    pr = preds[preds.run_id == r.run_id]
                    te = pr[pr.split == "test"].set_index("sample_id").sort_index()
                    if idx is None:
                        idx = te.index
                    elif not te.index.equals(idx):
                        raise ValueError(f"mau Test khac nhau trong o {src}/{m}/{s}/{g}/c{c}: {r.run_id}")
                    thrs.append(snap_threshold(float(thr_of[r.run_id]), pr.loc[pr.split == "val", "prob"]))
                    Ps.append(te.prob.to_numpy(float))
                L = lab.reindex(idx)
                if L.y_true.isna().any():
                    raise ValueError(f"thieu nhan danh gia cho mau Test ({src}/{s})")
                P = np.column_stack(Ps)
                for sub, mask in (("all", np.ones(len(idx), bool)), ("age_lt30d", L.age_bucket.isin(YOUNG).to_numpy()),
                                  ("age_ge30d", (~L.age_bucket.isin(YOUNG)).to_numpy())):
                    if mask.sum() == 0:
                        continue
                    y = L.y_true.to_numpy(int)[mask]
                    d = ci_cell(y, P[mask], thrs, L.group_id.to_numpy()[mask], n_boot)
                    d.insert(0, "subset", sub)
                    for k, v in (("source", src), ("model", m), ("set", s), ("regime", g), ("label_rate", c),
                                 ("n_runs", len(runs)), ("seeds", ",".join(map(str, runs.seed))), ("n", int(mask.sum())),
                                 ("n_pos", int(y.sum()))):
                        d.insert(0 if k in ("source", "model", "set", "regime", "label_rate") else len(d.columns), k, v)
                    out.append(d)
                log(f"  {src:<11} {m:<9} {s} {g:<14} c{c:<5} {len(runs)} seed")
    if not out:
        return pd.DataFrame()
    df = pd.concat(out, ignore_index=True)
    lead = ["source", "model", "set", "regime", "label_rate", "subset", "metric", "n_runs", "seeds", "n", "n_pos",
            "estimate", "seed_sd", "ci_lo", "ci_hi", "n_boot", "n_boot_valid"]
    return df[lead]


# ------------------------------------------------------------------ SVG (khong can thu vien ngoai)
PALETTE = ["#2f6db3", "#d9822b", "#3a9a5b", "#b8433a", "#7a5aa6", "#8a8a8a"]


def _esc(t) -> str:
    return str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def svg_bars(title: str, groups: List[str], series: Dict[str, List[float]], ylabel: str = "",
             ylim: Optional[tuple] = None, err: Optional[Dict[str, List[tuple]]] = None, ref: Optional[float] = None) -> str:
    W, H, L, R, T, B = 760, 380, 64, 170, 46, 56
    vals = [v for s in series.values() for v in s if v is not None and np.isfinite(v)]
    if err:
        vals += [x for e in err.values() for lohi in e if lohi for x in lohi if x is not None and np.isfinite(x)]
    lo, hi = ylim if ylim else (min(0.0, min(vals)), max(vals) * 1.05 if vals else 1.0)
    span = (hi - lo) or 1.0
    y = lambda v: T + (H - T - B) * (1 - (v - lo) / span)  # noqa: E731
    gw = (W - L - R) / max(1, len(groups))
    bw = gw * 0.8 / max(1, len(series))
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif" font-size="12">',
         f'<rect width="{W}" height="{H}" fill="white"/>', f'<text x="{L}" y="24" font-size="15" font-weight="bold">{_esc(title)}</text>']
    if lo > 0:
        o.append(f'<text x="{L}" y="40" font-size="11" fill="#777">truc y bat dau tu {lo:g} (khong phai 0)</text>')
    fs = 12 if max((len(g) for g in groups), default=0) * len(groups) < 110 else 10
    for k in range(6):
        v = lo + span * k / 5
        o.append(f'<line x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="#e4e4e4"/>'
                 f'<text x="{L - 6}" y="{y(v) + 4:.1f}" text-anchor="end" fill="#555">{v:.2f}</text>')
    if ref is not None and lo <= ref <= hi:
        o.append(f'<line x1="{L}" x2="{W - R}" y1="{y(ref):.1f}" y2="{y(ref):.1f}" stroke="#444" stroke-dasharray="4 3"/>')
    for gi, gname in enumerate(groups):
        for si, (sname, vs) in enumerate(series.items()):
            v = vs[gi]
            if v is None or not np.isfinite(v):
                continue
            x = L + gi * gw + gw * 0.1 + si * bw
            y0, y1 = y(max(lo, 0.0) if lo <= 0 <= hi else lo), y(v)
            o.append(f'<rect x="{x:.1f}" y="{min(y0, y1):.1f}" width="{bw * 0.92:.1f}" height="{abs(y0 - y1):.1f}" '
                     f'fill="{PALETTE[si % len(PALETTE)]}"><title>{_esc(sname)} {_esc(gname)}: {v:.4f}</title></rect>')
            if err and err.get(sname) and err[sname][gi]:
                a, b = err[sname][gi]
                if np.isfinite(a) and np.isfinite(b):
                    cx = x + bw * 0.46
                    o.append(f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{y(a):.1f}" y2="{y(b):.1f}" stroke="#222"/>')
        o.append(f'<text x="{L + gi * gw + gw / 2:.1f}" y="{H - B + 18}" text-anchor="middle" font-size="{fs}">{_esc(gname)}</text>')
    for si, sname in enumerate(series):
        o.append(f'<rect x="{W - R + 14}" y="{T + si * 20}" width="12" height="12" fill="{PALETTE[si % len(PALETTE)]}"/>'
                 f'<text x="{W - R + 32}" y="{T + si * 20 + 11}">{_esc(sname)}</text>')
    o.append(f'<text x="16" y="{(H) / 2}" transform="rotate(-90 16 {H / 2})" text-anchor="middle">{_esc(ylabel)}</text></svg>')
    return "\n".join(o)


def svg_lines(title: str, x: List[float], series: Dict[str, List[float]], xlabel: str = "", ylabel: str = "") -> str:
    W, H, L, R, T, B = 760, 380, 64, 190, 46, 56
    vals = [v for s in series.values() for v in s if v is not None and np.isfinite(v)]
    lo, hi = (min(vals), max(vals)) if vals else (0, 1)
    pad = (hi - lo) * 0.08 or 0.01
    lo, hi = lo - pad, hi + pad
    xl, xh = min(x), max(x)
    px = lambda v: L + (W - L - R) * (v - xl) / ((xh - xl) or 1)  # noqa: E731
    py = lambda v: T + (H - T - B) * (1 - (v - lo) / (hi - lo))  # noqa: E731
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif" font-size="12">',
         f'<rect width="{W}" height="{H}" fill="white"/>', f'<text x="{L}" y="24" font-size="15" font-weight="bold">{_esc(title)}</text>']
    for k in range(6):
        v = lo + (hi - lo) * k / 5
        o.append(f'<line x1="{L}" x2="{W - R}" y1="{py(v):.1f}" y2="{py(v):.1f}" stroke="#e4e4e4"/>'
                 f'<text x="{L - 6}" y="{py(v) + 4:.1f}" text-anchor="end" fill="#555">{v:.3f}</text>')
    for xv in x:
        o.append(f'<text x="{px(xv):.1f}" y="{H - B + 18}" text-anchor="middle">{xv:g}</text>')
    for si, (name, vs) in enumerate(series.items()):
        pts = [(px(a), py(b)) for a, b in zip(x, vs) if b is not None and np.isfinite(b)]
        col = PALETTE[si % len(PALETTE)]
        if len(pts) > 1:
            o.append(f'<polyline fill="none" stroke="{col}" stroke-width="2" points="' + " ".join(f"{a:.1f},{b:.1f}" for a, b in pts) + '"/>')
        o += [f'<circle cx="{a:.1f}" cy="{b:.1f}" r="3.5" fill="{col}"/>' for a, b in pts]
        o.append(f'<rect x="{W - R + 14}" y="{T + si * 20}" width="12" height="12" fill="{col}"/>'
                 f'<text x="{W - R + 32}" y="{T + si * 20 + 11}">{_esc(name)}</text>')
    o.append(f'<text x="{(L + W - R) / 2}" y="{H - 12}" text-anchor="middle">{_esc(xlabel)}</text>')
    o.append(f'<text x="16" y="{H / 2}" transform="rotate(-90 16 {H / 2})" text-anchor="middle">{_esc(ylabel)}</text></svg>')
    return "\n".join(o)


# ------------------------------------------------------------------ bang cho slide
def md_table(df: Optional[pd.DataFrame], nd: int = 3, max_rows: int = 60) -> str:
    if df is None or not len(df):
        return "_(chua co du lieu)_\n"
    d = df.head(max_rows).copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].round(nd)
    cell = lambda v: "" if pd.isna(v) else str(v).replace("|", "\\|").replace("\n", " ")  # noqa: E731
    head = "| " + " | ".join(map(str, d.columns)) + " |\n| " + " | ".join("---" for _ in d.columns) + " |\n"
    return head + "".join("| " + " | ".join(cell(v) for v in r) + " |\n" for r in d.itertuples(index=False)) + \
        (f"\n_({len(df) - max_rows} dong nua trong file CSV)_\n" if len(df) > max_rows else "")


def master_results(root: Path) -> (pd.DataFrame, List[str]):
    fr, missing = [], []
    for src, (rep, _) in SOURCES.items():
        r = read_csv(root, f"{rep}/results.csv")
        if r is None or r.empty:
            missing.append(src)
            continue
        f5 = read_csv(root, f"reports/view1/eval_thresholds/{src}/results_fixed05.csv")
        r = r.assign(source=src, threshold_rule="t_val")
        if f5 is not None and len(f5):
            keep = ["run_id", "eval_split", "subset"] + [c for c in ("macro_f1", "precision", "recall", "f1_pos", "pred_pos_rate")
                                                        if c in f5]
            r = r.merge(f5[keep].rename(columns={c: f"{c}_at05" for c in keep[3:]}), on=["run_id", "eval_split", "subset"], how="left")
        fr.append(r)
    for v in ("v2a", "v2b"):
        for fam in ("mlp", "lr_xgb"):
            r = read_csv(root, f"{NC2}/{v}/{fam}/results.csv")
            if r is None or r.empty:
                missing.append(f"nc_{v}_{fam}")
                continue
            fr.append(r.assign(source=f"negative_control_{v}_{fam}", threshold_rule="fixed_0.5"))
    if not fr:
        return pd.DataFrame(), missing
    m = pd.concat(fr, ignore_index=True, sort=False)
    keys = ["source", "run_id", "set", "protocol", "config", "model", "regime", "label_rate", "seed", "eval_split", "subset",
            "threshold_rule", "threshold"]
    mets = [c for c in ("n", "n_pos", "pos_rate", "pr_auc", "roc_auc", "macro_f1", "precision", "recall", "f1_pos", "ece",
                        "brier", "pred_pos_rate", "macro_f1_at05", "precision_at05", "recall_at05", "f1_pos_at05",
                        "pred_pos_rate_at05", "prior_source", "prior_value", "selected_params", "best_epoch") if c in m]
    return m[[k for k in keys if k in m] + mets], missing


def slide_tables(root: Path) -> Dict[str, pd.DataFrame]:
    T = {}
    rq1, rq2 = read_csv(root, f"{FINAL}/rq1_random_vs_temporal.csv"), read_csv(root, f"{FINAL}/rq2_pn_vs_nnpu.csv")
    if rq1 is not None and len(rq1):
        t = rq1[(rq1.subset == "all") & (rq1.protocol == "temporal")]
        T["s01_overview"] = t[["set", "model", "n_runs", "pr_auc_mean", "pr_auc_std", "roc_auc_mean", "macro_f1_mean",
                               "ece_mean", "brier_mean", "recall_mean", "precision_mean"]].sort_values(["set", "model"])
        T["s08_rq1"] = rq1[rq1.subset == "all"].pivot_table(index=["set", "model"], columns="protocol",
                                                            values=["pr_auc_mean", "macro_f1_mean", "ece_mean"]).round(4)
        T["s08_rq1"].columns = [f"{a}_{b}" for a, b in T["s08_rq1"].columns]
        T["s08_rq1"] = T["s08_rq1"].reset_index()
        if {"pr_auc_mean_random", "pr_auc_mean_temporal"} <= set(T["s08_rq1"].columns):
            T["s08_rq1"]["pr_auc_random_minus_temporal"] = T["s08_rq1"].pr_auc_mean_random - T["s08_rq1"].pr_auc_mean_temporal
    if rq2 is not None and len(rq2):
        t = rq2[rq2.subset == "all"][["set", "label_rate", "regime", "n_runs", "pr_auc_mean", "pr_auc_std", "roc_auc_mean",
                                      "macro_f1_mean", "macro_f1_at05", "ece_mean", "brier_mean", "recall_mean"]]
        b = read_csv(root, f"{FINAL}/bootstrap_pn_vs_nnpu.csv")
        if b is not None and len(b):
            bs = b.groupby(["set", "label_rate", "regime_b", "metric"]).agg(diff_mean=("diff", "mean"),
                                                                            n_ci_excl0=("ci_excludes_0", "sum"),
                                                                            n_seeds=("seed", "nunique")).reset_index()
            bs = bs.pivot_table(index=["set", "label_rate", "regime_b"], columns="metric", values=["diff_mean", "n_ci_excl0"])
            bs.columns = [f"vs_naive_{b_}_{a}" for a, b_ in bs.columns]
            t = t.merge(bs.reset_index().rename(columns={"regime_b": "regime"}), on=["set", "label_rate", "regime"], how="left")
        T["s02_pn_vs_nnpu"] = t.sort_values(["set", "label_rate", "regime"], ascending=[True, False, True])
    ps = read_csv(root, f"{FINAL}/rq2_prior_sensitivity.csv")
    if ps is not None:
        T["s03_prior_sensitivity"] = ps.assign(prior_ratio=ps.prior_value / ps.prior_oracle)
    parts = []
    ao = read_csv(root, "reports/view1/shortcut_age/age_only/results.csv")
    if ao is not None and len(ao):
        a = ao[ao.eval_split == "test"].groupby(["set", "model", "config", "subset"])[["pr_auc", "roc_auc", "macro_f1"]].mean().reset_index()
        parts.append(a.assign(table="age_only"))
    cb = read_csv(root, "reports/view1/shortcut_age/config_by_age.csv")
    if cb is not None and len(cb):
        x = cb[cb.regime == "pn_oracle"][["set", "model", "subset", "pr_auc_full", "pr_auc_no_age", "pr_auc_no_age_rec", "pr_auc_no_time"]]
        parts.append(x.assign(table="config_by_age"))
    pr = read_csv(root, "reports/view1/shortcut_age/h1_age_probe.csv")
    if pr is not None and len(pr):
        parts.append(pr.groupby(["set", "representation"])[["r2_test", "r2_test_P", "r2_test_BE", "auc_ge30d_test"]].mean()
                     .reset_index().assign(table="h1_age_probe"))
    if parts:
        T["s04_age_shortcut"] = pd.concat(parts, ignore_index=True, sort=False)
    parts = []
    m = read_csv(root, "reports/view1/ps/ps_matched_AB.csv")
    if m is not None and len(m):
        parts.append(m.groupby(["model", "config", "metric"])[["A", "B", "B_minus_A", "lo", "hi"]].mean().reset_index()
                     .assign(table="matched_A_vs_B"))
    c = read_csv(root, "reports/view1/ps/ps_cross_set.csv")
    if c is not None and len(c):
        parts.append(c.groupby(["config", "model_set", "feature_set"])[["pr_auc", "roc_auc", "macro_f1", "ece"]].mean()
                     .reset_index().assign(table="cross_set"))
    for fam in ("lr_xgb", "mlp"):
        a = read_csv(root, f"reports/view1/ps/ablation_{fam}/results.csv")
        if a is not None and len(a):
            parts.append(a[a.eval_split == "test"].groupby(["set", "model", "subset"])[["pr_auc", "roc_auc", "macro_f1"]]
                         .mean().reset_index().assign(table=f"ablation_35cols_{fam}"))
    fd = read_csv(root, "reports/view1/ps/ps_feature_delta.csv")
    if fd is not None and len(fd):
        parts.append(fd[fd.indirect_ps_candidate.astype(str) == "True"][["feature", "group", "in_no_age_rec", "sep_A", "sep_B"]]
                     .assign(table="indirect_candidates"))
    if parts:
        T["s05_ps_circularity"] = pd.concat(parts, ignore_index=True, sort=False)
    parts = []
    for fam in ("lr_xgb", "mlp"):
        v1 = read_csv(root, f"reports/view1/negative_control/{fam}/results.csv")
        if v1 is not None and len(v1):
            t = v1[(v1.eval_split == "test") & (v1.subset == "all")].groupby(["model", "set"]).roc_auc.agg(
                n_seeds="count", roc_auc_mean="mean", roc_auc_sd="std", roc_auc_min="min", roc_auc_max="max").reset_index()
            parts.append(t.assign(variant="v1", status="(chan doan: chon theo Val that)"))
    chk = read_csv(root, f"{NC2}/nc_v2_check.csv")
    if chk is not None and len(chk):
        parts.append(chk[["variant", "model", "set", "n_seeds", "roc_auc_mean", "roc_auc_sd", "roc_auc_min", "roc_auc_max",
                          "ci90_low", "ci90_high", "p_one_above_holm", "status", "reason"]])
    if parts:
        T["s06_negative_control"] = pd.concat(parts, ignore_index=True, sort=False)
    pv = read_csv(root, f"{NC2}/v1_vs_v2a_paired.csv")
    if pv is not None and len(pv):
        T["s06b_nc_v1_minus_v2a"] = pv
    rp = read_csv(root, f"{NC2}/replay_check.csv")
    if rp is not None and len(rp):
        T["s06c_replay"] = rp
    h = read_csv(root, "data/processed/view1/h1/h1_index.csv")
    if h is not None and len(h):
        t = h.groupby(["family", "set"]).agg(n_runs=("run_id", "count"), emb_dim=("emb_dim", "max"),
                                             max_alignment_diff=("alignment_max_abs_diff", "max"), n_train=("n_train", "max"),
                                             n_val=("n_val", "max"), n_test=("n_test", "max")).reset_index()
        io = read_csv(root, "data/processed/view1/h1/analysis/insample_vs_oof.csv")
        T["s07_h1"] = t if io is None else pd.concat([t.assign(table="h1_index"), io.assign(table="insample_vs_oof")],
                                                     ignore_index=True, sort=False)
    ci = read_csv(root, CI_OUT)
    if ci is not None and len(ci):
        T["s09_ci"] = ci
    return T


def figures(T: Dict[str, pd.DataFrame], root: Path) -> Dict[str, str]:
    F = {}
    rq2 = read_csv(root, f"{FINAL}/rq2_pn_vs_nnpu.csv")
    if rq2 is not None and len(rq2):
        a = rq2[rq2.subset == "all"]
        for met, lab in (("pr_auc_mean", "PR-AUC"), ("ece_mean", "ECE")):
            groups, ser = [], {"PN-naive": [], "nnPU-oracle": [], "nnPU-est": [], "PN-oracle (c=1)": []}
            for s in ("A", "B", "C"):
                for c in (0.5, 0.25):
                    groups.append(f"{s} c={c}")
                    for k, g in (("PN-naive", "pn_naive"), ("nnPU-oracle", "nnpu_B_oracle"), ("nnPU-est", "nnpu_B_est")):
                        x = a[(a["set"] == s) & np.isclose(a.label_rate, c) & (a.regime == g)][met]
                        ser[k].append(float(x.iloc[0]) if len(x) else np.nan)
                    x = a[(a["set"] == s) & (a.regime == "pn_oracle")][met]
                    ser["PN-oracle (c=1)"].append(float(x.iloc[0]) if len(x) else np.nan)
            lo = (0.8, 1.0) if met == "pr_auc_mean" else None
            F[f"f01_rq2_{met.replace('_mean', '')}"] = svg_bars(f"RQ2: {lab} Test (MLP, no_age_rec, trung binh 3 seed)",
                                                                groups, ser, lab, lo)
    ps = T.get("s03_prior_sensitivity")
    if ps is not None and len(ps):
        x = sorted(set(np.round(ps[ps.prior_source.isin(["sens", "oracle"])].prior_factor, 2)))
        ser = {}
        for s in ("A", "B", "C"):
            g = ps[(ps["set"] == s) & np.isclose(ps.label_rate, 0.5) & ps.prior_source.isin(["sens", "oracle"])]
            ser[f"Set {s}"] = [float(g[np.isclose(g.prior_factor, f)].ece.iloc[0]) if len(g[np.isclose(g.prior_factor, f)]) else np.nan
                               for f in x]
        F["f02_prior_sensitivity_ece"] = svg_lines("Do nhay prior: ECE Test theo he so x pi (c = 0.5, seed 0)", x, ser,
                                                   "he so prior (1 = oracle)", "ECE")
    cb = read_csv(root, "reports/view1/shortcut_age/config_by_age.csv")
    if cb is not None and len(cb):
        g = cb[(cb.model == "mlp") & (cb.regime == "pn_oracle") & (cb.subset == "all")].set_index("set")
        cfgs = ["full", "no_age", "no_age_rec", "no_time"]
        F["f03_config_ablation"] = svg_bars("MLP PN-oracle: PR-AUC Test theo cau hinh dac trung", list(g.index),
                                            {c: [float(g.loc[s, f"pr_auc_{c}"]) for s in g.index] for c in cfgs}, "PR-AUC", (0.8, 1.0))
    ao = read_csv(root, "reports/view1/shortcut_age/age_only/results.csv")
    if ao is not None and len(ao):
        t = ao[(ao.eval_split == "test") & (ao.subset == "all")]
        ser = {f"{m} {c}": [float(t[(t["set"] == s) & (t.model == m) & (t.config == c)].pr_auc.mean()) for s in "ABC"]
               for m in ("lr", "xgb") for c in ("age4", "age_days")}
        F["f04_age_only"] = svg_bars("Age-only baseline: PR-AUC Test (chi dac trung tuoi)", ["A", "B", "C"], ser, "PR-AUC", (0, 1))
    pr = read_csv(root, "reports/view1/shortcut_age/h1_age_probe.csv")
    if pr is not None and len(pr):
        g = pr.groupby(["set", "representation"]).r2_test.mean().unstack()
        F["f05_age_probe"] = svg_bars("Probe tuyen tinh log(1+tuoi): R2 Test", list(g.index),
                                      {c: list(g[c].astype(float)) for c in g.columns}, "R2", (0, 1))
    c = read_csv(root, "reports/view1/ps/ps_cross_set.csv")
    if c is not None and len(c):
        g = c[c.config == "no_age_rec"].groupby(["model_set", "feature_set"]).pr_auc.mean()
        labels = [f"{a} -> {b}" for a, b in g.index]
        F["f06_ps_cross_set"] = svg_bars("PS: ap cheo checkpoint MLP, mo hinh -> dac trung (no_age_rec, Test khop)", labels,
                                         {"PR-AUC": list(g.astype(float))}, "PR-AUC", (0.8, 1.0))
    nc = T.get("s06_negative_control")
    if nc is not None and len(nc):
        groups = [f"{m} {s}" for m in ("lr", "xgb", "mlp") for s in "ABC"]
        ser, err = {}, {}
        for v in ("v1", "v2a", "v2b"):
            g = nc[nc.variant == v].set_index(["model", "set"])
            ser[v] = [float(g.loc[(m, s), "roc_auc_mean"]) if (m, s) in g.index else np.nan for m in ("lr", "xgb", "mlp") for s in "ABC"]
            if v != "v1" and "ci90_low" in g:
                err[v] = [(float(g.loc[(m, s), "ci90_low"]), float(g.loc[(m, s), "ci90_high"])) if (m, s) in g.index else None
                          for m in ("lr", "xgb", "mlp") for s in "ABC"]
        F["f07_negative_control"] = svg_bars("Negative control: ROC-AUC Test trung binh (v2: kem CI90; vung tuong duong 0.45-0.55)",
                                             groups, ser, "ROC-AUC", (0.3, 0.8), err, ref=0.5)
    r1 = T.get("s08_rq1")
    if r1 is not None and len(r1) and "pr_auc_random_minus_temporal" in r1:
        groups = [f"{r.model} {r.set}" for r in r1.itertuples()]
        F["f08_rq1"] = svg_bars("RQ1: PR-AUC Test, random vs temporal (PN-oracle, no_age_rec)", groups,
                                {"random": list(r1.pr_auc_mean_random), "temporal": list(r1.pr_auc_mean_temporal)}, "PR-AUC", (0.8, 1.0))
    ci = T.get("s09_ci")
    if ci is not None and len(ci):
        x = ci[(ci.metric == "pr_auc") & (ci.subset == "all") & (np.isclose(ci.label_rate, 1.0) | np.isclose(ci.label_rate, 0.5))]
        x = x[x.regime.isin(["pn_oracle", "pn_naive", "nnpu_B_oracle"])]
        groups = [f"{r.model} {r.regime} c{r.label_rate:g}" for r in x[x["set"] == "A"].itertuples()]
        ser, err = {}, {}
        for s in "ABC":
            g = x[x["set"] == s].set_index(["model", "regime", "label_rate"])
            keys = [(r.model, r.regime, r.label_rate) for r in x[x["set"] == "A"].itertuples()]
            ser[f"Set {s}"] = [float(g.loc[k, "estimate"]) if k in g.index else np.nan for k in keys]
            err[f"Set {s}"] = [(float(g.loc[k, "ci_lo"]), float(g.loc[k, "ci_hi"])) if k in g.index else None for k in keys]
        F["f09_ci_pr_auc"] = svg_bars("PR-AUC Test kem CI 95% bootstrap theo nhom (trung binh qua seed)", groups, ser,
                                      "PR-AUC", (0.7, 1.0), err)
    return F


def report_markdown(T, crit: pd.DataFrame, F: Dict[str, str], missing: List[str]) -> (str, str):
    n = crit.status.value_counts()
    counts = ", ".join(f"{k} {int(n.get(k, 0))}" for k in ("PASS", "WARN", "FAIL", "NOT_RUN"))
    finding = crit.set_index("id").finding
    reason = crit.set_index("id").reason
    open_items = crit[crit.status != "PASS"]
    rep = [f"# View 1 - Bao cao ket qua", "", f"Tao tu dong luc {store.now_utc()} boi report_view1.py. Moi so lieu lay tu file CSV "
           f"trong thu muc nay (khong nhap tay).", "", f"**Trang thai 21 tieu chi:** {counts}.", "",
           "**Chua hoan tat (khong PASS):**", ""]
    rep += [f"- Tieu chi {r.id} ({r.criterion}): {r.status} - {r.reason}" for r in open_items.itertuples()] or ["- (khong co)"]
    rep += ["", "_Tieu chi 21 giu WARN cho toi khi partner xac nhan hop dong h1; h1 chua duoc tuyen bo san sang cho Fusion._", ""]
    if missing:
        rep += [f"_Nguon chua co ket qua (bo qua trong master_results): {', '.join(missing)}_", ""]
    sec = [("1. Tong quan PN-oracle (Test, temporal, no_age_rec)", "s01_overview", None),
           ("2. RQ2 - PN-oracle, PN-naive, nnPU", "s02_pn_vs_nnpu", 2), ("3. Prior va do nhay prior", "s03_prior_sensitivity", 3),
           ("4. Duong tat tuoi vi", "s04_age_shortcut", 5), ("5. PS circularity", "s05_ps_circularity", 10),
           ("6. Negative control v1 / v2", "s06_negative_control", 15), ("7. Bieu dien h1", "s07_h1", 16),
           ("8. RQ1 - random vs temporal", "s08_rq1", 13), ("9. CI bootstrap metric chinh", "s09_ci", 14)]
    for title, key, cid in sec:
        rep += [f"## {title}", ""]
        if cid:
            rep += [f"Phat hien (tu tieu chi {cid}): {finding.get(cid, '')}", ""]
        df = T.get(key)
        if key == "s09_ci" and df is not None:
            df = df[(df.subset == "all") & df.metric.isin(["pr_auc", "macro_f1_tval", "ece"])]
        rep += [md_table(df, max_rows=40), f"File: `{key}.csv`", ""]
    rep += ["## 10. Doi chieu 21 tieu chi", "", md_table(crit[["id", "criterion", "kind", "status", "finding", "reason"]], max_rows=21),
            "## 11. Gioi han can neu", "",
            "- Nhan DaaS lan tu tap hat giong: gia dinh SCAR khong thoa hoan toan; prior Elkan-Noto bi lech (tieu chi 3).",
            "- Thong tin tuoi con trong cac dac trung con lai; bo dac trung tuoi khong loai duoc thong tin tuoi (tieu chi 5, 8).",
            "- Set B giam nhung khong loai bo hoan toan PS circularity (tieu chi 9-11).",
            "- Negative control xao nhan chi phat hien ro ri nhan qua pipeline, khong phat hien dac trung tu ma hoa nhan.",
            "- Chua lam: hieu chinh xac suat sau huan luyen, suy giam theo thang Test, chia theo nhom operator, U khop tuoi.",
            f"- Cac tieu chi chua PASS: {', '.join(str(i) for i in open_items.id)}.", "",
            "## Bieu do", ""] + [f"- `figures/{k}.svg`" for k in F]
    slides = [("Bai toan va benchmark", "DaaS P vs BE, Set A/B/C, split thoi gian", "s01_overview.csv", None),
              ("Thiet ke View 1", "62 dac trung, 4 cau hinh; no_age_rec 55 cot; MLP 55-128-64(h1)-1", "", None),
              ("Giao thuc va chong ro ri", "Preprocessor chi fit Train; Test danh gia 1 lan; SHA256 du lieu bao ve", "criteria_21.csv", 19),
              ("RQ1: random vs temporal", finding.get(13, ""), "s08_rq1.csv; figures/f08_rq1.svg", 13),
              ("RQ2: PN vs nnPU (xep hang)", finding.get(2, ""), "s02_pn_vs_nnpu.csv; figures/f01_rq2_pr_auc.svg", 2),
              ("Prior thuc te", finding.get(3, ""), "s03_prior_sensitivity.csv; figures/f02_prior_sensitivity_ece.svg", 3),
              ("Hieu chuan va nguong 0.5", finding.get(4, ""), "figures/f01_rq2_ece.svg", 4),
              ("Duong tat tuoi vi", f"{finding.get(5, '')} | {finding.get(8, '')}", "s04_age_shortcut.csv; figures/f04_age_only.svg; f05_age_probe.svg", 5),
              ("PS circularity", f"{finding.get(9, '')} | {finding.get(10, '')}", "s05_ps_circularity.csv; figures/f06_ps_cross_set.svg", 9),
              ("Set C", finding.get(12, ""), "s05_ps_circularity.csv; s09_ci.csv", 12),
              ("Negative control", finding.get(15, ""), "s06_negative_control.csv; figures/f07_negative_control.svg", 15),
              ("Bieu dien h1", f"{finding.get(16, '')} | {reason.get(21, '')}", "s07_h1.csv", 16),
              ("Bang 21 tieu chi", counts, "criteria_21.md", None),
              ("Gioi han va viec tiep theo", "Xem muc 11 VIEW1_REPORT.md; hop dong h1 voi partner", "VIEW1_REPORT.md", 21)]
    out = ["# De cuong slide bao cao View 1", "", f"Tao tu dong luc {store.now_utc()}; so lieu lay tu CSV trong thu muc report.", ""]
    for i, (t, msg, src, cid) in enumerate(slides, 1):
        st = f" [tieu chi {cid}: {crit.set_index('id').status.get(cid)}]" if cid else ""
        out += [f"## Slide {i}. {t}{st}", "", f"- Thong diep: {msg}", f"- Nguon: {src}" if src else "- Nguon: docs/VIEW1_FEATURE_SPEC.md", ""]
    return "\n".join(rep), "\n".join(out)


def build(root: Path, log=print) -> int:
    root = Path(root)
    out = root / REPORT
    crit = read_csv(root, f"{FINAL}/success_criteria.csv")
    if crit is None or len(crit) != 21 or "kind" not in crit:
        log("[CRITICAL] can chay summarize_view1 --final (ban moi, 21 tieu chi co cot kind) truoc khi build")
        return 2
    master, missing = master_results(root)
    T = slide_tables(root)
    F = figures(T, root)
    rep_md, slide_md = report_markdown(T, crit, F, missing)
    files = {"master_results.csv": master, "criteria_21.csv": crit, **{f"{k}.csv": v for k, v in T.items()}}
    written = []
    for name, df in files.items():
        if df is not None and len(df):
            store.write_csv(out / name, df)
            written.append(name)
    store.write_text(out / "criteria_21.md", "# 21 tieu chi nghiem thu View 1\n\n" +
                     md_table(crit[["id", "criterion", "kind", "status", "evidence", "finding", "reason"]], max_rows=21))
    for k, svg in F.items():
        store.write_text(out / "figures" / f"{k}.svg", svg)
    store.write_text(out / "VIEW1_REPORT.md", rep_md)
    store.write_text(out / "SLIDE_OUTLINE.md", slide_md)
    inputs = sorted({p for p in [f"{FINAL}/{x}" for x in ("success_criteria.csv", "rq1_random_vs_temporal.csv", "rq2_pn_vs_nnpu.csv",
                                                           "rq2_prior_sensitivity.csv", "bootstrap_pn_vs_nnpu.csv",
                                                           "generalization_summary.csv", "ci_main_metrics.csv")]
                     if (root / p).exists()})
    outs = sorted(p.relative_to(root).as_posix() for p in out.rglob("*") if p.is_file() and p.name != "build_manifest.json")
    from src.view1_account.train_baselines import git_commit
    man = {"created_utc": store.now_utc(), "git_commit": git_commit(), "criteria_counts": crit.status.value_counts().to_dict(),
           "missing_sources": missing, "inputs": {p: store.sha256_file(root / p) for p in inputs},
           "outputs": {p: store.sha256_file(root / p) for p in outs}}
    store.write_json(out / "build_manifest.json", man)
    log(f"[OK] {len(written)} CSV, {len(F)} bieu do, VIEW1_REPORT.md, SLIDE_OUTLINE.md -> {REPORT}")
    if missing:
        log(f"[WARN] nguon chua co ket qua: {missing}")
    return 0


def verify(root: Path, log=print) -> pd.DataFrame:
    root = Path(root)
    out = root / REPORT
    rows = []

    def chk(name, ok, detail=""):
        rows.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": detail})

    man = read_json(root, f"{REPORT}/build_manifest.json")
    chk("build_manifest.json ton tai", man is not None)
    if man is None:
        return pd.DataFrame(rows)
    for p, h in man["outputs"].items():
        f = root / p
        chk(f"sha256 {p}", f.exists() and store.sha256_file(f) == h, "" if f.exists() else "khong ton tai")
    for p, h in man["inputs"].items():
        f = root / p
        chk(f"dau vao khong doi {p}", f.exists() and store.sha256_file(f) == h)
    cr = read_csv(root, f"{REPORT}/criteria_21.csv")
    chk("criteria_21: 21 dong, id 1..21, trang thai hop le", cr is not None and sorted(cr.id) == list(range(1, 22))
        and set(cr.status) <= STATUSES, "" if cr is None else cr.status.value_counts().to_dict().__repr__())
    if cr is not None:
        chk("tieu chi 21 khong PASS khi chua co xac nhan partner", cr.set_index("id").status.get(21) != "PASS")
        bad = cr[(cr.status == "PASS") & (cr.finding.fillna("").str.len() == 0) & (cr.id != 21)]
        chk("moi tieu chi PASS deu co so lieu (finding)", bad.empty, ",".join(map(str, bad.id)))
    fin = read_csv(root, f"{FINAL}/success_criteria.csv")
    chk("criteria_21 trung success_criteria.csv", fin is not None and cr is not None and fin.equals(cr))
    for f in sorted((out / "figures").glob("*.svg")):
        try:
            ET.parse(f)
            chk(f"SVG hop le {f.name}", True)
        except ET.ParseError as e:
            chk(f"SVG hop le {f.name}", False, str(e))
    for f in sorted(out.glob("*.csv")):
        d = pd.read_csv(f)
        chk(f"CSV khong rong {f.name}", len(d) > 0, f"{len(d)} dong")
    for f in ("VIEW1_REPORT.md", "SLIDE_OUTLINE.md", "criteria_21.md"):
        t = (out / f).read_text(encoding="utf-8") if (out / f).exists() else ""
        chk(f"{f} ton tai va khong rong", len(t) > 200)
    sl = (out / "SLIDE_OUTLINE.md").read_text(encoding="utf-8") if (out / "SLIDE_OUTLINE.md").exists() else ""
    chk("de cuong co 14 slide", sl.count("## Slide ") == 14)
    ms = read_csv(root, f"{REPORT}/master_results.csv")
    chk("master_results khong trung (nguon, run, split, subset)", ms is not None and
        not ms.duplicated(["source", "run_id", "eval_split", "subset"]).any())
    ci = read_csv(root, CI_OUT)
    if ci is not None and len(ci):
        chk("CI: ci_lo <= estimate <= ci_hi (khi n_runs = 1)",
            ((ci.n_runs > 1) | ((ci.ci_lo <= ci.estimate + 1e-12) & (ci.estimate <= ci.ci_hi + 1e-12))).all())
        chk("CI: >= 95% mau bootstrap hop le", (ci.n_boot_valid >= 0.95 * ci.n_boot).all())
    return pd.DataFrame(rows)


def main(argv=None, root: Path = ROOT) -> int:
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["ci", "build", "verify"])
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args(argv)
    root = Path(root)
    if a.command == "ci":
        df = compute_ci(root, a.n_boot)
        if df.empty:
            print("[SKIP] khong co predictions de tinh CI")
            return 0
        p = root / CI_OUT
        if p.exists():
            from src.view1_account.summarize_view1 import write_versioned
            write_versioned(p, df, root / FINAL / "archive" / store.now_utc().replace(":", "").replace("-", "")[:15])
        else:
            store.write_csv(p, df)
        print(f"[OK] {len(df)} dong CI ({df.groupby(['source', 'model', 'set', 'regime', 'label_rate']).ngroups} o) -> {CI_OUT}")
        return 0
    if a.command == "build":
        return build(root)
    v = verify(root)
    store.write_csv(root / REPORT / "verify_report.csv", v)
    with pd.option_context("display.width", 200, "display.max_colwidth", 80):
        print(v[v.status != "PASS"].to_string(index=False) if (v.status != "PASS").any() else "")
    print(f"[{'FAIL' if (v.status != 'PASS').any() else 'PASS'}] verify: {int((v.status == 'PASS').sum())}/{len(v)} kiem tra dat")
    return 1 if (v.status != "PASS").any() else 0


if __name__ == "__main__":
    raise SystemExit(main())
