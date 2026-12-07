"""
Huan luyen MLP-nnPU cho View 1. Co resume, khoa, dau van tay (exp_runner).

GIAO THUC CHUNG (2026-12-07, dong bo View 2 / Fusion): phuong an A (U = {s = 0}) voi prior 'formula'
  pi_U = (1 - c) pi / (1 - c pi), pi = n_P / n Train  -> --prior-mode A (mac dinh --prior-source formula)
  Ket qua phuong an B (U = toan Train, pi = n_P / n) DA FREEZE, giu nguyen lam phan tich; thu muc rieng.
  Ma tran chinh A: 3 set x c {0.5, 0.25} x seed {0, 1, 2} x prior formula = 18 run (luoi 8 to hop).
  Tuy chon A: --prior-source est (Elkan-Noto, pi_U_hat), sens (he so x formula), oracle (pi_U theo so dem).

Ma tran (temporal, no_age_rec):
  chinh  : 3 set x c {0.5, 0.25} x seed {0, 1, 2} x prior {oracle, est}            = 36 run
  do nhay: 3 set x c {0.5, 0.25} x seed 0 x he so {0.5, 0.75, 1.25, 1.5} * oracle  = 24 run
  pilot  : Set B, c 0.5, seed 0, prior {oracle, est} (2 run, thuoc ma tran chinh -> resume bo qua sau)
  P0     : Set B, c 1, seed 0: nnpu / upu / bce tren CUNG vong huan luyen (thu muc rieng *_p0) + p0_check.csv
  smoke  : Set B, c 0.5, seed 0, oracle, 2 to hop, 40 epoch (thu muc rieng *_smoke) + bang kiem tra
Nhan Train CHI tu PU mask (train_mlp.resolve_run_labels, temporal). Val/Test tu y_eval.
Prior oracle tu so dem tong hop (prior.py); prior est chi tu s (Elkan-Noto, cross-fit tren Train).
Chon to hop theo PR-AUC Val; nguong theo Macro-F1 Val; Test danh gia mot lan.
Nguong co dinh 0.5: tinh boi eval_thresholds.py tu predictions (cung cach cho PN va nnPU).

Chay:  python -m src.view1_account.train_nnpu --prior-mode B --device cuda --plan-only
       python -m src.view1_account.train_nnpu --prior-mode B --device cuda --smoke
       python -m src.view1_account.train_nnpu --prior-mode B --device cuda --pilot
       python -m src.view1_account.train_nnpu --prior-mode B --device cuda --p0-check
       python -m src.view1_account.train_nnpu --prior-mode B --device cuda --prior-source oracle est
       python -m src.view1_account.train_nnpu --prior-mode B --device cuda --prior-source sens --seeds 0
       python -m src.view1_account.train_nnpu --prior-mode A --device cuda --plan-only     # giao thuc chung
       python -m src.view1_account.train_nnpu --prior-mode A --device cuda                 # 18 run formula
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.view1_account import mlp as MLP  # noqa: E402  (dat CUBLAS_WORKSPACE_CONFIG truoc khi khoi tao CUDA)
from src.view1_account import exp_runner as ER  # noqa: E402
from src.view1_account import metrics as M  # noqa: E402
from src.view1_account import nnpu as NN  # noqa: E402
from src.view1_account import prior as PR  # noqa: E402
from src.view1_account import protocol as PC  # noqa: E402
from src.view1_account import run_store as store  # noqa: E402
from src.view1_account import spec  # noqa: E402
from src.view1_account import train_mlp as T  # noqa: E402
from src.view1_account.preprocess import Preprocessor  # noqa: E402

MODEL = "mlp_nnpu"
ARCHITECTURE = T.ARCHITECTURE
RATES, SEEDS = (0.5, 0.25), (0, 1, 2)
SENS_FACTORS = (0.5, 0.75, 1.25, 1.5)
QUICK_GRID = [NN.NNPU_GRID[0], NN.NNPU_GRID[-1]]
QUICK_CFG = MLP.TrainConfig(max_epochs=40, patience=10)
P0_MODES = {"p0_nnpu": "nnpu", "p0_upu": "upu", "p0_bce": "bce"}
PRIOR_SOURCES = ("oracle", "est", "sens", "formula")
MAIN_SOURCES = {"A": ("formula",), "B": ("oracle", "est")}       # nguon prior cua ma tran chinh theo phuong an
FROZEN_B_DIRS = ("reports/view1/mlp_nnpu_B", "data/processed/view1/mlp_nnpu_B",
                 "reports/view1/mlp_nnpu_B_p0", "data/processed/view1/mlp_nnpu_B_p0",
                 "reports/view1/mlp_nnpu_B_smoke", "data/processed/view1/mlp_nnpu_B_smoke")


def dirs(prior_mode: str, kind: str = "main"):
    suf = {"main": "", "smoke": "_smoke", "p0": "_p0"}[kind]
    return f"reports/view1/mlp_nnpu_{prior_mode}{suf}", f"data/processed/view1/mlp_nnpu_{prior_mode}{suf}"


def regime_name(prior_mode: str, source: str, factor: float = 1.0) -> str:
    return f"nnpu_{prior_mode}_sens{factor:g}" if source == "sens" else f"nnpu_{prior_mode}_{source}"


def plan_nnpu(prior_mode, sets, configs, rates, seeds, sources, factors=SENS_FACTORS) -> List[ER.RunSpec]:
    runs = []
    for s in sets:
        for cfg in configs:
            for r in rates:
                if prior_mode == "A" and np.isclose(r, 1.0):
                    raise ValueError("phuong an A suy bien khi c = 1 (pi_U = 0)")
                if "formula" in sources and prior_mode != "A":
                    raise ValueError("prior 'formula' chi dung voi phuong an A (U = {s = 0})")
                for sd in seeds:
                    for src in sources:
                        for f in (factors if src == "sens" else (1.0,)):
                            runs.append(ER.RunSpec(set=s, config=cfg, model=MODEL, regime=regime_name(prior_mode, src, f),
                                                   label_rate=float(r), seed=int(sd),
                                                   extra={"prior_source": src, "prior_factor": float(f), "loss_mode": "nnpu"}))
    return runs


def plan_p0(prior_mode: str) -> List[ER.RunSpec]:
    return [ER.RunSpec(set="B", config=spec.PRIMARY_CONFIG, model=MODEL, regime=f"{k}_{prior_mode}_oracle" if k != "p0_bce" else k,
                       label_rate=1.0, seed=0, extra={"prior_source": "oracle", "prior_factor": 1.0, "loss_mode": m})
            for k, m in P0_MODES.items()]


def expected_main(prior_mode: str) -> List[ER.RunSpec]:
    if prior_mode == "A":                                   # giao thuc chung: chi prior formula la ma tran chinh
        return plan_nnpu("A", ["A", "B", "C"], [spec.PRIMARY_CONFIG], RATES, SEEDS, list(MAIN_SOURCES["A"]))
    return (plan_nnpu(prior_mode, ["A", "B", "C"], [spec.PRIMARY_CONFIG], RATES, SEEDS, ["oracle", "est"])
            + plan_nnpu(prior_mode, ["A", "B", "C"], [spec.PRIMARY_CONFIG], RATES, (0,), ["sens"]))


def fingerprint(prior_mode, grid, tcfg, device, info, quick) -> Dict:
    fp = {"model": MODEL, "architecture": ARCHITECTURE, "loss": "logistic", "beta": NN.BETA, "gamma": NN.GAMMA,
          "prior_mode": prior_mode, "grid": grid, "train_config": MLP.train_config_dict(tcfg),
          "batching": "stratified L/U", "missing_indicators": False, "feature_spec_version": spec.VERSION,
          "prior_estimator": PR.ESTIMATOR_CONFIG, "device": device, "torch": info.get("torch"), "quick": bool(quick)}
    if prior_mode == "A":                                   # B giu nguyen dau van tay cu (ket qua da freeze)
        fp["prior_protocol"] = PC.describe()["nnpu"]
    return fp


# ------------------------------------------------------------------ prior cua mot run
def resolve_prior(sd, r: ER.RunSpec, lab, cols, prior_mode: str, root: Path, out_dir: Path) -> Dict:
    n, n_l = len(lab.s_train), int(lab.s_train.sum())
    orc = PR.oracle_prior(root, r.set, r.label_rate, lab.mask_seed, n, n_l, prior_mode)
    src, f = r.extra["prior_source"], float(r.extra.get("prior_factor", 1.0))
    info = {"prior_mode": prior_mode, "prior_source": src, "prior_factor": f, "prior_oracle": orc["prior"],
            "prior_counts_source": orc["source"]}
    base = orc["prior"]
    if prior_mode == "A":                                    # giao thuc chung: moc la cong thuc pi_U
        fm = PR.formula_prior(root, r.set, r.label_rate, lab.mask_seed, n, n_l, "A")
        base = fm["prior"]
        info.update({"prior_formula": fm["prior"], "pi_full": fm["pi_full"], "c_nominal": fm["c_nominal"],
                     "c_effective": fm["c_effective"], "prior_formula_minus_counts": fm["prior_formula_minus_counts"],
                     "n_train_counts": fm["n"], "n_p_train_counts": fm["n_p"], "n_l_train_counts": fm["n_l"]})
    if src == "oracle":
        info["prior_value"] = orc["prior"]
    elif src == "formula":
        if prior_mode != "A":
            raise ValueError("prior 'formula' chi dung voi phuong an A")
        info["prior_value"] = base
    elif src == "sens":
        info["prior_value"] = float(np.clip(base * f, 0.01, 0.99))
    elif src == "est":
        p = out_dir / "priors" / f"set_{r.set}" / f"{r.config}_c{r.label_rate}_s{r.seed}.json"
        if p.exists():
            est = store.read_json(p)
        else:
            tr = lab.train_ids
            est = PR.estimate_prior_elkan_noto(sd.X.loc[tr], lab.s_train, sd.meta.group_id.loc[tr], cols, prior_mode, seed=r.seed)
            store.write_json(p, est)
        info.update({"prior_value": est["prior"], "est_c_hat": est["c_hat"], "est_pi_hat": est["pi_hat"],
                     "est_pi_U_hat": est["pi_U_hat"]})
    else:
        raise ValueError(src)
    return info


# ------------------------------------------------------------------ mot run
def run_one_nnpu(sd, cols, lab, seed, device, grid, tcfg, prior, prior_mode, loss_mode, beta=NN.BETA, gamma=NN.GAMMA):
    pre = Preprocessor(cols, mode="linear").fit(sd.X.loc[lab.train_ids])
    in_cols = T.input_columns(pre)
    Xtr, Xva, Xte = (T.model_matrix(pre, sd.X.loc[i], in_cols) for i in (lab.train_ids, lab.val_ids, lab.test_ids))
    s = MLP.check_labels(lab.s_train.to_numpy(), "s_train")
    yva = MLP.check_labels(lab.y_val.to_numpy(), "y_val")
    yte = MLP.check_labels(lab.y_test.to_numpy(), "y_test", need_both=False)
    search, best = [], None
    for k, params in enumerate(grid):
        fit = NN.fit_nnpu(Xtr, s, Xva, yva, params, seed, prior, device, tcfg, prior_mode, loss_mode, beta, gamma)
        search.append({"grid_index": k, "params": json.dumps(params), "val_pr_auc": fit.best_val_pr_auc,
                       "best_epoch": fit.best_epoch, "epochs_run": fit.epochs_run, "stopped_early": fit.stopped_early,
                       "n_ascent_total": fit.n_ascent_total, "seconds": round(fit.seconds, 3)})
        if best is None or fit.best_val_pr_auc > best[0].best_val_pr_auc + 1e-12:
            best = (fit, k, params)
    fit, k, params = best
    pva, pte = MLP.predict_proba(fit.model, Xva), MLP.predict_proba(fit.model, Xte)
    thr, val_f1 = M.best_threshold(yva, pva)
    return {"fit": fit, "params": params, "grid_index": k, "threshold": thr, "val_macro_f1_at_thr": val_f1,
            "pva": pva, "pte": pte, "yva": yva, "yte": yte, "pre": pre, "input_columns": in_cols, "search": search,
            "n_train": len(lab.train_ids), "n_train_pos_observed": int(s.sum()),
            "val_pr_auc_recheck": M.pr_auc(yva, pva)}


def make_train_fn(prior_mode: str, grid, tcfg, device: str, info: Dict):
    def fn(sd, r: ER.RunSpec, out_dir: Path, root: Path):
        cols = spec.feature_names(r.config)
        lab = T.resolve_run_labels(sd, "temporal", "pn_oracle" if np.isclose(r.label_rate, 1.0) else "pn_naive",
                                   r.label_rate, r.seed)
        pinfo = resolve_prior(sd, r, lab, cols, prior_mode, root, out_dir)
        loss_mode = r.extra.get("loss_mode", "nnpu")
        out = run_one_nnpu(sd, cols, lab, r.seed, device, grid, tcfg, pinfo["prior_value"], prior_mode, loss_mode)
        fit = out["fit"]
        ck = out_dir / "checkpoints" / f"set_{r.set}" / f"{r.slug}.pt"
        meta = {**r.as_run(), **pinfo, "mask_seed": lab.mask_seed, "loss_mode": loss_mode, "beta": NN.BETA,
                "gamma": NN.GAMMA, "feature_spec_version": spec.VERSION, "feature_columns": list(cols),
                "input_columns": out["input_columns"], "use_missing_indicators": False,
                "preprocessor": out["pre"].to_dict(), "params": out["params"], "grid_index": out["grid_index"],
                "threshold": out["threshold"], "best_epoch": fit.best_epoch, "epochs_run": fit.epochs_run,
                "best_val_pr_auc": fit.best_val_pr_auc, "n_ascent_total": fit.n_ascent_total,
                "n_train": out["n_train"], "n_train_pos_observed": out["n_train_pos_observed"],
                "train_config": MLP.train_config_dict(tcfg), "device": device, "torch": info,
                "created_utc": store.now_utc()}
        MLP.save_checkpoint(ck, fit.model, meta)
        base = {**r.as_run(), **pinfo, "loss_mode": loss_mode, "beta": NN.BETA, "gamma": NN.GAMMA,
                "mask_seed": lab.mask_seed, "n_features": len(cols), "input_dim": len(out["input_columns"]),
                "selected_params": json.dumps(out["params"]), "grid_index": out["grid_index"],
                "threshold": out["threshold"], "val_macro_f1_at_thr": out["val_macro_f1_at_thr"],
                "best_epoch": fit.best_epoch, "epochs_run": fit.epochs_run, "n_ascent_total": fit.n_ascent_total,
                "n_train": out["n_train"], "n_train_pos_observed": out["n_train_pos_observed"], "device": device,
                "checkpoint": ER.rel(ck, root)}
        rows = ER.eval_rows(sd, out["yva"], out["pva"], out["yte"], out["pte"], out["threshold"], lab.val_ids, lab.test_ids)
        parts = {"results": ER.ordered(pd.DataFrame([{**base, **x} for x in rows])),
                 "search": pd.DataFrame([{"run_id": r.run_id, **x} for x in out["search"]]),
                 "history": pd.DataFrame([{"run_id": r.run_id, **h} for h in fit.history]),
                 "preds": ER.preds_frame(lab.val_ids, lab.test_ids, out["pva"], out["pte"], out["threshold"], r.run_id)}
        te = [x for x in rows if x["eval_split"] == "test" and x["subset"] == "all"][0]
        return {"parts": parts, "checkpoint": ck, "extra": {"device": device, "prior_value": pinfo["prior_value"]},
                "line": (f"prior={pinfo['prior_value']:.4f} ep={fit.best_epoch}/{fit.epochs_run} asc={fit.n_ascent_total} "
                         f"test macroF1={te['macro_f1']:.3f} PR-AUC={te['pr_auc']:.3f}")}
    return fn


# ------------------------------------------------------------------ P0 va smoke
def p0_report(root: Path, prior_mode: str) -> int:
    rep, dat = (Path(root) / d for d in dirs(prior_mode, "p0"))
    res_p = rep / "results.csv"
    if not res_p.exists():
        print("[CRITICAL] chua co ket qua P0")
        return 2
    res = pd.read_csv(res_p)
    srch = pd.read_csv(rep / "hparam_search.csv")
    preds = pd.read_parquet(dat / "predictions_set_B.parquet")
    ids = {m: r.run_id for r in plan_p0(prior_mode) for m in [r.extra["loss_mode"]]}
    if set(ids.values()) - set(res.run_id):
        print("[CRITICAL] thieu run P0")
        return 2
    P = {m: preds[preds.run_id == rid].sort_values(["split", "sample_id"]).prob.to_numpy() for m, rid in ids.items()}
    S = {m: srch[srch.run_id == rid].sort_values("grid_index") for m, rid in ids.items()}
    v = lambda m: res[(res.run_id == ids[m]) & (res.eval_split == "val") & (res.subset == "all")].iloc[0]  # noqa: E731
    asc_all = int(S["nnpu"].n_ascent_total.sum())
    d_upu = float(np.abs(P["nnpu"] - P["upu"]).max())
    d_bce_pr = float(abs(v("nnpu").pr_auc - v("bce").pr_auc))
    # dai so tren du lieu that: R_B(c=1) toan Train == BCE trung binh (pos_weight = 1)
    import torch
    from src.view1_account.train_baselines import SetData
    model, pre, cols, meta = T.load_run_checkpoint(dat / "checkpoints" / "set_B" / f"{ER.run_slug(ids['nnpu'])}.pt")
    sd = SetData("B", root)
    lab = T.resolve_run_labels(sd, "temporal", "pn_oracle", 1.0, 0)
    X = torch.from_numpy(T.model_matrix(pre, sd.X.loc[lab.train_ids], cols))
    s = torch.from_numpy(lab.s_train.to_numpy().astype(np.float32))
    with torch.no_grad():
        z = model(X).double()
        r_pos, r_neg = NN.risk_terms(z, s.double(), float(meta["prior_value"]), prior_mode)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(z, s.double())
    alg = float(abs((r_pos + r_neg) - bce))
    checks = [
        {"check": "dai so: R_B(c=1) toan Train = BCE pos_weight=1", "value": alg, "pass_if": "<= 1e-10",
         "status": "PASS" if alg <= 1e-10 else "FAIL"},
        {"check": "so buoc di nguoc cua P0 (moi to hop)", "value": asc_all, "pass_if": "ghi lai", "status": "INFO"},
        {"check": "P0 vs C0a (upu): max |delta prob|", "value": d_upu,
         "pass_if": "= 0 khi khong co buoc di nguoc",
         "status": ("PASS" if d_upu == 0.0 else "FAIL") if asc_all == 0 else ("WARN" if d_upu > 0 else "PASS")},
        {"check": "P0 vs C0b (bce): |delta PR-AUC Val|", "value": d_bce_pr, "pass_if": "<= 0.01",
         "status": "PASS" if d_bce_pr <= 0.01 else "WARN"},
        {"check": "P0 vs C0b: cung to hop duoc chon", "value": int(v("nnpu").selected_params == v("bce").selected_params),
         "pass_if": "ghi lai", "status": "INFO"},
    ]
    store.write_csv(rep / "p0_check.csv", pd.DataFrame(checks))
    for c in checks:
        print(f"  [{c['status']:<4}] {c['check']}: {c['value']}")
    return 1 if any(c["status"] == "FAIL" for c in checks) else 0


def smoke_checks(root: Path, prior_mode: str, device: str) -> int:
    from src.view1_account.train_baselines import SetData
    rep, dat = (Path(root) / d for d in dirs(prior_mode, "smoke"))
    res = pd.read_csv(rep / "results.csv")
    hist = pd.read_csv(rep / "training_history.csv")
    preds = pd.read_parquet(dat / "predictions_set_B.parquet")
    r = plan_nnpu(prior_mode, ["B"], [spec.PRIMARY_CONFIG], [0.5], [0],
                  ["formula"] if prior_mode == "A" else ["oracle"])[0]
    sd = SetData("B", root)
    lab = T.resolve_run_labels(sd, "temporal", "pn_naive", 0.5, 0)
    model, pre, cols, meta = T.load_run_checkpoint(dat / "checkpoints" / "set_B" / f"{r.slug}.pt", device)
    Xva = T.model_matrix(pre, sd.X.loc[lab.val_ids], cols)
    p_saved = preds[(preds.run_id == r.run_id) & (preds.split == "val")].set_index("sample_id").loc[lab.val_ids, "prob"].to_numpy()
    p_re = MLP.predict_proba(model, Xva)
    Xtr = T.model_matrix(pre, sd.X.loc[lab.train_ids], cols)
    s = lab.s_train.to_numpy()
    a = NN.fit_nnpu(Xtr, s, Xva, lab.y_val.to_numpy(), QUICK_GRID[0], 0, meta["prior_value"], device, QUICK_CFG, prior_mode)
    b = NN.fit_nnpu(Xtr, s, Xva, lab.y_val.to_numpy(), QUICK_GRID[0], 0, meta["prior_value"], device, QUICK_CFG, prior_mode)
    d_rep = float(np.abs(MLP.predict_proba(a.model, Xva) - MLP.predict_proba(b.model, Xva)).max())
    H = MLP.embed(model, Xva)
    n_l, n_u = int(s.sum()), int((s == 0).sum())
    checks = [
        ("nhan Train tu mask", n_l == meta["n_train_pos_observed"], f"n_L={n_l}, khong nhan={n_u}"),
        (("prior oracle hop le", 0 < meta["prior_value"] < 1, f"{meta['prior_value']:.4f} ({meta['prior_counts_source']})")
         if prior_mode == "B" else
         ("prior formula hop le", 0 < meta["prior_value"] < 1,
          f"{meta['prior_value']:.4f} (formula; lech so dem {meta.get('prior_formula_minus_counts', float('nan')):+.2e})")),
        ("rui ro huu han", bool(np.isfinite(hist[["full_r_pos", "full_r_neg", "full_risk_nnpu"]]).all().all()), ""),
        ("rui ro nnPU >= 0", bool((hist.full_risk_nnpu >= -1e-12).all()), f"so buoc di nguoc: {int(hist.n_ascent.sum())}"),
        ("xac suat trong [0, 1]", bool(preds.prob.between(0, 1).all() and np.isfinite(preds.prob).all()), ""),
        ("nap lai checkpoint = du doan da luu", float(np.abs(p_re - p_saved).max()) <= 1e-6,
         f"max |delta| = {float(np.abs(p_re - p_saved).max()):.3g}"),
        ("tai lap cung seed", d_rep == 0.0, f"max |delta| = {d_rep:.3g}"),
        ("h1 (n, 64) huu han", H.shape == (len(Xva), 64) and bool(np.isfinite(H).all()), f"{H.shape}"),
        ("so mau Val/Test", int(res[(res.eval_split == 'val') & (res.subset == 'all')].n.iloc[0]) == len(lab.val_ids), ""),
    ]
    rows = [{"check": c, "status": "PASS" if ok else "FAIL", "detail": d} for c, ok, d in checks]
    store.write_csv(rep / "smoke_checks.csv", pd.DataFrame(rows))
    for x in rows:
        print(f"  [{x['status']}] {x['check']}: {x['detail']}")
    nf = sum(x["status"] == "FAIL" for x in rows)
    print(f"== SMOKE nnPU: {nf} FAIL ==")
    return 1 if nf else 0


# ------------------------------------------------------------------ chuong trinh chinh
def main(argv=None, root: Path = ROOT) -> int:
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prior-mode", required=True, choices=list(NN.PRIOR_MODES))
    ap.add_argument("--sets", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C"])
    ap.add_argument("--configs", nargs="+", default=[spec.PRIMARY_CONFIG], choices=list(spec.ABLATIONS))
    ap.add_argument("--rates", nargs="+", type=float, default=list(RATES))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--prior-source", nargs="+", default=None, choices=list(PRIOR_SOURCES),
                    help="mac dinh: A -> formula (giao thuc chung); B -> oracle est (nhu cu)")
    ap.add_argument("--sens-factors", nargs="+", type=float, default=list(SENS_FACTORS))
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--p0-check", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--report-dir", default=None)
    ap.add_argument("--data-out", default=None)
    a = ap.parse_args(argv)
    root = Path(root)
    if a.prior_source is None:
        a.prior_source = list(MAIN_SOURCES[a.prior_mode])
    if sum([a.pilot, a.p0_check, a.smoke]) > 1:
        print("[CRITICAL] chon toi da mot trong --pilot / --p0-check / --smoke")
        return 2
    if any(not 0.0 < r < 1.0 for r in a.rates):
        print("[CRITICAL] --rates phai trong (0, 1); c = 1 chi dung trong --p0-check")
        return 2
    device = MLP.resolve_device(a.device)
    if a.device == "cuda" and device != "cuda":
        print("[CRITICAL] --device cuda nhung khong thay GPU CUDA -> dung (khong tu chuyen sang CPU)")
        return 2
    MLP.configure_determinism()
    info = MLP.torch_info(device)
    kind = "smoke" if a.smoke else ("p0" if a.p0_check else "main")
    base_cfg = QUICK_CFG if a.smoke else MLP.TrainConfig()
    tcfg = MLP.TrainConfig(max_epochs=a.max_epochs or base_cfg.max_epochs, patience=a.patience or base_cfg.patience,
                           batch_size=a.batch_size or base_cfg.batch_size)
    grid = QUICK_GRID if a.smoke else NN.NNPU_GRID
    rep, dat = dirs(a.prior_mode, kind)
    rep, dat = a.report_dir or rep, a.data_out or dat
    try:
        if a.p0_check:
            if a.prior_mode != "B":
                print("[CRITICAL] P0 chi dinh nghia cho phuong an B")
                return 2
            runs = plan_p0("B")
        elif a.smoke:
            runs = plan_nnpu(a.prior_mode, ["B"], [spec.PRIMARY_CONFIG], [0.5], [0],
                             ["formula"] if a.prior_mode == "A" else ["oracle"])
        elif a.pilot:
            runs = plan_nnpu(a.prior_mode, ["B"], [spec.PRIMARY_CONFIG], [0.5], [0],
                             ["formula"] if a.prior_mode == "A" else ["oracle", "est"])
        else:
            runs = plan_nnpu(a.prior_mode, a.sets, a.configs, a.rates, a.seeds, a.prior_source, a.sens_factors)
    except ValueError as e:
        print(f"[CRITICAL] {e}")
        return 2
    exp = ER.Experiment(name=f"{MODEL}_{a.prior_mode}_{kind}", report_dir=rep, data_out=dat,
                        fingerprint=fingerprint(a.prior_mode, grid, tcfg, device, info, a.smoke),
                        protected=list(ER.PROTECTED_BASE) + (list(FROZEN_B_DIRS) if a.prior_mode == "A" else []))
    expected = expected_main(a.prior_mode) if kind == "main" else runs
    print(f"[OK] torch {info['torch']} | {device} {info.get('device_name', '')} | prior {a.prior_mode} | {kind} | "
          f"{len(runs)} run x {len(grid)} to hop | {rep}")
    mode = "plan" if a.plan_only else ("aggregate" if a.aggregate_only else "train")
    rc = ER.run_experiment(exp, runs, make_train_fn(a.prior_mode, grid, tcfg, device, info), root, mode, argv, expected,
                           {"device": device, "device_name": info.get("device_name")})
    if rc != 0 or mode != "train":
        return rc
    if a.p0_check:
        return p0_report(root, a.prior_mode)
    if a.smoke:
        return smoke_checks(root, a.prior_mode, device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
