"""
Smoke test MLP-PN tren du lieu that (mac dinh Set A, cau hinh chinh no_age_rec, giao thuc temporal).
KHONG ghi de ket qua chinh thuc: chi ghi vao reports/view1/mlp/smoke va data/processed/view1/mlp/smoke.

Kiem tra:
  S1 moi truong   : torch, thiet bi, che do tat dinh
  S2 du lieu      : so dac trung, kich thuoc split, nhan danh gia khong chua Train
  S3 nhan         : oracle/naive lay tu PU mask, P co nhan long nhau, ty le ~ c, khong goi nhan tham chieu
  S4 huan luyen   : loss huu han va giam, PR-AUC Val vuot ty le duong, dung som hop le
  S5 du doan      : xac suat huu han trong [0, 1], du so dong, metric tinh lai tu du doan khop
  S6 tai lap      : chay lai cung seed cung thiet bi -> du doan giong het
  S7 checkpoint   : luu -> nap lai -> du doan giong het; h1 kich thuoc (n, 64)
  S8 pn_naive     : chay duoc khi nhan tham chieu bi khoa
  S9 GPU vs CPU   : (chi khi co GPU) do lech, mang tinh thong tin
  S10 thoi gian   : uoc tinh thoi gian toan bo ma tran

Chay:  python -m src.view1_account.smoke_mlp --set A --device cuda
Ma thoat: 0 neu khong co FAIL, 1 neu co FAIL.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.view1_account import mlp as MLP  # noqa: E402
from src.view1_account import metrics as M  # noqa: E402
from src.view1_account import spec  # noqa: E402
from src.view1_account import train_mlp as T  # noqa: E402
from src.view1_account.train_baselines import SetData  # noqa: E402

SMOKE_REPORT = "reports/view1/mlp/smoke"
SMOKE_DATA = "data/processed/view1/mlp/smoke"
FULL_MATRIX_RUNS = 117
FULL_GRID = len(MLP.MLP_GRID)


class Checks:
    def __init__(self):
        self.rows = []

    def add(self, cid, name, ok, detail="", level="FAIL"):
        status = "PASS" if ok else level
        self.rows.append({"id": cid, "check": name, "status": status, "detail": str(detail)})
        print(f"  [{status:<4}] {cid:<4} {name}: {detail}")
        return ok

    def info(self, cid, name, detail):
        self.rows.append({"id": cid, "check": name, "status": "INFO", "detail": str(detail)})
        print(f"  [INFO] {cid:<4} {name}: {detail}")

    @property
    def n_fail(self):
        return sum(r["status"] == "FAIL" for r in self.rows)


class _Forbidden:
    """Khoa nhan tham chieu: moi lan doc deu bao loi."""

    def __call__(self, *a, **k):
        raise AssertionError("nhan tham chieu Train bi doc trong giao thuc temporal")


def _baseline_val_pr_auc(root: Path, set_name: str, cfg: str):
    p = root / "reports/view1/baselines/summary.csv"
    if not p.exists():
        return None
    s = pd.read_csv(p)
    s = s[(s["set"] == set_name) & (s.protocol == "temporal") & (s.config == cfg) & (s.regime == "pn_oracle")
          & (s.eval_split == "val") & (s.subset == "all")]
    return {m: float(g.pr_auc_mean.iloc[0]) for m, g in s.groupby("model")} or None


def main(argv=None, root: Path = ROOT) -> int:
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="A", choices=["A", "B", "C"])
    ap.add_argument("--config", default=spec.PRIMARY_CONFIG, choices=list(spec.ABLATIONS))
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--max-epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--skip-cpu-compare", action="store_true")
    a = ap.parse_args(argv)
    root = Path(root)
    rep, dat = root / SMOKE_REPORT, root / SMOKE_DATA
    rep.mkdir(parents=True, exist_ok=True)
    dat.mkdir(parents=True, exist_ok=True)
    C = Checks()
    t_start = time.time()

    # S1 -----------------------------------------------------------------
    device = MLP.resolve_device(a.device)
    MLP.configure_determinism()
    info = MLP.torch_info(device)
    print(f"== Smoke test MLP-PN | set {a.set} | {a.config} | thiet bi {device} ==")
    C.info("S1", "moi truong", json.dumps(info, ensure_ascii=False))
    C.add("S1", "che do tat dinh bat", info["deterministic_algorithms"], info["cublas_workspace_config"])
    if a.device == "cuda":
        C.add("S1", "GPU duoc dung", device == "cuda", device)

    # S2 -----------------------------------------------------------------
    sd = SetData(a.set, root)
    cols = spec.feature_names(a.config)
    C.add("S2", "so dac trung cau hinh", len(cols) == spec.EXPECTED_SIZES[a.config], len(cols))
    n_split = {s: len(sd.ids(s)) for s in ("train", "val", "test")}
    C.add("S2", "du ba split", all(v > 0 for v in n_split.values()), n_split)
    C.add("S2", "y_eval khong chua Train", not (set(sd.y_eval.index) & set(sd.ids("train"))),
          f"{len(sd.y_eval)} nhan Val+Test")

    # S3 -----------------------------------------------------------------
    real_ref = sd.reference_labels
    sd.reference_labels = _Forbidden()                  # khoa trong suot S3-S8 (giao thuc temporal)
    lab_o = T.resolve_run_labels(sd, "temporal", "pn_oracle", 1.0, 0)
    lab_5 = T.resolve_run_labels(sd, "temporal", "pn_naive", 0.5, 0)
    lab_25 = T.resolve_run_labels(sd, "temporal", "pn_naive", 0.25, 0)
    n_o, n_5, n_25 = (int(x.s_train.sum()) for x in (lab_o, lab_5, lab_25))
    C.add("S3", "index nhan Train = id Train", all(x.s_train.index.equals(sd.ids("train")) for x in (lab_o, lab_5, lab_25)))
    P_o = set(lab_o.s_train.index[lab_o.s_train == 1])
    P_5 = set(lab_5.s_train.index[lab_5.s_train == 1])
    P_25 = set(lab_25.s_train.index[lab_25.s_train == 1])
    C.add("S3", "P co nhan long nhau (0.25 c 0.5 c 1.0)", P_25 <= P_5 <= P_o, f"{n_25} / {n_5} / {n_o}")
    C.add("S3", "so P co nhan ~ c x so P", abs(n_5 - 0.5 * n_o) <= 1 and abs(n_25 - 0.25 * n_o) <= 1,
          f"0.5 -> {n_5} (ky vong {0.5 * n_o:.1f}); 0.25 -> {n_25} (ky vong {0.25 * n_o:.1f})")
    C.info("S3", "nhan Train", f"pi_train (oracle) = {n_o / len(lab_o.s_train):.3f}; "
           f"pos Val = {lab_o.y_val.mean():.3f}; pos Test = {lab_o.y_test.mean():.3f}")

    # S4-S5 --------------------------------------------------------------
    tcfg = MLP.TrainConfig(max_epochs=a.max_epochs, patience=a.patience)
    grid = T.QUICK_GRID
    t0 = time.time()
    out1 = T.run_one_mlp(sd, cols, lab_o, 0, device, grid, tcfg)
    dt1 = time.time() - t0
    f1 = out1["fit"]
    h = pd.DataFrame(f1.history)
    h.assign(run="oracle_s0").to_csv(rep / "smoke_history.csv", index=False)
    C.add("S4", "kich thuoc dau vao", len(out1["input_columns"]) == len(cols), f"{len(out1['input_columns'])} cot")
    C.add("S4", "loss huu han", bool(np.isfinite(h[["train_loss", "val_loss"]]).all().all()))
    C.add("S4", "train loss giam", h.train_loss.iloc[-1] < h.train_loss.iloc[0],
          f"epoch 1: {h.train_loss.iloc[0]:.4f} -> epoch {len(h)}: {h.train_loss.iloc[-1]:.4f}")
    pos_val = float(lab_o.y_val.mean())
    C.add("S4", "PR-AUC Val vuot ty le duong + 0.1", f1.best_val_pr_auc > pos_val + 0.1,
          f"{f1.best_val_pr_auc:.4f} (ty le duong {pos_val:.3f})")
    C.add("S4", "epoch tot nhat hop le", 1 <= f1.best_epoch <= f1.epochs_run <= tcfg.max_epochs,
          f"best {f1.best_epoch} / chay {f1.epochs_run} / dung som {f1.stopped_early}")
    C.add("S4", "trong so epoch tot nhat duoc khoi phuc", abs(out1["val_pr_auc_recheck"] - f1.best_val_pr_auc) < 1e-9,
          f"{out1['val_pr_auc_recheck']:.6f} vs {f1.best_val_pr_auc:.6f}")
    C.info("S4", "to hop duoc chon", f"{out1['params']} | luoi: " +
           "; ".join(f"#{s['grid_index']} PR-AUC {s['val_pr_auc']:.4f} ep {s['best_epoch']}/{s['epochs_run']}"
                     for s in out1["search"]))
    base = _baseline_val_pr_auc(root, a.set, a.config)
    if base:
        C.info("S4", "doi chieu PR-AUC Val baseline (oracle)", ", ".join(f"{k} {v:.4f}" for k, v in base.items()))

    pr = out1["preds"]
    C.add("S5", "du doan du dong", len(pr) == len(lab_o.val_ids) + len(lab_o.test_ids), len(pr))
    C.add("S5", "xac suat huu han trong [0, 1]",
          bool(np.isfinite(pr.prob).all() and pr.prob.between(0, 1).all()),
          f"min {pr.prob.min():.4g}, max {pr.prob.max():.4g}")
    C.add("S5", "xac suat khong suy bien", pr.prob.std() > 1e-3, f"std {pr.prob.std():.4f}")
    yv = sd.y_eval.loc[pr.loc[pr.split == "val", "sample_id"]].to_numpy()
    yt = sd.y_eval.loc[pr.loc[pr.split == "test", "sample_id"]].to_numpy()
    m_val = M.all_metrics(yv, pr.loc[pr.split == "val", "prob"].to_numpy(), out1["threshold"])
    m_test = M.all_metrics(yt, pr.loc[pr.split == "test", "prob"].to_numpy(), out1["threshold"])
    r_val = [r for r in out1["rows"] if r["eval_split"] == "val" and r["subset"] == "all"][0]
    r_test = [r for r in out1["rows"] if r["eval_split"] == "test" and r["subset"] == "all"][0]
    same = all(abs(m_val[k] - r_val[k]) < 1e-12 and abs(m_test[k] - r_test[k]) < 1e-12
               for k in ("roc_auc", "pr_auc", "macro_f1", "ece", "brier"))
    C.add("S5", "metric tinh lai tu du doan khop", same)
    C.add("S5", "nguong trong (0, 1]", 0 < out1["threshold"] <= 1 + 1e-9, f"{out1['threshold']:.4f}")
    C.info("S5", "metric oracle seed 0 (smoke, luoi rut gon)",
           f"Val PR-AUC {r_val['pr_auc']:.4f} macroF1 {r_val['macro_f1']:.4f} | Test PR-AUC {r_test['pr_auc']:.4f} "
           f"macroF1 {r_test['macro_f1']:.4f} ROC-AUC {r_test['roc_auc']:.4f} ECE {r_test['ece']:.4f}")

    # S6 -----------------------------------------------------------------
    out2 = T.run_one_mlp(sd, cols, lab_o, 0, device, grid, tcfg)
    d = float(np.abs(out1["preds"].prob.to_numpy() - out2["preds"].prob.to_numpy()).max())
    same_sel = out1["params"] == out2["params"] and out1["threshold"] == out2["threshold"] \
        and out1["fit"].best_epoch == out2["fit"].best_epoch
    C.add("S6", "cung seed -> du doan giong het", d == 0.0 and same_sel, f"max |delta prob| = {d:.3g}")
    out_s1 = T.run_one_mlp(sd, cols, lab_o, 1, device, [out1["params"]], tcfg)
    d1 = float(np.abs(out1["preds"].prob.to_numpy() - out_s1["preds"].prob.to_numpy()).max())
    C.add("S6", "seed khac -> khoi tao khac", d1 > 0, f"max |delta prob| seed 0 vs 1 = {d1:.3g}", level="WARN")

    # S7 -----------------------------------------------------------------
    run = {"run_id": "smoke|" + a.set, "set": a.set, "protocol": "temporal", "config": a.config,
           "regime": "pn_oracle", "label_rate": 1.0, "seed": 0, "mask_seed": lab_o.mask_seed}
    ck = dat / f"smoke_set_{a.set}_oracle_s0.pt"
    MLP.save_checkpoint(ck, f1.model, T.checkpoint_meta(out1, run, tcfg, device, False))
    model2, pre2, in_cols2, meta = T.load_run_checkpoint(ck, device)
    Xva = T.model_matrix(pre2, sd.X.loc[lab_o.val_ids], in_cols2)
    Xva_orig = T.model_matrix(out1["pre"], sd.X.loc[lab_o.val_ids], out1["input_columns"])
    C.add("S7", "tien xu ly tu checkpoint giong het", np.array_equal(Xva, Xva_orig))
    p_re = MLP.predict_proba(model2, Xva)
    p_orig = pr.loc[pr.split == "val", "prob"].to_numpy()
    dck = float(np.abs(p_re - p_orig).max())
    C.add("S7", "nap lai checkpoint -> du doan giong het", dck == 0.0, f"max |delta| = {dck:.3g}")
    C.add("S7", "meta checkpoint day du", meta["threshold"] == out1["threshold"] and meta["params"] == out1["params"]
          and meta["n_train_pos_observed"] == n_o, f"{ck.relative_to(root).as_posix()} ({ck.stat().st_size / 1024:.0f} KB)")
    H = MLP.embed(model2, Xva)
    C.add("S7", "h1 kich thuoc (n, 64), huu han", H.shape == (len(Xva), MLP.EMB_DIM) and bool(np.isfinite(H).all()),
          f"{H.shape}, ty le phan tu > 0 (con lai sau ReLU): {(H > 0).mean():.2f}")
    if device == "cuda":
        model_cpu, _ = MLP.load_checkpoint(ck, "cpu")
        dcpu = float(np.abs(MLP.predict_proba(model_cpu, Xva) - p_orig).max())
        C.add("S7", "checkpoint GPU nap tren CPU", dcpu < 1e-4, f"max |delta| = {dcpu:.3g}", level="WARN")

    # S8 -----------------------------------------------------------------
    t0 = time.time()
    out_n = T.run_one_mlp(sd, cols, lab_5, 0, device, grid, tcfg)
    dtn = time.time() - t0
    rn = [r for r in out_n["rows"] if r["eval_split"] == "test" and r["subset"] == "all"][0]
    C.add("S8", "pn_naive c=0.5 chay voi nhan tham chieu bi khoa", out_n["n_train_pos_observed"] == n_5,
          f"P co nhan {out_n['n_train_pos_observed']} | Test PR-AUC {rn['pr_auc']:.4f} macroF1 {rn['macro_f1']:.4f} "
          f"ECE {rn['ece']:.4f} nguong {out_n['threshold']:.3f}")
    sd.reference_labels = real_ref

    # S9 -----------------------------------------------------------------
    if device == "cuda" and not a.skip_cpu_compare:
        t0 = time.time()
        out_c = T.run_one_mlp(sd, cols, lab_o, 0, "cpu", [out1["params"]], tcfg)
        dtc = time.time() - t0
        g_sel = [s for s in out1["search"] if s["params"] == json.dumps(out1["params"])][0]
        dpr = abs(out_c["fit"].best_val_pr_auc - g_sel["val_pr_auc"])
        C.add("S9", "GPU vs CPU cung to hop: |delta PR-AUC Val| < 0.02", dpr < 0.02,
              f"GPU {g_sel['val_pr_auc']:.4f} (ep {g_sel['best_epoch']}) | CPU {out_c['fit'].best_val_pr_auc:.4f} "
              f"(ep {out_c['fit'].best_epoch}) | CPU {dtc:.1f}s/to hop", level="WARN")

    # S10 ----------------------------------------------------------------
    per_fit = np.mean([s["seconds"] for s in out1["search"] + out_n["search"]])
    est = per_fit * FULL_GRID * FULL_MATRIX_RUNS / 3600
    C.info("S10", "thoi gian", f"{per_fit:.1f}s/to hop tren {device} (max_epochs {tcfg.max_epochs}) -> "
           f"uoc tinh toan bo ma tran {FULL_MATRIX_RUNS} lan chay x {FULL_GRID} to hop ~ {est:.1f} gio "
           f"(Set {a.set}; Set C nho hon). Smoke: {time.time() - t_start:.0f}s")

    pd.DataFrame(C.rows).to_csv(rep / "smoke_checks.csv", index=False)
    pd.DataFrame([{**r, "run": "oracle_s0"} for r in out1["rows"]] + [{**r, "run": "naive_c0.5_s0"} for r in out_n["rows"]]) \
        .to_csv(rep / "smoke_metrics.csv", index=False)
    report = {"set": a.set, "config": a.config, "device": device, "torch": info, "train_config": MLP.train_config_dict(tcfg),
              "grid": grid, "n_fail": C.n_fail, "n_warn": sum(r["status"] == "WARN" for r in C.rows),
              "checks": C.rows, "seconds": round(time.time() - t_start, 1)}
    (rep / "smoke_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n== KET QUA: {C.n_fail} FAIL, {report['n_warn']} WARN | {rep.relative_to(root).as_posix()} ==")
    return 1 if C.n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
