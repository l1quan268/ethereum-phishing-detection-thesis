"""
Xuat h1 (64 chieu, dau ra Linear(128, 64) cua encoder, TRUOC ReLU, che do eval) cho cac run temporal.

Moi run -> data/processed/view1/h1/<family>/set_X/<run_slug>/{train,val,test}.parquet + manifest.json
  cot: set, sample_id, split, run_id, family, model, regime, label_rate, seed, mask_seed, config, protocol,
       prior_mode, prior_source, prior_value, emb_source (= in_sample), embedding_version, h1_000..h1_063,
       v1_logit, v1_prob. KHONG co y_true, s_observed, address, group_id, t_star.
  dong sap theo sample_id tang dan; sha256 thu tu ghi trong manifest.
Kiem tra truoc khi ghi (FAIL -> khong ghi): so chieu = model_config emb_dim = 64; tap sample_id = tap mau cua set,
  khong trung; so dong moi split khop meta; float32 huu han; v1_prob Val/Test khop predictions da luu (<= 1e-5).
Da xuat va checkpoint khong doi -> bo qua (idempotent); checkpoint doi -> tu choi ghi de.

--oof --run RUN_ID: 5 fold theo group_id tren Train; moi fold fit lai Preprocessor + encoder (cung sieu tham so,
  cung nhan quan sat, dung som tren Val) -> oof_v1_prob.parquet (sample_id, fold, v1_logit, v1_prob).
  KHONG BAO GIO xuat h1 out-of-fold (moi encoder co he toa do latent rieng).
  Phan tich in-sample vs OOF (theo nhan quan sat s) -> h1/analysis/insample_vs_oof.csv.

Chay:  python -m src.view1_account.export_h1 --scope handoff --plan-only
       python -m src.view1_account.export_h1 --scope handoff --device cuda
       python -m src.view1_account.export_h1 --oof --run "temporal|B|no_age_rec|mlp_nnpu|nnpu_B_oracle|c0.5|s0" --device cuda
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.view1_account import exp_runner as ER  # noqa: E402
from src.view1_account import metrics as M  # noqa: E402
from src.view1_account import run_store as store  # noqa: E402
from src.view1_account import spec  # noqa: E402

H1_DIR = "data/processed/view1/h1"
EMBEDDING_VERSION = "view1-h1-v1"
EXPECTED_DIM = 64
ALIGN_TOL = 1e-5
LAYER = "MLPEncoder.encoder = Linear(d,128) -> ReLU -> Dropout -> Linear(128,64); h1 = output, pre-ReLU, eval mode"
FAMILIES = {"mlp_pn": ("reports/view1/mlp", "data/processed/view1/mlp"),
            "mlp_nnpu": ("reports/view1/mlp_nnpu_B", "data/processed/view1/mlp_nnpu_B")}
FORBIDDEN = {"y_true", "s_observed", "address", "group_id", "t_star_ts", "label_ref", "pu_role"}


def handoff_scope(sets=("A", "B", "C")) -> List[tuple]:
    """(family, run_id) cho pham vi ban giao: PN-oracle s0, PN-naive va nnPU-B oracle (c x seed), no_age_rec."""
    out = []
    cfg = spec.PRIMARY_CONFIG
    for s in sets:
        out.append(("mlp_pn", ER.make_run_id("temporal", s, cfg, "mlp", "pn_oracle", 1.0, 0)))
        for c in (0.5, 0.25):
            for sd in (0, 1, 2):
                out.append(("mlp_pn", ER.make_run_id("temporal", s, cfg, "mlp", "pn_naive", c, sd)))
                out.append(("mlp_nnpu", ER.make_run_id("temporal", s, cfg, "mlp_nnpu", "nnpu_B_oracle", c, sd)))
    return out


def find_run(root: Path, run_id: str):
    for fam, (rep, dat) in FAMILIES.items():
        p = Path(root) / rep / "results.csv"
        if p.exists():
            r = pd.read_csv(p)
            r = r[r.run_id == run_id]
            if len(r):
                return fam, r.iloc[0], dat
    return None, None, None


def export_dir(root: Path, fam: str, set_name: str, run_id: str) -> Path:
    return Path(root) / H1_DIR / fam / f"set_{set_name}" / ER.run_slug(run_id)


def _order_sha(ids) -> str:
    return hashlib.sha256("\n".join(map(str, ids)).encode()).hexdigest()


def export_run(root: Path, run_id: str, device: str = "cpu") -> Dict:
    from src.view1_account import mlp as MLP
    from src.view1_account import train_mlp as T
    from src.view1_account.train_baselines import SetData
    root = Path(root)
    fam, row, dat = find_run(root, run_id)
    if fam is None:
        return {"run_id": run_id, "status": "MISSING", "detail": "khong tim thay run trong results.csv"}
    if row.protocol != "temporal":
        raise ValueError(f"{run_id}: chi xuat run temporal")
    ck = root / row.checkpoint
    ck_sha = store.sha256_file(ck)
    d = export_dir(root, fam, row["set"], run_id)
    if (d / "manifest.json").exists():
        old = store.read_json(d / "manifest.json")
        if old.get("checkpoint_sha256") == ck_sha:
            return {"run_id": run_id, "status": "SKIP", "detail": "da xuat, checkpoint khong doi", "export_dir": ER.rel(d, root)}
        raise store.StoreError(f"{d.as_posix()}: da co ban xuat tu checkpoint khac -> khong ghi de")
    model, pre, cols, meta = T.load_run_checkpoint(ck, device)
    emb = int(model.config["emb_dim"])
    sd = SetData(row["set"], root)
    ids = sd.X.index
    X = T.model_matrix(pre, sd.X.loc[ids], cols)
    H = MLP.embed(model, X)
    z = MLP.predict_logits(model, X)
    p = 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))
    split = sd.meta.split.loc[ids].to_numpy()
    preds = pd.read_parquet(root / dat / f"predictions_set_{row['set']}.parquet")
    saved = preds[preds.run_id == run_id].set_index("sample_id")
    vt = np.isin(split, ["val", "test"])
    align = float(np.abs(saved.loc[ids[vt], "prob"].to_numpy() - p[vt]).max())
    checks = {"emb_dim_64": emb == EXPECTED_DIM and H.shape[1] == EXPECTED_DIM,
              "unique_sample_id": not ids.has_duplicates, "all_samples": len(ids) == len(sd.meta),
              "finite_float32": H.dtype == np.float32 and bool(np.isfinite(H).all()),
              "alignment_val_test": align <= ALIGN_TOL,
              "split_counts": all(int((split == s).sum()) == int((sd.meta.split == s).sum()) for s in ("train", "val", "test"))}
    if not all(checks.values()):
        return {"run_id": run_id, "status": "FAIL", "detail": str(checks), "alignment_max_abs_diff": align}
    common = {"set": row["set"], "run_id": run_id, "family": fam, "model": row.model, "regime": row.regime,
              "label_rate": float(row.label_rate), "seed": int(row.seed), "mask_seed": meta.get("mask_seed"),
              "config": row.config, "protocol": row.protocol, "prior_mode": meta.get("prior_mode"),
              "prior_source": meta.get("prior_source"), "prior_value": meta.get("prior_value"),
              "emb_source": "in_sample", "embedding_version": EMBEDDING_VERSION}
    hcols = [f"h1_{i:03d}" for i in range(emb)]
    counts, order = {}, {}
    for s in ("train", "val", "test"):
        m = split == s
        df = pd.DataFrame(H[m], columns=hcols)
        df.insert(0, "split", s)
        df.insert(0, "sample_id", ids[m].to_numpy())
        for k, v in reversed(list(common.items())):
            df.insert(0, k, v)
        df["v1_logit"], df["v1_prob"] = z[m], p[m]
        df = df.sort_values("sample_id", kind="mergesort").reset_index(drop=True)
        assert not FORBIDDEN & set(df.columns)
        store.write_parquet(d / f"{s}.parquet", df)
        counts[s], order[s] = int(m.sum()), _order_sha(df.sample_id)
    data_out = ck.parents[2]
    done = data_out / store.RUNS_DIR / f"set_{row['set']}" / ER.run_slug(run_id) / store.DONE_FILE
    man = {**common, "export_dir": ER.rel(d, root), "checkpoint": ER.rel(ck, root), "checkpoint_sha256": ck_sha,
           "done_json_sha256": store.sha256_file(done) if done.exists() else None,
           "inputs": ER.input_hashes(root, row["set"]), "layer": LAYER, "emb_dim": emb,
           "input_columns": list(cols), "preprocessor": pre.to_dict(), "threshold": meta.get("threshold"),
           "counts": counts, "order_sha256": order, "alignment_max_abs_diff": align, "checks": checks,
           "torch": MLP.torch_info(device), "created_utc": store.now_utc()}
    store.write_json(d / "manifest.json", man)
    return {"run_id": run_id, "status": "OK", "export_dir": ER.rel(d, root), "alignment_max_abs_diff": align}


def rebuild_index(root: Path) -> pd.DataFrame:
    rows = []
    for mp in sorted((Path(root) / H1_DIR).glob("*/set_*/*/manifest.json")):
        m = store.read_json(mp)
        rows.append({k: m.get(k) for k in ("run_id", "family", "set", "protocol", "config", "model", "regime", "label_rate",
                                           "seed", "prior_source", "prior_value", "export_dir", "emb_dim",
                                           "alignment_max_abs_diff", "checkpoint_sha256", "embedding_version")}
                    | {f"n_{k}": v for k, v in m["counts"].items()})
    df = pd.DataFrame(rows)
    if len(df):
        store.write_csv(Path(root) / H1_DIR / "h1_index.csv", df)
    return df


def oof(root: Path, run_id: str, device: str, n_folds: int = 5) -> Dict:
    from src.view1_account import mlp as MLP
    from src.view1_account import nnpu as NN
    from src.view1_account import train_mlp as T
    from src.view1_account.preprocess import Preprocessor
    from src.view1_account.prior import group_folds
    from src.view1_account.train_baselines import SetData
    root = Path(root)
    fam, row, dat = find_run(root, run_id)
    if fam is None:
        raise ValueError(f"khong tim thay {run_id}")
    d = export_dir(root, fam, row["set"], run_id)
    if not (d / "train.parquet").exists():
        raise ValueError("xuat h1 in-sample cho run nay truoc")
    _, _, cols_in, meta = T.load_run_checkpoint(root / row.checkpoint, "cpu")
    sd = SetData(row["set"], root)
    c = float(row.label_rate)
    lab = T.resolve_run_labels(sd, "temporal", "pn_oracle" if np.isclose(c, 1.0) else "pn_naive", c, int(row.seed))
    tr = lab.train_ids
    s = lab.s_train.to_numpy().astype(int)
    folds = group_folds(sd.meta.group_id.loc[tr], n_folds, int(row.seed))
    tcfg = MLP.TrainConfig(**meta["train_config"])
    feats = meta["feature_columns"]
    zo = np.full(len(tr), np.nan)
    for k in range(n_folds):
        ftr, fte = folds != k, folds == k
        pre = Preprocessor(feats, mode="linear").fit(sd.X.loc[tr[ftr]])
        cols = T.input_columns(pre)
        Xa, Xb = T.model_matrix(pre, sd.X.loc[tr[ftr]], cols), T.model_matrix(pre, sd.X.loc[tr[fte]], cols)
        Xv = T.model_matrix(pre, sd.X.loc[lab.val_ids], cols)
        if fam == "mlp_pn":
            fit = MLP.fit_mlp(Xa, s[ftr], Xv, lab.y_val.to_numpy(), meta["params"], int(row.seed), device, tcfg)
        else:
            fit = NN.fit_nnpu(Xa, s[ftr], Xv, lab.y_val.to_numpy(), meta["params"], int(row.seed), float(meta["prior_value"]),
                              device, tcfg, meta["prior_mode"], meta.get("loss_mode", "nnpu"))
        zo[fte] = MLP.predict_logits(fit.model, Xb)
    po = 1.0 / (1.0 + np.exp(-zo))
    out = pd.DataFrame({"sample_id": tr.to_numpy(), "fold": folds, "v1_logit": zo, "v1_prob": po}).sort_values("sample_id")
    assert not any(c_.startswith("h1_") for c_ in out.columns)
    store.write_parquet(d / "oof_v1_prob.parquet", out)
    ins = pd.read_parquet(d / "train.parquet").set_index("sample_id").loc[out.sample_id]
    sv = lab.s_train.loc[out.sample_id].to_numpy()
    pi, poo = ins.v1_prob.to_numpy(), out.v1_prob.to_numpy()
    res = {"run_id": run_id, "family": fam, "n_train": len(out), "n_folds": n_folds,
           "mean_abs_diff_prob": float(np.abs(pi - poo).mean()),
           "pr_auc_s_insample": M.pr_auc(sv, pi), "pr_auc_s_oof": M.pr_auc(sv, poo),
           "roc_auc_s_insample": M.roc_auc(sv, pi), "roc_auc_s_oof": M.roc_auc(sv, poo),
           "mean_prob_s1_insample": float(pi[sv == 1].mean()), "mean_prob_s1_oof": float(poo[sv == 1].mean()),
           "mean_prob_s0_insample": float(pi[sv == 0].mean()), "mean_prob_s0_oof": float(poo[sv == 0].mean())}
    ap_ = Path(root) / H1_DIR / "analysis" / "insample_vs_oof.csv"
    old = pd.read_csv(ap_) if ap_.exists() else pd.DataFrame()
    new = pd.concat([old[old.run_id != run_id] if len(old) else old, pd.DataFrame([res])], ignore_index=True)
    store.write_csv(ap_, new)
    return res


def main(argv=None, root: Path = ROOT) -> int:
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scope", choices=["handoff"], default=None)
    ap.add_argument("--runs", nargs="+", default=[])
    ap.add_argument("--sets", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C"])
    ap.add_argument("--oof", action="store_true")
    ap.add_argument("--run", default=None)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--plan-only", action="store_true")
    a = ap.parse_args(argv)
    root = Path(root)
    if a.oof:
        if not a.run:
            print("[CRITICAL] --oof can --run")
            return 2
        if "random|" in a.run:
            print("[CRITICAL] khong xuat run random")
            return 2
        device, _ = ER.torch_fingerprint(a.device)
        res = oof(root, a.run, device)
        print(pd.Series(res).to_string())
        return 0
    targets = handoff_scope(a.sets) if a.scope else []
    targets += [(None, r) for r in a.runs]
    if not targets:
        print("[CRITICAL] chon --scope handoff hoac --runs")
        return 2
    if any(r.startswith("random|") for _, r in targets):
        print("[CRITICAL] khong xuat run random")
        return 2
    if a.plan_only:
        for _, r in targets:
            fam, row, _ = find_run(root, r)
            st = "MISSING" if fam is None else ("DA XUAT" if (export_dir(root, fam, row["set"], r) / "manifest.json").exists() else "SE XUAT")
            print(f"  {st:<8} {r}")
        return 0
    try:
        device, _ = ER.torch_fingerprint(a.device)
        out = [export_run(root, r, device) for _, r in targets]
    except store.StoreError as e:
        print(f"[CRITICAL] {e}")
        return 2
    rep = pd.DataFrame(out)
    store.write_csv(root / H1_DIR / "export_log.csv", rep)
    idx = rebuild_index(root)
    print(rep.to_string(index=False))
    print(f"[OK] h1_index: {len(idx)} run")
    return 1 if (rep.status == "FAIL").any() else 0


if __name__ == "__main__":
    raise SystemExit(main())
