#!/usr/bin/env python3
"""
CLI huan luyen & danh gia khung Fusion (View 1 + View 2 + View 3) cho RQ1-RQ3.

Giao thuc (De_xuat_thong_nhat_RQ1_RQ2_RQ3_Fusion123.md, dong bo voi View 1 v02_train.py):
  View 1 : View1Inputs (55 cot no_age_rec, fit tren Train, khong cot __missing) + View1MLPEncoder cua View 1
  PN     : --pn-weight count (mac dinh, BCE khong trong so) | balanced (do nhay, cong thuc cu mean_P + mean_U)
  nnPU   : U = {s = 0}, pi_U = (1-c)pi/(1-c pi); batch phan tang L/U (--nnpu-batching stratified)
  Dung som PR-AUC Val, patience 20, toi da 200 epoch; t_val = toi da Macro-F1 Val (bang nhau -> gan 0.5)
  Ket qua GOP vao file cu theo khoa (view_combination, split_mode, cutoff, c, seed, loss, pn_weight,
  feature_setting) -> chay tung combo / tung c rieng khong de len nhau.

Vi du:
  python -m src.fusion.train_fusion --set A --combos 1,2,12 --split-file data/processed/splits/set_A/temporal_default.csv --cutoff temporal_default --label-rates 1.0 --seeds 0 --losses pn --fixed-epochs 2
  python -m src.fusion.train_fusion --set A --combos 12 --split-file data/processed/splits/set_A/temporal_default.csv --cutoff temporal_default
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.benchmark.pu_masks import load_eval_labels, load_pu_view, make_pu_masks  # noqa: E402
from src.fusion.dataset import MultiViewDataset, StratifiedPUBatchSampler, fusion_collate_fn  # noqa: E402
from src.fusion.encoders import View1MLPEncoder, View2SequenceEncoder, View3EmbeddingEncoder, View3GraphEncoder  # noqa: E402
from src.fusion.model import VALID_COMBOS, FusionClassifier, combo_to_mask  # noqa: E402
from src.fusion.trainer import PUTrainer, TrainConfig, resolve_prior  # noqa: E402
from src.view1_account import spec as v1_spec  # noqa: E402
from src.view1_account.encoder import View1Inputs  # noqa: E402
from src.view1_account.v01_build_features import load_features  # noqa: E402
from src.view2_sequence.encoder import TOKENS  # noqa: E402
from src.view2_sequence.v01_build_sequences import load_split_override  # noqa: E402
from src.view3_egograph.dataset import View3GraphStore  # noqa: E402


def _resolve_v2_dir(
    v2_dir_arg: str | None,
    v2_tag: str,
    split_file: str | None,
    set_name: str,
    root: Path = ROOT,
) -> Path:
    if v2_dir_arg:
        return Path(v2_dir_arg)
    if split_file:
        cand = root / "data/processed/view2" / v2_tag / Path(split_file).stem / f"set_{set_name}"
        if (cand / "view2_sequences.npz").exists():
            return cand
    return root / "data/processed/view2" / v2_tag / f"set_{set_name}"


def build_model_for_combo(
    combo: str,
    v1_in_dim: int | None,
    v2_vocab: dict[str, int] | None,
    v3_in_dim: int | None,
    emb: int,
    hidden: int,
    dropout: float,
    v3_layers: int = 2,
    v3_aggr: str = "max",
) -> FusionClassifier:
    u1, u2, u3 = combo_to_mask(combo)
    enc1 = View1MLPEncoder(v1_in_dim, hidden_dim=hidden, dropout=dropout) if u1 else None
    enc2 = View2SequenceEncoder(v2_vocab, emb=emb, hidden=hidden, dropout=dropout) if u2 else None
    if not u3:
        enc3 = None
    elif v3_in_dim is not None:
        enc3 = View3EmbeddingEncoder(v3_in_dim, hidden_dim=hidden, dropout=dropout)
    else:
        enc3 = View3GraphEncoder(hidden=hidden, layers=v3_layers, dropout=dropout, aggr=v3_aggr)
    return FusionClassifier(combo=combo, v1_encoder=enc1, v2_encoder=enc2, v3_encoder=enc3, dim=hidden, dropout=dropout)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="A", choices=["A", "B", "C"])
    ap.add_argument("--combos", default="12", help="danh sach to hop trong 1,2,3,12,13,23,123")
    ap.add_argument("--feature-setting", default="no_age_rec", choices=list(v1_spec.ABLATIONS))
    ap.add_argument("--split-file", default=None, help="CSV sample_id -> split (khong sua samples_*.csv)")
    ap.add_argument("--split-col", default="split")
    ap.add_argument("--split-mode", default="temporal", choices=["temporal", "random"])
    ap.add_argument("--cutoff", default="temporal_default")
    ap.add_argument("--v2-dir", default=None, help="thu muc chua view2_sequences.npz va view2_index.csv")
    ap.add_argument("--v2-tag", default="extended_dup1")
    ap.add_argument("--v3-graphs", default=None, help="duong dan view3_graphs.npz (end-to-end GAT)")
    ap.add_argument("--v3-dir", default=str(ROOT / "data/processed/view3"))
    ap.add_argument("--v3-tag", default="B_k64")
    ap.add_argument("--v3-layers", type=int, default=2)
    ap.add_argument("--v3-aggr", default="max", choices=["max", "sum"])
    ap.add_argument("--v3-npz", default=None, help="npz tuy chon cho View 3 (keys: x3, sample_id)")
    ap.add_argument("--label-rates", default="1.0,0.5,0.25")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--losses", default="pn,nnpu")
    ap.add_argument("--prior-mode", default="formula", choices=["formula", "true_u"])
    ap.add_argument("--prior", type=float, default=None)
    ap.add_argument("--emb", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--pn-weight", default="count", choices=["count", "balanced"])
    ap.add_argument("--nnpu-batching", default="stratified", choices=["stratified", "shuffle"])
    ap.add_argument("--max-epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--fixed-epochs", type=int, default=0)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--report-dir", default=str(ROOT / "reports/fusion"))
    ap.add_argument("--out-dir", default=str(ROOT / "data/processed/fusion"))
    a = ap.parse_args(argv)

    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    print(f"Fusion | set {a.set} | combos={a.combos} | cutoff={a.cutoff} | device={device} | torch {torch.__version__}")

    combos = [c.strip() for c in a.combos.split(",") if c.strip()]
    for c in combos:
        if c not in VALID_COMBOS:
            raise ValueError(f"combo khong hop le: {c}")
    need_v1 = any("1" in c for c in combos)
    need_v2 = any("2" in c for c in combos)
    need_v3 = any("3" in c for c in combos)

    eval_df = load_eval_labels(a.set)[["sample_id", "group_id", "split", "y_true", "age_bucket"]].drop_duplicates("sample_id")
    eval_df["sample_id"] = eval_df["sample_id"].astype(str)
    if a.split_file:
        ov = load_split_override(a.split_file, a.split_col)
        eval_df["split"] = eval_df["sample_id"].map(ov)
        if eval_df["split"].isna().any():
            raise ValueError("split_file thieu mot so sample_id cua eval_labels")

    sample_ids = eval_df["sample_id"].tolist()
    splits = eval_df["split"].to_numpy()
    y_all = eval_df["y_true"].to_numpy(dtype=int)
    tr_mask = splits == "train"
    va_mask = splits == "val"
    te_mask = splits == "test"

    x1_all, v1_in_dim = None, None
    if need_v1:
        X1_raw, _ = load_features(a.set, config=a.feature_setting, root=ROOT)
        X1_raw = X1_raw.loc[sample_ids]
        v1_inputs = View1Inputs(a.feature_setting).fit(X1_raw.loc[tr_mask])      # fit CHI tren Train
        x1_all = v1_inputs.transform(X1_raw)                                       # (n, 55), khong cot __missing
        v1_in_dim = v1_inputs.in_dim

    v2_data, v2_index, v2_vocab = None, None, None
    if need_v2:
        v2_dir = _resolve_v2_dir(a.v2_dir, a.v2_tag, a.split_file, a.set, root=ROOT)
        v2_data = dict(np.load(v2_dir / "view2_sequences.npz"))
        v2_index = pd.read_csv(v2_dir / "view2_index.csv")
        v2_vocab = {k: int(max(v2_data[k].max() + 1, 2)) for k in TOKENS}

    tr_ids = [s for s, m in zip(sample_ids, tr_mask) if m]
    va_ids = [s for s, m in zip(sample_ids, va_mask) if m]
    te_ids = [s for s, m in zip(sample_ids, te_mask) if m]

    x3_all, v3_in_dim, v3_store = None, None, None
    if need_v3:
        if a.v3_npz:
            z3 = dict(np.load(a.v3_npz))
            sid_map = {str(s): i for i, s in enumerate(z3["sample_id"])}
            order3 = [sid_map[s] for s in sample_ids]
            x3_all = np.asarray(z3["x3"], dtype=np.float32)[order3]
            v3_in_dim = x3_all.shape[1]
        else:
            v3_path = Path(a.v3_graphs) if a.v3_graphs else Path(a.v3_dir) / a.v3_tag / f"set_{a.set}" / "view3_graphs.npz"
            v3_store = View3GraphStore(v3_path).fit_scaler(tr_ids)  # chuan hoa CHI fit tren Train

    rows, preds = [], []

    for c_rate in [float(x) for x in a.label_rates.split(",")]:
        for seed in [int(x) for x in a.seeds.split(",")]:
            if a.split_file:
                pm = make_pu_masks(
                    eval_df[["sample_id", "group_id", "split", "y_true"]],
                    rates=[c_rate],
                    seeds=[seed],
                )
            else:
                pm = load_pu_view(a.set, label_rate=c_rate, seed=seed)
            pm = pm[pm["split"] == "train"][["sample_id", "s_observed"]].drop_duplicates("sample_id")
            pm["sample_id"] = pm["sample_id"].astype(str)
            s_map = dict(zip(pm["sample_id"], pm["s_observed"].fillna(0).astype(int)))
            s_train = np.array([s_map.get(sid, 0) for sid in tr_ids], dtype=int)
            y_train_true = y_all[tr_mask]
            assert ((s_train == 1) <= (y_train_true == 1)).all(), "s_train co mau khong phai P"
            if c_rate >= 1.0:
                assert int(s_train.sum()) == int(y_train_true.sum()), (
                    f"c=1.0 nhung s_train.sum()={s_train.sum()} != y_train.sum()={y_train_true.sum()}"
                )

            ds_tr = MultiViewDataset(
                tr_ids,
                x1=x1_all[tr_mask] if x1_all is not None else None,
                v2_data=v2_data, v2_index=v2_index,
                x3=x3_all[tr_mask] if x3_all is not None else None,
                v3_store=v3_store,
                labels=s_train,
            )
            ds_va = MultiViewDataset(
                va_ids,
                x1=x1_all[va_mask] if x1_all is not None else None,
                v2_data=v2_data, v2_index=v2_index,
                x3=x3_all[va_mask] if x3_all is not None else None,
                v3_store=v3_store,
                labels=y_all[va_mask],
            )
            ds_te = MultiViewDataset(
                te_ids,
                x1=x1_all[te_mask] if x1_all is not None else None,
                v2_data=v2_data, v2_index=v2_index,
                x3=x3_all[te_mask] if x3_all is not None else None,
                v3_store=v3_store,
                labels=y_all[te_mask],
            )
            va_loader = DataLoader(ds_va, batch_size=512, shuffle=False, collate_fn=fusion_collate_fn)
            te_loader = DataLoader(ds_te, batch_size=512, shuffle=False, collate_fn=fusion_collate_fn)

            for loss_name in a.losses.split(","):
                if loss_name == "nnpu" and c_rate >= 1.0:
                    continue
                prior, prior_source = resolve_prior(
                    c=c_rate, loss_name=loss_name, y_train=y_all[tr_mask],
                    s_train=s_train, prior_mode=a.prior_mode, prior_override=a.prior,
                )
                for combo in combos:
                    torch.manual_seed(seed)
                    np.random.seed(seed)
                    g = torch.Generator().manual_seed(seed)
                    if loss_name == "nnpu" and a.nnpu_batching == "stratified":
                        tr_loader = DataLoader(ds_tr, batch_sampler=StratifiedPUBatchSampler(s_train, a.batch_size, seed),
                                               collate_fn=fusion_collate_fn)
                    else:
                        tr_loader = DataLoader(ds_tr, batch_size=a.batch_size, shuffle=True,
                                               generator=g, collate_fn=fusion_collate_fn)
                    model = build_model_for_combo(
                        combo, v1_in_dim, v2_vocab, v3_in_dim, a.emb, a.hidden, a.dropout,
                        v3_layers=a.v3_layers, v3_aggr=a.v3_aggr,
                    )
                    tcfg = TrainConfig(
                        lr=a.lr, weight_decay=a.weight_decay, batch_size=a.batch_size,
                        max_epochs=a.max_epochs, patience=a.patience, fixed_epochs=a.fixed_epochs,
                        seed=seed, loss=loss_name, pn_weight=a.pn_weight, prior_mode=a.prior_mode, prior_override=a.prior,
                        device=device,
                    )
                    res = PUTrainer(tcfg).fit_eval(
                        model, tr_loader, va_loader, te_loader,
                        y_val=y_all[va_mask], y_test=y_all[te_mask],
                        prior=prior, prior_source=prior_source,
                        meta_extra={
                            "set": a.set, "model": "fusion_mlp_gru_gat", "view_combination": combo,
                            "split_mode": a.split_mode, "cutoff": a.cutoff, "c": c_rate,
                            "feature_setting": a.feature_setting,
                            "n_train": int(len(tr_ids)), "n_labeled": int(s_train.sum()),
                            "v1_in_dim": v1_in_dim,
                        },
                    )
                    mt = res["metrics"]
                    ate_mean = res["alpha_test"].mean(axis=0)
                    mt["alpha_v1_mean"] = round(float(ate_mean[0]), 6)
                    mt["alpha_v2_mean"] = round(float(ate_mean[1]), 6)
                    mt["alpha_v3_mean"] = round(float(ate_mean[2]), 6)
                    rows.append(mt)
                    print(f"  combo={combo:3s} c={c_rate} seed={seed} {loss_name:4s} pi={prior:.3f} "
                          f"ep={mt['best_epoch']:2d} test PR-AUC={mt['pr_auc']:.3f} "
                          f"MacroF1(tval)={mt['macro_f1_tval']:.3f} ({mt['secs']}s)")
                    for sp_name, ids_sp, zs, als, ys in [
                        ("val", va_ids, res["z_val"], res["alpha_val"], y_all[va_mask]),
                        ("test", te_ids, res["z_test"], res["alpha_test"], y_all[te_mask]),
                    ]:
                        preds.append(pd.DataFrame({
                            "sample_id": ids_sp, "split": sp_name, "y_true": ys,
                            "score": zs,
                            "alpha_v1": als[:, 0], "alpha_v2": als[:, 1], "alpha_v3": als[:, 2],
                            "c": c_rate, "seed": seed, "loss": loss_name,
                            "pn_weight": a.pn_weight if loss_name == "pn" else "-",
                            "view_combination": combo, "split_mode": a.split_mode, "cutoff": a.cutoff,
                        }))

    rep_dir = Path(a.report_dir)
    rep_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(a.out_dir) / f"set_{a.set}" / a.cutoff
    out_dir.mkdir(parents=True, exist_ok=True)
    key = ["view_combination", "split_mode", "cutoff", "c", "seed", "loss", "pn_weight", "feature_setting"]
    merge_save(pd.DataFrame(rows), rep_dir / f"fusion_{a.set}_{a.cutoff}.csv", key, csv=True)
    merge_save(pd.concat(preds, ignore_index=True).assign(feature_setting=a.feature_setting),
               out_dir / "predictions.parquet", key + ["split", "sample_id"], csv=False)
    with open(out_dir / "run_manifest.jsonl", "a", encoding="utf-8") as f:      # moi lan chay them 1 dong
        f.write(json.dumps({**vars(a), "v1_columns": "View1Inputs(55)" if need_v1 else None}) + "\n")


def merge_save(new: pd.DataFrame, path: Path, key: list, csv: bool) -> None:
    """Gop voi file cu: dong cung khoa duoc thay, dong khac giu nguyen."""
    if path.exists():
        old = pd.read_csv(path) if csv else pd.read_parquet(path)
        for c in key:
            if c not in old.columns:                     # file tu phien ban cu (chua co pn_weight ...)
                old[c] = "pre_sync" if c == "pn_weight" else np.nan   # ket qua truoc khi dong bo (PN cu = balanced)
        k_new = set(map(tuple, new[key].astype(str).to_numpy()))
        old = old[[tuple(r) not in k_new for r in old[key].astype(str).to_numpy()]]
        new = pd.concat([old, new], ignore_index=True)
    if csv:
        new.to_csv(path, index=False)
    else:
        new.to_parquet(path, index=False)


if __name__ == "__main__":
    main()
