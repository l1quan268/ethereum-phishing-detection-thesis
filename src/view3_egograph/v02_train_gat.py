#!/usr/bin/env python3
"""
V3-02 - Chay View 3 rieng (tuong ung to hop '3' trong RQ3), cung giao thuc voi src/fusion/.

Giao thuc: file chia chung (--split-file), PU mask tao lai theo train cua file chia (make_pu_masks),
PN-count (mac dinh) | PN-balanced | nnPU (pi_U = (1-c)pi/(1-c pi)), dung som PR-AUC Val (patience 20, toi da 200),
t_val = toi da Macro-F1 Val; bao cao them nguong 0.5. Chuan hoa dac trung fit CHI tren Train.
Dau vao : data/processed/view3/<tag>/set_<X>/view3_graphs.npz  (v01_build_graphs.py)
Dau ra  : reports/view3/v02_<tag>_<X>_<cutoff>.csv   (gop theo khoa, chay lai khong de)
          data/processed/view3/<tag>/set_<X>/preds/<cutoff>/predictions.csv
          (tuy chon --save-emb) .../emb_c<c>_s<seed>_<loss>.npz: sample_id, x3, has_v3 -> dung tam cho
          src/fusion/train_fusion.py --v3-npz (embedding DONG BANG, in-sample o Train: chi de thu nghiem).
Chay    : python -m scripts.run --name view3_gat_A --outputs reports/view3/v02_B_k64_A_temporal_default.csv
              -- src.view3_egograph.v02_train_gat --set A --split-file data/processed/splits/set_A/temporal_default.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.view3_egograph.dataset import View3Dataset, View3GraphStore, view3_collate_fn  # noqa: E402
from src.view3_egograph.encoder import View3Classifier  # noqa: E402


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _move_batch(batch: dict, dev: torch.device) -> dict:
    return {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


def _predict(model, loader, dev: torch.device | None = None):
    model.eval()
    if dev is None:
        dev = next(model.parameters()).device
    zs, hs = [], []
    with torch.no_grad():
        for b in loader:
            b = _move_batch(b, dev)
            h = model.encode(b)
            zs.append(model.head(h).squeeze(-1).detach().cpu().numpy())
            hs.append(h.detach().cpu().numpy())
    return np.concatenate(zs), np.concatenate(hs)


def run_one(store, ids, y, splits, s_train, loss, prior, a, seed):
    """Huan luyen 1 lan, tra ve (info, z_all, h_all) theo thu tu ids."""
    from src.fusion.dataset import StratifiedPUBatchSampler
    from src.fusion.evaluator import average_precision, sigmoid
    from src.fusion.trainer import pu_loss

    torch.manual_seed(seed); np.random.seed(seed)
    dev = _resolve_device(getattr(a, "device", "auto"))
    tr, va = np.where(splits == "train")[0], np.where(splits == "val")[0]
    ds_tr = View3Dataset(store, [ids[i] for i in tr], s_train)
    if loss == "nnpu":
        tr_loader = DataLoader(ds_tr, batch_sampler=StratifiedPUBatchSampler(s_train, a.batch_size, seed),
                               collate_fn=view3_collate_fn)
    else:
        tr_loader = DataLoader(ds_tr, batch_size=a.batch_size, shuffle=True, collate_fn=view3_collate_fn,
                               generator=torch.Generator().manual_seed(seed))
    va_loader = DataLoader(View3Dataset(store, [ids[i] for i in va]), batch_size=512, collate_fn=view3_collate_fn)
    model = View3Classifier(hidden=a.hidden, dropout=a.dropout, layers=a.layers, aggr=a.aggr).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    epochs = a.fixed_epochs or a.max_epochs
    best, best_ep, bad, n_back, state = -1.0, 0, 0, 0, None
    for ep in range(1, epochs + 1):
        model.train()
        for b in tr_loader:
            b = _move_batch(b, dev)
            z = model(b)
            l, back = pu_loss(z, b["label"], loss, prior, a.pn_weight)
            n_back += int(back)
            opt.zero_grad(); l.backward(); opt.step()
        if a.fixed_epochs:
            continue
        zv, _ = _predict(model, va_loader, dev)
        ap_v = average_precision(y[va], sigmoid(zv))
        if ap_v > best + 1e-12:                          # bang nhau -> giu epoch som hon (nhu src/fusion)
            best, best_ep, bad = ap_v, ep, 0
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    if state is not None:
        model.load_state_dict(state)
    else:
        best_ep = epochs
    all_loader = DataLoader(View3Dataset(store, ids), batch_size=512, collate_fn=view3_collate_fn)
    z, h = _predict(model, all_loader, dev)
    return {"best_epoch": best_ep, "nnpu_back_steps": n_back}, z, h


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="A", choices=["A", "B", "C"])
    ap.add_argument("--level", default="B", choices=["A", "B"])
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--split-file", default=None, help="file chia chung data/processed/splits/set_<X>/*.csv")
    ap.add_argument("--split-col", default="split")
    ap.add_argument("--cutoff", default=None, help="ten kich ban (mac dinh = ten file chia)")
    ap.add_argument("--label-rates", default="1.0,0.5,0.25")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--losses", default="pn,nnpu")
    ap.add_argument("--pn-weight", default="count", choices=["count", "balanced"])
    ap.add_argument("--prior-mode", default="formula", choices=["formula", "true_u"])
    ap.add_argument("--prior", type=float, default=None)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--aggr", default="max", choices=["max", "sum"])
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--fixed-epochs", type=int, default=0)
    ap.add_argument("--save-emb", action="store_true")
    ap.add_argument("--keep-truncated", action="store_true",
                    help="ablation: giu dac trung nut truncated (mac dinh bo vi ro ri tuong lai)")
    ap.add_argument("--keep-popularity", action="store_true",
                    help="bien the: giu 6 dac trung nut do pho bien doi tac (mac dinh bo; ket qua hau to _v3pop)")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--data-dir", default=str(ROOT / "data/processed/view3"))
    ap.add_argument("--out-dir", default=None, help="thu muc ghi predictions/emb (mac dinh trong --data-dir)")
    ap.add_argument("--report-dir", default=str(ROOT / "reports/view3"))
    a = ap.parse_args(argv)

    from src.benchmark.pu_masks import load_eval_labels, load_pu_view, make_pu_masks
    from src.fusion.evaluator import best_threshold_macro_f1, evaluate_logits, sigmoid
    from src.fusion.trainer import resolve_prior

    tag = f"{a.level}_k{a.k}"
    d = Path(a.data_dir) / tag / f"set_{a.set}"
    drop_trunc = not a.keep_truncated
    drop_pop = not a.keep_popularity
    cfg_suffix = ("" if drop_trunc else "_trunc") + ("" if drop_pop else "_v3pop")   # bien the khong de len ket qua chinh
    feature_config = f"{tag}{cfg_suffix}"
    store = View3GraphStore(d / "view3_graphs.npz", drop_truncated=drop_trunc, drop_popularity=drop_pop)
    ev = load_eval_labels(a.set)[["sample_id", "group_id", "split", "y_true"]].drop_duplicates("sample_id")
    ev["sample_id"] = ev["sample_id"].astype(str)
    cutoff = a.cutoff or (Path(a.split_file).stem if a.split_file else "benchmark_default")
    if a.split_file:
        from src.view2_sequence.v01_build_sequences import load_split_override
        ov = load_split_override(a.split_file, a.split_col)
        ev["split"] = ev["sample_id"].map(ov)
        if ev["split"].isna().any():
            raise ValueError("split_file thieu mot so sample_id")
    ids = ev["sample_id"].tolist()
    y = ev["y_true"].to_numpy(int)
    splits = ev["split"].to_numpy()
    tr, va, te = splits == "train", splits == "val", splits == "test"
    store.fit_scaler([s for s, m in zip(ids, tr) if m])                       # chuan hoa CHI tren Train
    split_mode = "random" if cutoff.startswith("random") else "temporal"
    dev = _resolve_device(a.device)
    print(f"View 3 | bo {a.set} | {feature_config} | drop_truncated={drop_trunc} | drop_popularity={drop_pop} | {cutoff} | {len(ids)} vi | device={dev} | torch {torch.__version__}")

    rows, preds = [], []
    pdir = f"{cutoff}{cfg_suffix}"
    out = (Path(a.out_dir) / tag / f"set_{a.set}" / "preds" / pdir) if a.out_dir else (d / "preds" / pdir)
    for c in [float(x) for x in a.label_rates.split(",")]:
        for seed in [int(x) for x in a.seeds.split(",")]:
            if a.split_file:
                pm = make_pu_masks(ev[["sample_id", "group_id", "split", "y_true"]], rates=[c], seeds=[seed])
            else:
                pm = load_pu_view(a.set, label_rate=c, seed=seed)
            pm = pm[pm["split"] == "train"][["sample_id", "s_observed"]].drop_duplicates("sample_id")
            s_map = dict(zip(pm["sample_id"].astype(str), pm["s_observed"].fillna(0).astype(int)))
            s_train = np.array([s_map.get(s, 0) for s, m in zip(ids, tr) if m], dtype=int)
            assert ((s_train == 1) <= (y[tr] == 1)).all()
            for loss in a.losses.split(","):
                if loss == "nnpu" and c >= 1.0:
                    continue
                prior, prior_src = resolve_prior(c, loss, y[tr], s_train, a.prior_mode, a.prior)
                t0 = time.time()
                info, z, h = run_one(store, ids, y, splits, s_train, loss, prior, a, seed)
                t_val = best_threshold_macro_f1(y[va], sigmoid(z[va]))
                val_mt = evaluate_logits(y[va], z[va], t_val)
                mt = evaluate_logits(y[te], z[te], t_val)
                rows.append({"view_combination": "3", "set": a.set, "level": a.level, "k": a.k,
                             "feature_config": feature_config, "v3_drop_truncated": drop_trunc,
                             "v3_drop_popularity": drop_pop,
                             "split_mode": split_mode, "cutoff": cutoff, "c": c, "seed": seed, "loss": loss,
                             "pn_weight": a.pn_weight if loss == "pn" else "-",
                             "prior_mode": a.prior_mode if loss == "nnpu" else "none_pn",
                             "prior_value": round(prior, 6), "prior": round(prior, 6), "prior_source": prior_src,
                             "val_pr_auc": val_mt["pr_auc"], "val_roc_auc": val_mt["roc_auc"],
                             "val_macro_f1_tval": val_mt["macro_f1_tval"],
                             **info, "secs": round(time.time() - t0, 1), **mt})
                print(f"  c={c} seed={seed} {loss:4s} pi={prior:.3f} ep={info['best_epoch']:3d} "
                      f"PR-AUC={mt['pr_auc']:.3f} MacroF1={mt['macro_f1_tval']:.3f} ({rows[-1]['secs']}s)", flush=True)
                preds.append(pd.DataFrame({"sample_id": ids, "split": splits, "y_true": y, "score_logit": z,
                                           "score_prob": sigmoid(z), "c": c, "seed": seed, "loss": loss,
                                           "cutoff": cutoff, "view_combination": "3",
                                           "feature_config": feature_config, "v3_drop_truncated": drop_trunc,
                                           "v3_drop_popularity": drop_pop}))
                if a.save_emb:
                    out.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(out / f"emb_c{c}_s{seed}_{loss}.npz", sample_id=np.asarray(ids),
                                        x3=h.astype(np.float32),
                                        has_v3=np.asarray([store.n_neighbors[store.pos[s]] > 0 for s in ids]))

    rep = Path(a.report_dir); rep.mkdir(parents=True, exist_ok=True)
    f = rep / f"v02_{feature_config}_{a.set}_{cutoff}.csv"
    R = pd.DataFrame(rows)
    key = ["view_combination", "split_mode", "cutoff", "c", "seed", "loss", "pn_weight"]
    if f.exists():
        old = pd.read_csv(f)
        old = old.merge(R[key], on=key, how="left", indicator=True)
        old = old[old["_merge"] == "left_only"].drop(columns="_merge")
        R = pd.concat([old, R], ignore_index=True)
    R.to_csv(f, index=False)
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(preds, ignore_index=True).to_csv(out / "predictions.csv", index=False)
    cols = ["c", "loss", "pr_auc", "roc_auc", "macro_f1_tval", "ece", "brier", "best_epoch"]
    print(R.groupby(["c", "loss"])[cols[2:]].agg(["mean", "std"]).round(4).to_string())
    print(f"-> {f}")


if __name__ == "__main__":
    main()
