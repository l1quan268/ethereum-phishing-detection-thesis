#!/usr/bin/env python3
"""
CLI huan luyen & danh gia khung Fusion (View 1 + View 2 + View 3) cho RQ1-RQ3.

Giao thuc (De_xuat_thong_nhat_RQ1_RQ2_RQ3_Fusion123.md, dong bo voi View 1 v02_train.py):
  View 1 : View1Inputs (55 cot no_age_rec, fit tren Train, khong cot __missing) + View1MLPEncoder cua View 1
  PN     : --pn-weight count (mac dinh, BCE khong trong so) | balanced (do nhay, cong thuc cu mean_P + mean_U)
  nnPU   : U = {s = 0}, pi_U = (1-c)pi/(1-c pi); batch phan tang L/U (--nnpu-batching stratified)
  Dung som PR-AUC Val, patience 20, toi da 200 epoch; t_val = toi da Macro-F1 Val (bang nhau -> gan 0.5)
  View 3 : dac trung nut `truncated` va 6 dac trung do pho bien doi tac bi dat = 0 khi nap (ban chinh);
           --v3-keep-truncated / --v3-keep-popularity = bien the, ghi vao fusion_<X>_<cutoff>_v3trunc / _v3pop.csv
           va out-dir <cutoff>_v3trunc / _v3pop (khong de len ket qua chinh).

Dau ra MOI lan chay (combo x c x seed x loss):
  <report-dir>/fusion_<X>_<cutoff>.csv  : 1 dong, GOP vao file cu theo khoa RESULT_KEY (khong ghi de dong khac).
      Cot: khoa (set, cutoff, split_mode, view_combination, loss, pn_weight, c, seed, prior_mode, prior_value,
      feature_config, v3_tag, v3_drop_truncated, v3_drop_popularity), Test tai t_val (pr_auc, roc_auc, macro_f1_tval, f1_p_tval,
      recall_p_tval, precision_p_tval, t_val), Test tai 0.5 (macro_f1_05, recall_p_05, precision_p_05),
      ece (10 bins, xac suat tho), brier, Val (val_pr_auc, val_roc_auc, val_macro_f1_tval), huan luyen
      (best_epoch, n_train, n_train_p_labeled, n_val, n_test, n_test_p, base_rate_test, train_seconds, device).
      Chi so KHONG lam tron (tinh lai tu file du doan khop < 1e-9).
  <out-dir>/set_<X>/<cutoff>/preds/<combo>_<loss>_c<c>_s<seed>.parquet : du doan tung mau Val/Test
      (sample_id, split, y_true, s, logit, prob, alpha_v1..3, has_v2, has_v3 + cac khoa cua lan chay).

Chuoi View 2 phai duoc dung RIENG cho file chia (tu vung / nguong fit tren Train): tim
data/processed/view2/<tag>/<ten file chia>/set_<X> (hoac alias trong SPLIT_ALIASES, vd 10m_full -> temporal_default);
khong co -> bao loi, va cot split trong view2_index.csv phai trung file chia.

Vi du:
  python -m src.fusion.train_fusion --set A --combos 1,2,12 --split-file data/processed/splits/set_A/10m_full.csv --cutoff 10m_full --label-rates 1.0 --seeds 0 --losses pn --fixed-epochs 2
Goi tu Python (scripts/run_experiments.py): runner = FusionRunner(parse_args([...])); row, preds = runner.run(combo, c, seed, loss); runner.save(row, preds)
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

from src.analysis.experiment_plan import SPLIT_ALIASES, preds_filename, resolve_data_root  # noqa: E402
from src.benchmark.dataset_loader import BenchmarkPaths  # noqa: E402
from src.benchmark.pu_masks import OUT_DIR as PU_OUT_DIR, load_eval_labels, load_pu_view, make_pu_masks  # noqa: E402
from src.fusion.dataset import MultiViewDataset, StratifiedPUBatchSampler, fusion_collate_fn  # noqa: E402
from src.fusion.encoders import View1MLPEncoder, View2SequenceEncoder, View3EmbeddingEncoder, View3GraphEncoder  # noqa: E402
from src.fusion.evaluator import sigmoid  # noqa: E402
from src.fusion.model import VALID_COMBOS, FusionClassifier, combo_to_mask  # noqa: E402
from src.fusion.trainer import PUTrainer, TrainConfig, resolve_prior  # noqa: E402
from src.view1_account import spec as v1_spec  # noqa: E402
from src.view1_account.encoder import View1Inputs  # noqa: E402
from src.view1_account.v01_build_features import OUT_DIR as V1_OUT_DIR, load_features  # noqa: E402
from src.view2_sequence.encoder import TOKENS  # noqa: E402
from src.view2_sequence.v01_build_sequences import load_split_override  # noqa: E402
from src.view3_egograph.dataset import View3GraphStore  # noqa: E402

# Khoa gop file ket qua (moi khoa = 1 lan chay)
RESULT_KEY = ["set", "view_combination", "split_mode", "cutoff", "c", "seed", "loss", "pn_weight", "prior_mode",
              "feature_setting", "v3_tag", "v3_drop_truncated", "v3_drop_popularity"]
PRED_KEY_COLS = ["set", "cutoff", "split_mode", "view_combination", "loss", "pn_weight", "c", "seed",
                 "prior_mode", "feature_config", "v3_tag", "v3_drop_truncated", "v3_drop_popularity"]


def _resolve_v2_dir(
    v2_dir_arg: str | None,
    v2_tag: str,
    split_file: str | None,
    set_name: str,
    root: Path = ROOT,
) -> Path:
    """
    Thu muc chuoi View 2 cho file chia. Khong co -> FileNotFoundError (KHONG am tham dung chuoi cua file chia khac,
    vi tu vung method / nguong gia tri ERC-20 fit tren Train cua tung file chia).
    """
    if v2_dir_arg:
        return Path(v2_dir_arg)
    base = Path(root) / "data/processed/view2" / v2_tag
    if not split_file:
        return base / f"set_{set_name}"
    stem = Path(split_file).stem
    names = [stem] + ([SPLIT_ALIASES[stem]] if stem in SPLIT_ALIASES else [])
    tried = []
    for name in names:
        cand = base / name / f"set_{set_name}"
        tried.append(cand.as_posix())
        if (cand / "view2_sequences.npz").exists():
            return cand
    raise FileNotFoundError(
        f"Khong tim thay chuoi View 2 cho file chia '{stem}' (bo {set_name}). Da tim: {tried}. "
        f"Moi file chia can bo chuoi rieng; chay: python -m src.view2_sequence.v01_build_sequences "
        f"--set {set_name} --split-file {split_file}"
    )


def fusion_input_paths(a: argparse.Namespace) -> dict:
    """
    Danh sach CHINH XAC cac file du lieu FusionRunner doc cho (bo, file chia, combos) - cung duong dan voi
    load_eval_labels / load_features / _resolve_v2_dir / View3GraphStore. Dung cho --dry-run va dong goi Kaggle.
    Thieu chuoi View 2 -> FileNotFoundError (giong luc chay).
    """
    root = resolve_data_root(a.data_root)
    combos = [c.strip() for c in a.combos.split(",") if c.strip()]
    out = {"eval_labels": root / PU_OUT_DIR / f"set_{a.set}" / "eval_labels.csv"}
    if a.split_file:
        out["split_file"] = Path(a.split_file)
    else:                                                      # khong co file chia -> doc mask PU co san
        out["pu_masks"] = root / PU_OUT_DIR / f"set_{a.set}" / "pu_masks.csv"
    if any("1" in c for c in combos):
        d = root / V1_OUT_DIR / f"set_{a.set}"
        out["v1_features"], out["v1_meta"] = d / "features.parquet", d / "meta.csv"
    if any("2" in c for c in combos):
        d2 = _resolve_v2_dir(a.v2_dir, a.v2_tag, a.split_file, a.set, root=root)
        out["v2_sequences"], out["v2_index"] = d2 / "view2_sequences.npz", d2 / "view2_index.csv"
    if any("3" in c for c in combos):
        if a.v3_npz:
            out["v3_npz"] = Path(a.v3_npz)
        else:
            v3_dir = Path(a.v3_dir) if a.v3_dir else root / "data/processed/view3"
            out["v3_graphs"] = Path(a.v3_graphs) if a.v3_graphs else v3_dir / a.v3_tag / f"set_{a.set}" / "view3_graphs.npz"
    return out


def check_v2_split(v2_index: pd.DataFrame, eval_df: pd.DataFrame, v2_dir: Path) -> None:
    """Cot split cua view2_index.csv phai trung file chia dang dung (bao dam tu vung fit dung Train)."""
    v2 = v2_index[["sample_id", "split"]].copy()
    v2["sample_id"] = v2["sample_id"].astype(str)
    chk = eval_df[["sample_id", "split"]].merge(v2, on="sample_id", how="left", suffixes=("", "_v2"))
    n_miss = int(chk["split_v2"].isna().sum())
    n_bad = int((chk["split_v2"].notna() & (chk["split"] != chk["split_v2"])).sum())
    if n_miss or n_bad:
        raise ValueError(
            f"Chuoi View 2 o {Path(v2_dir).as_posix()} khong khop file chia: {n_miss} mau thieu, {n_bad} mau khac split. "
            f"Hay dung lai chuoi bang v01_build_sequences --split-file <file chia>."
        )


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


def make_pred_frame(
    sample_ids, split: str, y_true, logits, alpha, keys: dict,
    has_v2=None, has_v3=None, s=None,
) -> pd.DataFrame:
    """Du doan tung mau cua 1 lan chay: logit giu nguyen float tu mo hinh, prob = sigmoid(logit) (giong evaluator)."""
    n = len(sample_ids)
    z = np.asarray(logits)
    al = np.asarray(alpha, dtype=np.float32)

    def _flag(v):
        return pd.array([pd.NA] * n, dtype="boolean") if v is None else pd.array(np.asarray(v, dtype=bool), dtype="boolean")

    df = pd.DataFrame({
        "sample_id": [str(x) for x in sample_ids],
        "split": split,
        "y_true": np.asarray(y_true, dtype=int),
        "s": pd.array([pd.NA] * n, dtype="Int8") if s is None else pd.array(np.asarray(s), dtype="Int8"),
        "logit": z,
        "prob": sigmoid(z),
        "alpha_v1": al[:, 0], "alpha_v2": al[:, 1], "alpha_v3": al[:, 2],
        "has_v2": _flag(has_v2), "has_v3": _flag(has_v3),
    })
    for k in PRED_KEY_COLS:
        v = keys.get(k, None)
        df[k] = "" if v is None or (isinstance(v, float) and np.isnan(v)) else v
    df["v3_drop_truncated"] = df["v3_drop_truncated"].astype(str)
    df["v3_drop_popularity"] = df["v3_drop_popularity"].astype(str)
    df["c"] = df["c"].astype(float)
    df["seed"] = df["seed"].astype(int)
    return df


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="A", choices=["A", "B", "C"])
    ap.add_argument("--combos", default="12", help="danh sach to hop trong 1,2,3,12,13,23,123")
    ap.add_argument("--feature-setting", default="no_age_rec", choices=list(v1_spec.ABLATIONS))
    ap.add_argument("--split-file", default=None, help="CSV sample_id -> split (khong sua samples_*.csv)")
    ap.add_argument("--split-col", default="split")
    ap.add_argument("--split-mode", default="temporal", choices=["temporal", "random"])
    ap.add_argument("--cutoff", default="temporal_default")
    ap.add_argument("--data-root", default=str(ROOT),
                    help="thu muc goc chua data/processed/... (mac dinh repo; Kaggle: noi da lien ket du lieu)")
    ap.add_argument("--v2-dir", default=None, help="thu muc chua view2_sequences.npz va view2_index.csv")
    ap.add_argument("--v2-tag", default="extended_dup1")
    ap.add_argument("--v3-graphs", default=None, help="duong dan view3_graphs.npz (end-to-end GAT)")
    ap.add_argument("--v3-dir", default=None, help="mac dinh <data-root>/data/processed/view3")
    ap.add_argument("--v3-tag", default="B_k64")
    ap.add_argument("--v3-layers", type=int, default=2)
    ap.add_argument("--v3-aggr", default="max", choices=["max", "sum"])
    ap.add_argument("--v3-npz", default=None, help="npz tuy chon cho View 3 (keys: x3, sample_id)")
    ap.add_argument("--v3-keep-truncated", action="store_true",
                    help="ablation: giu dac trung nut truncated (mac dinh bo vi ro ri tuong lai). "
                         "Chi tac dung voi duong --v3-graphs / --v3-tag, KHONG anh huong --v3-npz")
    ap.add_argument("--v3-keep-popularity", action="store_true",
                    help="bien the: giu 6 dac trung nut do pho bien doi tac (mac dinh bo; ket qua hau to _v3pop). "
                         "Chi tac dung voi duong --v3-graphs / --v3-tag, KHONG anh huong --v3-npz")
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
    return ap.parse_args(argv)


class FusionRunner:
    """Nap du lieu 1 lan cho (bo, file chia), roi chay tung lan (combo, c, seed, loss) dung chung du lieu."""

    def __init__(self, a: argparse.Namespace, log=print):
        self.a = a
        self.log = log
        self.data_root = resolve_data_root(a.data_root)
        self.input_files = fusion_input_paths(a)                  # cac file se doc (kiem tra / dong goi)
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
        self.combos = [c.strip() for c in a.combos.split(",") if c.strip()]
        for c in self.combos:
            if c not in VALID_COMBOS:
                raise ValueError(f"combo khong hop le: {c}")
        need_v1 = any("1" in c for c in self.combos)
        need_v2 = any("2" in c for c in self.combos)
        need_v3 = any("3" in c for c in self.combos)
        log(f"Fusion | set {a.set} | combos={a.combos} | cutoff={a.cutoff} | device={self.device} | torch {torch.__version__}")

        paths = BenchmarkPaths(root=self.data_root)
        eval_df = load_eval_labels(a.set, paths=paths)[["sample_id", "group_id", "split", "y_true", "age_bucket"]]
        eval_df = eval_df.drop_duplicates("sample_id").reset_index(drop=True)
        eval_df["sample_id"] = eval_df["sample_id"].astype(str)
        if a.split_file:
            ov = load_split_override(a.split_file, a.split_col)
            eval_df["split"] = eval_df["sample_id"].map(ov)
            if eval_df["split"].isna().any():
                raise ValueError("split_file thieu mot so sample_id cua eval_labels")
            used = eval_df[eval_df["split"].isin(["train", "val", "test"])]
            if (used.groupby("group_id")["split"].nunique() > 1).any():
                raise ValueError("split_file tach group_id qua nhieu tap")
        self.eval_df = eval_df

        sample_ids = eval_df["sample_id"].tolist()
        splits = eval_df["split"].to_numpy()
        self.y_all = eval_df["y_true"].to_numpy(dtype=int)
        self.tr_mask, self.va_mask, self.te_mask = splits == "train", splits == "val", splits == "test"
        self.tr_ids = [s for s, m in zip(sample_ids, self.tr_mask) if m]
        self.va_ids = [s for s, m in zip(sample_ids, self.va_mask) if m]
        self.te_ids = [s for s, m in zip(sample_ids, self.te_mask) if m]

        self.x1_all, self.v1_in_dim = None, None
        if need_v1:
            X1_raw, _ = load_features(a.set, config=a.feature_setting, root=self.data_root)
            X1_raw = X1_raw.loc[sample_ids]
            v1_inputs = View1Inputs(a.feature_setting).fit(X1_raw.loc[self.tr_mask])      # fit CHI tren Train
            self.x1_all = v1_inputs.transform(X1_raw)                                       # (n, 55)
            self.v1_in_dim = v1_inputs.in_dim

        self.v2_data, self.v2_index, self.v2_vocab, self.v2_dir = None, None, None, None
        if need_v2:
            self.v2_dir = _resolve_v2_dir(a.v2_dir, a.v2_tag, a.split_file, a.set, root=self.data_root)
            self.v2_data = dict(np.load(self.v2_dir / "view2_sequences.npz"))
            self.v2_index = pd.read_csv(self.v2_dir / "view2_index.csv")
            if a.split_file:
                check_v2_split(self.v2_index, eval_df, self.v2_dir)
            self.v2_vocab = {k: int(max(self.v2_data[k].max() + 1, 2)) for k in TOKENS}

        self.x3_all, self.v3_in_dim, self.v3_store, self.v3_path = None, None, None, None
        if need_v3:
            if a.v3_npz:
                z3 = dict(np.load(a.v3_npz))
                sid_map = {str(s): i for i, s in enumerate(z3["sample_id"])}
                self.x3_all = np.asarray(z3["x3"], dtype=np.float32)[[sid_map[s] for s in sample_ids]]
                self.v3_in_dim = self.x3_all.shape[1]
            else:
                v3_dir = Path(a.v3_dir) if a.v3_dir else self.data_root / "data/processed/view3"
                self.v3_path = Path(a.v3_graphs) if a.v3_graphs else v3_dir / a.v3_tag / f"set_{a.set}" / "view3_graphs.npz"
                self.v3_store = View3GraphStore(self.v3_path, drop_truncated=not a.v3_keep_truncated,
                                                drop_popularity=not a.v3_keep_popularity).fit_scaler(self.tr_ids)
        if a.v3_keep_popularity and self.v3_store is None:
            log("  [canh bao] --v3-keep-popularity bi bo qua (khong dung duong --v3-graphs / --v3-tag)")
        if a.v3_keep_truncated and self.v3_store is None:
            log("  [canh bao] --v3-keep-truncated bi bo qua (khong dung duong --v3-graphs / --v3-tag)")
        self.keep_trunc_run = bool(a.v3_keep_truncated and self.v3_store is not None)
        self.keep_pop_run = bool(a.v3_keep_popularity and self.v3_store is not None)
        # bien the khong de len ket qua chinh: _v3trunc (giu truncated), _v3pop (giu do pho bien doi tac)
        self.run_suffix = ("_v3trunc" if self.keep_trunc_run else "") + ("_v3pop" if self.keep_pop_run else "")

        self.ds_va = self._dataset(self.va_ids, self.va_mask, self.y_all[self.va_mask])
        self.ds_te = self._dataset(self.te_ids, self.te_mask, self.y_all[self.te_mask])
        self.va_loader = DataLoader(self.ds_va, batch_size=512, shuffle=False, collate_fn=fusion_collate_fn)
        self.te_loader = DataLoader(self.ds_te, batch_size=512, shuffle=False, collate_fn=fusion_collate_fn)
        self._tr_cache: dict = {}

        self.rep_dir = Path(a.report_dir)
        self.out_dir = Path(a.out_dir) / f"set_{a.set}" / f"{a.cutoff}{self.run_suffix}"
        self.rep_path = self.rep_dir / f"fusion_{a.set}_{a.cutoff}{self.run_suffix}.csv"
        self._manifest_written = False

    # ------------------------------------------------------------ du lieu
    def _dataset(self, ids, mask, labels) -> MultiViewDataset:
        return MultiViewDataset(
            ids,
            x1=self.x1_all[mask] if self.x1_all is not None else None,
            v2_data=self.v2_data, v2_index=self.v2_index,
            x3=self.x3_all[mask] if self.x3_all is not None else None,
            v3_store=self.v3_store,
            labels=labels,
        )

    def _has_v2(self, ds: MultiViewDataset):
        return None if ds.v2_mask is None else (ds.v2_mask.sum(1) > 0)

    def _has_v3(self, ids):
        if self.v3_store is not None:
            return np.array([self.v3_store.n_neighbors[self.v3_store.pos[s]] > 0 for s in ids], dtype=bool)
        if self.x3_all is not None:
            return np.ones(len(ids), dtype=bool)
        return None

    def train_set(self, c_rate: float, seed: int):
        """Nhan PU s cua Train cho (c, seed); giu 1 muc trong cache (cac lan chay lien tiep dung chung)."""
        key = (float(c_rate), int(seed))
        if key in self._tr_cache:
            return self._tr_cache[key]
        a = self.a
        if a.split_file:
            pm = make_pu_masks(self.eval_df[["sample_id", "group_id", "split", "y_true"]], rates=[c_rate], seeds=[seed])
        else:
            pm = load_pu_view(a.set, label_rate=c_rate, seed=seed, paths=BenchmarkPaths(root=self.data_root))
        pm = pm[pm["split"] == "train"][["sample_id", "s_observed"]].drop_duplicates("sample_id")
        pm["sample_id"] = pm["sample_id"].astype(str)
        s_map = dict(zip(pm["sample_id"], pm["s_observed"].fillna(0).astype(int)))
        s_train = np.array([s_map.get(sid, 0) for sid in self.tr_ids], dtype=int)
        y_train_true = self.y_all[self.tr_mask]
        assert ((s_train == 1) <= (y_train_true == 1)).all(), "s_train co mau khong phai P"
        if c_rate >= 1.0:
            assert int(s_train.sum()) == int(y_train_true.sum()), (
                f"c=1.0 nhung s_train.sum()={s_train.sum()} != y_train.sum()={y_train_true.sum()}")
        ds_tr = self._dataset(self.tr_ids, self.tr_mask, s_train)
        self._tr_cache = {key: (ds_tr, s_train)}
        return ds_tr, s_train

    # ------------------------------------------------------------ 1 lan chay
    def keys_for(self, combo: str, c_rate: float, seed: int, loss_name: str) -> dict:
        a = self.a
        has3 = "3" in combo
        return {
            "set": a.set, "cutoff": a.cutoff, "split_mode": a.split_mode, "view_combination": combo,
            "loss": loss_name, "pn_weight": a.pn_weight if loss_name == "pn" else "-",
            "c": float(c_rate), "seed": int(seed), "prior_mode": a.prior_mode,
            "feature_config": a.feature_setting,
            "v3_tag": (a.v3_tag if self.v3_store is not None else "npz") if has3 else np.nan,
            "v3_drop_truncated": (not self.keep_trunc_run) if (has3 and self.v3_store is not None) else np.nan,
            "v3_drop_popularity": (not self.keep_pop_run) if (has3 and self.v3_store is not None) else np.nan,
        }

    def run(self, combo: str, c_rate: float, seed: int, loss_name: str):
        """Huan luyen + danh gia 1 lan chay. Tra ve (row, preds) hoac (None, None) neu bo qua (nnPU o c = 1)."""
        a = self.a
        if combo not in self.combos:
            raise ValueError(f"combo {combo} chua duoc nap du lieu (combos={self.combos})")
        if loss_name == "nnpu" and c_rate >= 1.0:
            return None, None
        ds_tr, s_train = self.train_set(c_rate, seed)
        y_tr = self.y_all[self.tr_mask]
        prior, prior_source = resolve_prior(c=c_rate, loss_name=loss_name, y_train=y_tr, s_train=s_train,
                                            prior_mode=a.prior_mode, prior_override=a.prior)
        torch.manual_seed(seed)
        np.random.seed(seed)
        g = torch.Generator().manual_seed(seed)
        if loss_name == "nnpu" and a.nnpu_batching == "stratified":
            tr_loader = DataLoader(ds_tr, batch_sampler=StratifiedPUBatchSampler(s_train, a.batch_size, seed),
                                   collate_fn=fusion_collate_fn)
        else:
            tr_loader = DataLoader(ds_tr, batch_size=a.batch_size, shuffle=True, generator=g,
                                   collate_fn=fusion_collate_fn)
        model = build_model_for_combo(combo, self.v1_in_dim, self.v2_vocab, self.v3_in_dim, a.emb, a.hidden,
                                      a.dropout, v3_layers=a.v3_layers, v3_aggr=a.v3_aggr)
        tcfg = TrainConfig(lr=a.lr, weight_decay=a.weight_decay, batch_size=a.batch_size,
                           max_epochs=a.max_epochs, patience=a.patience, fixed_epochs=a.fixed_epochs,
                           seed=seed, loss=loss_name, pn_weight=a.pn_weight, prior_mode=a.prior_mode,
                           prior_override=a.prior, device=self.device)
        keys = self.keys_for(combo, c_rate, seed, loss_name)
        y_va, y_te = self.y_all[self.va_mask], self.y_all[self.te_mask]
        res = PUTrainer(tcfg).fit_eval(
            model, tr_loader, self.va_loader, self.te_loader, y_val=y_va, y_test=y_te,
            prior=prior, prior_source=prior_source,
            meta_extra={
                "set": a.set, "model": "fusion_mlp_gru_gat", "view_combination": combo,
                "split_mode": a.split_mode, "cutoff": a.cutoff, "c": float(c_rate),
                "feature_setting": a.feature_setting, "feature_config": a.feature_setting,
                "v3_tag": keys["v3_tag"], "v3_drop_truncated": keys["v3_drop_truncated"],
                "v3_drop_popularity": keys["v3_drop_popularity"],
                "n_train": int(len(self.tr_ids)), "n_train_p_labeled": int(s_train.sum()),
                "n_labeled": int(s_train.sum()), "n_train_p_true": int(y_tr.sum()),
                "n_val": int(len(self.va_ids)), "n_val_p": int(y_va.sum()),
                "n_test": int(len(self.te_ids)), "n_test_p": int(y_te.sum()),
                "v1_in_dim": self.v1_in_dim,
            },
        )
        mt = res["metrics"]
        ate_mean = res["alpha_test"].mean(axis=0)
        mt["alpha_v1_mean"] = float(ate_mean[0])
        mt["alpha_v2_mean"] = float(ate_mean[1])
        mt["alpha_v3_mean"] = float(ate_mean[2])
        mt["base_rate_test"] = mt.get("base_rate")
        mt["train_seconds"] = mt.get("secs")
        mt.update({
            "max_epochs": a.max_epochs, "patience": a.patience, "fixed_epochs": a.fixed_epochs,
            "nnpu_batching": a.nnpu_batching if loss_name == "nnpu" else "-",
            "split_file": Path(a.split_file).name if a.split_file else "",
            "preds_file": preds_filename(combo, loss_name, keys["pn_weight"], c_rate, seed, a.feature_setting,
                                         a.prior_mode, keys["v3_tag"] if "3" in combo else None),
        })
        u2, u3 = "2" in combo, "3" in combo
        preds = pd.concat([
            make_pred_frame(self.va_ids, "val", y_va, res["z_val"], res["alpha_val"], keys,
                            has_v2=self._has_v2(self.ds_va) if u2 else None,
                            has_v3=self._has_v3(self.va_ids) if u3 else None),
            make_pred_frame(self.te_ids, "test", y_te, res["z_test"], res["alpha_test"], keys,
                            has_v2=self._has_v2(self.ds_te) if u2 else None,
                            has_v3=self._has_v3(self.te_ids) if u3 else None),
        ], ignore_index=True)
        return mt, preds

    def save(self, row: dict, preds: pd.DataFrame) -> Path:
        """Ghi ngay sau moi lan chay: gop dong ket qua theo khoa + 1 file du doan rieng."""
        self.rep_dir.mkdir(parents=True, exist_ok=True)
        pred_dir = self.out_dir / "preds"
        pred_dir.mkdir(parents=True, exist_ok=True)
        merge_save(pd.DataFrame([row]), self.rep_path, RESULT_KEY, csv=True)
        p = pred_dir / row["preds_file"]
        preds.to_parquet(p, index=False)
        if not self._manifest_written:
            with open(self.out_dir / "run_manifest.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({**vars(self.a), "v1_columns": "View1Inputs(55)" if self.x1_all is not None else None,
                                    "v2_dir": self.v2_dir.as_posix() if self.v2_dir else None,
                                    "v3_graphs": self.v3_path.as_posix() if self.v3_path else None}) + "\n")
            self._manifest_written = True
        return p


def main(argv=None):
    a = parse_args(argv)
    runner = FusionRunner(a)
    for c_rate in [float(x) for x in a.label_rates.split(",")]:
        for seed in [int(x) for x in a.seeds.split(",")]:
            for loss_name in a.losses.split(","):
                for combo in runner.combos:
                    mt, preds = runner.run(combo, c_rate, seed, loss_name)
                    if mt is None:
                        continue
                    runner.save(mt, preds)
                    print(f"  combo={combo:3s} c={c_rate} seed={seed} {loss_name:4s} pi={mt['prior_value']:.3f} "
                          f"ep={mt['best_epoch']:2d} test PR-AUC={mt['pr_auc']:.3f} "
                          f"MacroF1(tval)={mt['macro_f1_tval']:.3f} ({mt['secs']}s)")


FLAG_COLS = ("v3_drop_truncated", "v3_drop_popularity")


def _norm_flag(v) -> str:
    s = str(v).strip().lower()
    if s in ("true", "1", "1.0"):
        return "True"
    if s in ("false", "0", "0.0"):
        return "False"
    return ""


def _norm_flag_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Cot co V3 luon la chuoi "True"/"False"/"" (rong = combo khong co V3).

    Tranh truong hop gop voi file cu (cot toan NaN) lam True thanh 1.0,
    khien so khoa bang astype(str) khong khop va sinh dong trung khi chay lai.
    """
    df = df.copy()
    for c in FLAG_COLS:
        if c in df.columns:
            df[c] = df[c].map(_norm_flag).astype(object)
    return df


def merge_save(new: pd.DataFrame, path: Path, key: list, csv: bool) -> None:
    """Gop voi file cu: dong cung khoa duoc thay, dong khac giu nguyen."""
    new = new.copy()
    for c in key:
        if c not in new.columns:
            new[c] = np.nan
    if path.exists():
        old = pd.read_csv(path) if csv else pd.read_parquet(path)
        for c in key:
            if c not in old.columns:                     # file tu phien ban cu (chua co pn_weight ...)
                old[c] = "pre_sync" if c == "pn_weight" else np.nan   # ket qua truoc khi dong bo (PN cu = balanced)
        old = _norm_flag_cols(old)
        new = _norm_flag_cols(new)
        k_new = set(map(tuple, new[key].astype(str).to_numpy()))
        old = old[[tuple(r) not in k_new for r in old[key].astype(str).to_numpy()]]
        new = pd.concat([old, new], ignore_index=True)
    new = _norm_flag_cols(new)
    if csv:
        new.to_csv(path, index=False)
    else:
        new.to_parquet(path, index=False)


if __name__ == "__main__":
    main()
