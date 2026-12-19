"""
Ma tran thuc nghiem RQ1-RQ3 va cac quy uoc dung chung (docs/KE_HOACH_BANG_KET_QUA_RQ1_RQ3.md).

Dung boi: scripts/run_experiments.py (sinh va chay ma tran), src/fusion/train_fusion.py (ten file du doan),
src/analysis/collect_results.py (do phu), make_tables.py (Bang 0-6), make_figures.py (F1-F8).

Quy uoc:
  - Moi lan chay = 1 dong ket qua cua train_fusion, khoa = RUN_KEY (chuan hoa qua normalize_key).
  - Cua so 10m_full = temporal_default (file 10m_full.csv la ban sao tung byte cua temporal_default.csv).
  - Tong ma tran: 180 lan chay (RQ1 90, RQ2 54, RQ3 36).
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

SETS = ("A", "B", "C")
SEEDS = (0, 1, 2)
WINDOWS = ("10m_full", "6m_recent", "4m_recent", "4m_early")
RANDOM_CUTOFFS = ("random_seed0", "random_seed1", "random_seed2")
CUTOFF_ORDER = WINDOWS + RANDOM_CUTOFFS

# Thang t* cua Train (bao gom 2 dau) cho tung cua so; Val va Test co dinh
WINDOW_MONTHS = OrderedDict([
    ("10m_full", ("2023-03", "2023-12")),
    ("6m_recent", ("2023-07", "2023-12")),
    ("4m_recent", ("2023-09", "2023-12")),
    ("4m_early", ("2023-03", "2023-06")),
])
VAL_MONTHS = ("2024-01", "2024-03")
TEST_MONTHS = ("2024-04", "2024-07")
PERIOD_LABEL = {
    "10m_full": "03–12/2023", "6m_recent": "07–12/2023", "4m_recent": "09–12/2023", "4m_early": "03–06/2023",
    "val": "01–03/2024", "test": "04–07/2024",
}

# Ten file chia dung chung noi dung voi file khac (de tim chuoi View 2 da dung san)
SPLIT_ALIASES = {"10m_full": "temporal_default"}
UNUSED_SPLIT = "drop"          # mau Train ngoai cua so: giu dong, khong tham gia huan luyen / danh gia

COMBOS_ALL = ("1", "2", "3", "12", "13", "23", "123")
SINGLE_COMBOS = ("1", "2", "3")
COMBO_LABELS = OrderedDict([
    ("1", "View 1 (1)"), ("2", "View 2 (2)"), ("3", "View 3 (3)"),
    ("12", "Fusion 12"), ("13", "Fusion 13"), ("23", "Fusion 23"), ("123", "Fusion 123"),
])
COMBO_ROLES = OrderedDict([
    ("1", "Chỉ thống kê"), ("2", "Chỉ chuỗi"), ("3", "Chỉ đồ thị"),
    ("12", "Bỏ đồ thị"), ("13", "Bỏ chuỗi"), ("23", "Bỏ thống kê"), ("123", "Đầy đủ"),
])
# Thu tu chay trong 1 nhom (123 truoc de smoke test ngan van co Fusion day du)
RUN_COMBO_ORDER = ("123", "1", "2", "3", "12", "13", "23")

# Giao thuc co dinh
FEATURE_CONFIG = "no_age_rec"
V3_TAG = "B_k64"
PN_WEIGHT = "count"
PRIOR_MODE = "formula"
NNPU_BATCHING = "stratified"

RUN_KEY = [
    "set", "cutoff", "split_mode", "view_combination", "loss", "pn_weight", "c", "seed",
    "prior_mode", "feature_config", "v3_tag", "v3_drop_truncated", "v3_drop_popularity",
]


# ------------------------------------------------------------------ chuan hoa
def norm_combo(v) -> str:
    s = str(v).strip()
    return s[:-2] if s.endswith(".0") else s


def norm_bool_str(v) -> str:
    s = str(v).strip().lower()
    if s in ("true", "1", "1.0"):
        return "True"
    if s in ("false", "0", "0.0"):
        return "False"
    return ""


def norm_str(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    s = str(v).strip()
    return "" if s.lower() in ("nan", "none", "<na>") else s


def norm_c(v) -> str:
    return f"{float(v):g}"


def cutoff_to_window(cutoff: str) -> str:
    """temporal_default / 10m_full -> 10m_full; random_seedK -> Random; fixed_eval_train_X -> X."""
    c = str(cutoff).strip()
    if c in ("temporal_default", "10m_full", "fixed_eval_train_10m_full"):
        return "10m_full"
    if c.startswith("random_seed"):
        return "Random"
    if c.startswith("fixed_eval_train_"):
        return c[len("fixed_eval_train_"):]
    return c


def normalize_key(row: dict) -> tuple:
    """Khoa chuan cua 1 lan chay (dung cho ca ma tran lan file ket qua)."""
    combo = norm_combo(row.get("view_combination", ""))
    loss = norm_str(row.get("loss", ""))
    fc = norm_str(row.get("feature_config", "")) or norm_str(row.get("feature_setting", ""))
    return (
        norm_str(row.get("set", "")),
        norm_str(row.get("cutoff", "")),
        norm_str(row.get("split_mode", "")),
        combo,
        loss,
        "-" if loss == "nnpu" else norm_str(row.get("pn_weight", "")),
        norm_c(row.get("c", np.nan)),
        str(int(float(row.get("seed", -1)))),
        norm_str(row.get("prior_mode", "")),
        fc,
        norm_str(row.get("v3_tag", "")) if "3" in combo else "",
        norm_bool_str(row.get("v3_drop_truncated", "")) if "3" in combo else "",
        norm_bool_str(row.get("v3_drop_popularity", "")) if "3" in combo else "",
    )


def frame_keys(df: pd.DataFrame) -> list[tuple]:
    if df is None or df.empty:
        return []
    return [normalize_key(r) for r in df.to_dict("records")]


# ------------------------------------------------------------------ ma tran
@dataclass(frozen=True)
class PlannedRun:
    part: str
    set: str
    cutoff: str
    combo: str
    loss: str
    c: float
    seed: int
    v3_drop_popularity: bool = True     # ban chinh bo 6 dac trung do pho bien doi tac; False = bien the _v3pop

    @property
    def split_mode(self) -> str:
        return "random" if self.cutoff.startswith("random_seed") else "temporal"

    @property
    def window(self) -> str:
        return cutoff_to_window(self.cutoff)

    @property
    def pn_weight(self) -> str:
        return PN_WEIGHT if self.loss == "pn" else "-"

    def as_row(self) -> dict:
        return {
            "set": self.set, "cutoff": self.cutoff, "split_mode": self.split_mode,
            "view_combination": self.combo, "loss": self.loss, "pn_weight": self.pn_weight,
            "c": self.c, "seed": self.seed, "prior_mode": PRIOR_MODE, "feature_config": FEATURE_CONFIG,
            "v3_tag": V3_TAG if "3" in self.combo else "",
            "v3_drop_truncated": True if "3" in self.combo else "",
            "v3_drop_popularity": self.v3_drop_popularity if "3" in self.combo else "",
        }

    def key(self) -> tuple:
        return normalize_key(self.as_row())


def _grid(part, sets, combos, cutoffs, loss_c, seeds=SEEDS) -> list[PlannedRun]:
    return [PlannedRun(part, s, cut, cmb, ls, float(c), int(sd))
            for s in sets for cut in cutoffs for cmb in combos for ls, c in loss_c for sd in seeds]


def build_matrix(parts=("rq1", "rq2", "rq3"), sets=None) -> list[PlannedRun]:
    """Dung ma tran 180 lan chay cua file ke hoach (khong trung khoa)."""
    runs: list[PlannedRun] = []
    pn1 = [("pn", 1.0)]
    if "rq1" in parts:
        runs += _grid("rq1", ["A"], SINGLE_COMBOS + ("123",), CUTOFF_ORDER, pn1)                 # 84
        runs += _grid("rq1", ["B", "C"], ["123"], ["10m_full"], pn1)                             # 6
    if "rq2" in parts:
        runs += _grid("rq2", ["A"], SINGLE_COMBOS + ("123",), ["10m_full"],
                      [(ls, c) for c in (0.5, 0.25) for ls in ("pn", "nnpu")])                    # 48
        runs += _grid("rq2", ["B"], ["123"], ["10m_full"], [("pn", 0.25), ("nnpu", 0.25)])        # 6
    if "rq3" in parts:
        runs += _grid("rq3", ["A"], ["12", "13", "23"], ["10m_full"], pn1)                       # 9
        runs += _grid("rq3", ["A"], ["12", "13", "23"], ["10m_full"], [("nnpu", 0.25)])          # 9
        runs += _grid("rq3", ["B"], SINGLE_COMBOS + ("12", "13", "23"), ["10m_full"], pn1)       # 18
    keys = [r.key() for r in runs]
    if len(set(keys)) != len(keys):
        raise AssertionError("ma tran co khoa trung")
    if sets:
        runs = [r for r in runs if r.set in set(sets)]
    return runs


def matrix_frame(runs: list[PlannedRun]) -> pd.DataFrame:
    return pd.DataFrame([{"part": r.part, "window": r.window, **r.as_row()} for r in runs])


# ------------------------------------------------------------------ duong dan
def resolve_data_root(path) -> Path:
    """Chap nhan ca thu muc chua data/ (vd repo, /kaggle/working) lan chinh thu muc data/ -> tra ve thu muc chua data/."""
    p = Path(path).resolve()
    if (p / "data" / "processed").is_dir():
        return p
    if p.name == "data" and (p / "processed").is_dir():
        return p.parent
    return p


def split_file_for(data_root: Path, set_name: str, cutoff: str) -> Path:
    return Path(data_root) / "data/processed/splits" / f"set_{set_name}" / f"{cutoff}.csv"


def preds_filename(combo: str, loss: str, pn_weight: str, c: float, seed: int,
                   feature_config: str = FEATURE_CONFIG, prior_mode: str = PRIOR_MODE,
                   v3_tag: str | None = V3_TAG) -> str:
    """Ten file du doan cua 1 lan chay (duy nhat theo khoa trong 1 thu muc <set>/<cutoff>)."""
    combo = norm_combo(combo)
    lt = "nnpu" if loss == "nnpu" else f"pn-{pn_weight}"
    name = f"combo{combo}_{lt}_c{float(c):g}_s{int(seed)}"
    if feature_config != FEATURE_CONFIG:
        name += f"_{feature_config}"
    if loss == "nnpu" and prior_mode != PRIOR_MODE:
        name += f"_prior-{prior_mode}"
    if "3" in combo and v3_tag and v3_tag != V3_TAG:
        name += f"_v3-{v3_tag}"
    return name + ".parquet"


def preds_path(preds_root: Path, set_name: str, cutoff: str, combo: str, loss: str, c: float, seed: int,
               pn_weight: str = PN_WEIGHT) -> Path:
    return (Path(preds_root) / f"set_{set_name}" / cutoff / "preds"
            / preds_filename(combo, loss, pn_weight if loss == "pn" else "-", c, seed))


# ------------------------------------------------------------------ du lieu dung chung
def _eval_labels(data_root: Path, set_name: str) -> pd.DataFrame:
    p = Path(data_root) / "data/processed/pu_masks" / f"set_{set_name}" / "eval_labels.csv"
    d = pd.read_csv(p, dtype={"sample_id": str})
    return d.drop_duplicates("sample_id")


def _read_split(data_root: Path, set_name: str, cutoff: str) -> pd.DataFrame | None:
    p = split_file_for(data_root, set_name, cutoff)
    if not p.exists() and cutoff in SPLIT_ALIASES:
        p = split_file_for(data_root, set_name, SPLIT_ALIASES[cutoff])
    if not p.exists():
        return None
    return pd.read_csv(p, dtype={"sample_id": str})


def data_sizes_long(data_root: Path, sets=SETS) -> pd.DataFrame:
    """So mau va so P theo (bo, tap/cua so) tu file chia + eval_labels."""
    data_root = resolve_data_root(data_root)
    rows = []
    for s in sets:
        try:
            lab = _eval_labels(data_root, s)[["sample_id", "y_true"]]
        except FileNotFoundError:
            continue
        for w in WINDOWS:
            sp = _read_split(data_root, s, w)
            if sp is None:
                continue
            m = sp.merge(lab, on="sample_id", how="left")
            tr = m[m["split"] == "train"]
            rows.append({"set": s, "part": f"train_{w}", "n": int(len(tr)), "n_p": int(tr["y_true"].sum())})
            if w == "10m_full":
                for part in ("val", "test"):
                    g = m[m["split"] == part]
                    rows.append({"set": s, "part": part, "n": int(len(g)), "n_p": int(g["y_true"].sum())})
    return pd.DataFrame(rows, columns=["set", "part", "n", "n_p"])


def build_t0_data_sizes(data_root: Path, sets=SETS) -> pd.DataFrame:
    """Bang 0 dung cau truc file ke hoach: o = 'Tong / P', thieu -> '—'."""
    long = data_sizes_long(data_root, sets)
    order = [(f"train_{w}", f"Train {w}", PERIOD_LABEL[w]) for w in WINDOWS] + [
        ("val", "Val", PERIOD_LABEL["val"]), ("test", "Test", PERIOD_LABEL["test"])]
    rows = []
    for part, label, period in order:
        r = {"Tập / Cửa sổ": label, "Thời gian": period}
        for s in SETS:
            q = long[(long["set"] == s) & (long["part"] == part)] if not long.empty else long
            r[f"Bộ {s} (Tổng / P)"] = f"{int(q['n'].iloc[0])} / {int(q['n_p'].iloc[0])}" if len(q) else "—"
        rows.append(r)
    return pd.DataFrame(rows)


def sample_meta_inputs(set_name: str, data_root: Path = ROOT, v2_tag: str = "extended_dup1",
                       v3_tag: str = V3_TAG) -> dict:
    """Cac file build_sample_meta doc (None neu khong co)."""
    data_root = Path(data_root)
    out = {"eval_labels": data_root / "data/processed/pu_masks" / f"set_{set_name}" / "eval_labels.csv"}
    sp = split_file_for(data_root, set_name, "10m_full")
    out["split"] = sp if sp.exists() else split_file_for(data_root, set_name, SPLIT_ALIASES["10m_full"])
    out["v2_index"] = None
    for cut in ("10m_full", "temporal_default"):
        q = data_root / "data/processed/view2" / v2_tag / cut / f"set_{set_name}" / "view2_index.csv"
        if q.exists():
            out["v2_index"] = q
            break
    out["v3_index"] = data_root / "data/processed/view3" / v3_tag / f"set_{set_name}" / "view3_index.csv"
    return out


def build_sample_meta(set_name: str, data_root: Path = ROOT, v2_tag: str = "extended_dup1",
                      v3_tag: str = V3_TAG) -> pd.DataFrame:
    """
    Bang thong tin mau dung chung (Bang 6, F2): sample_id, set, y_true, t_star_month, group_id, v2_len, v3_n_neighbors.
    v2_len = seq_len trong view2_index.csv (so phan tu sau gop lap va cat L, dung chuoi mo hinh nhan; do dai
    khong phu thuoc file chia vi chi tu vung / nguong fit tren Train). v3_n_neighbors tu view3_index.csv.
    """
    data_root = resolve_data_root(data_root)
    f = sample_meta_inputs(set_name, data_root, v2_tag, v3_tag)
    lab = pd.read_csv(f["eval_labels"], dtype={"sample_id": str}).drop_duplicates("sample_id")
    lab = lab[["sample_id", "group_id", "y_true"]]
    if not f["split"].exists():
        raise FileNotFoundError(f"thieu file chia 10m_full / temporal_default cho bo {set_name}")
    sp = pd.read_csv(f["split"], dtype={"sample_id": str})
    meta = lab.merge(sp[["sample_id", "t_star_month"]], on="sample_id", how="left")
    if f["v2_index"] is not None:
        v2_idx = pd.read_csv(f["v2_index"], dtype={"sample_id": str})
        meta["v2_len"] = meta["sample_id"].map(dict(zip(v2_idx["sample_id"], v2_idx["seq_len"])))
    else:
        meta["v2_len"] = np.nan
    if f["v3_index"].exists():
        v3 = pd.read_csv(f["v3_index"], dtype={"sample_id": str})
        meta["v3_n_neighbors"] = meta["sample_id"].map(dict(zip(v3["sample_id"], v3["n_neighbors"])))
    else:
        meta["v3_n_neighbors"] = np.nan
    meta.insert(1, "set", set_name)
    return meta[["sample_id", "set", "y_true", "t_star_month", "group_id", "v2_len", "v3_n_neighbors"]]


# Nhom vi cua Bang 6 (chot truoc khi chay)
SUBGROUPS = OrderedDict([
    ("Chuỗi ≤ 2 sự kiện", ("v2_len", lambda v: v <= 2)),
    ("Chuỗi > 2 sự kiện", ("v2_len", lambda v: v > 2)),
    ("Đối tác 1–2", ("v3_n_neighbors", lambda v: (v >= 1) & (v <= 2))),
    ("Đối tác > 2", ("v3_n_neighbors", lambda v: v > 2)),
])
MIN_P_SUBGROUP = 30
