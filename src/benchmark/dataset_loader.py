"""
Bo doc benchmark dung chung cho View 1 / View 2 / View 3.

Dau vao (chi doc, khong sua):
  data/interim/benchmark_daas/samples_{A,B,C}.csv
  data/interim/daas_accounts/events.parquet     (P)
  data/interim/benign_pool/events.parquet       (BE)
  reports/benchmark_daas/benchmark_manifest.json (neu co: kiem tra SHA-256 cua samples)

Quy tac ap dung GIONG NHAU cho P va BE:
  - Chi giu su kien co timestamp < t_star_ts CUA TUNG MAU (events cua BE duoc thu den moc
    muon hon, nen bat buoc cat lai theo samples).
  - Set B: bo moi su kien thuoc giao dich profit-sharing.
  - Bo cac dong su kien trung y het (mac dinh), dem va bao cao.
  - Cot sinh tu nhan KHONG bao gio duoc tra ra cho view:
      samples : label_ref, y_true, source (daas/real_cats), events_dir, n_be_in_group,
                first_activity_ts, age_days_at_tstar
      events  : is_profit_sharing_tx, in_sigmetrics_tx_log
  - Nhan tham chieu chi lay qua load_reference_labels() (danh cho tao PU mask va danh gia).

Cot dinh danh (sample_id, group_id, address, tx_hash, from/to_address, token_address,
contract_created, trace_id) chi dung de ghep/dung cau truc, KHONG dung truc tiep lam dac trung.
Luu y: sample_id cua BE co the khac nhau giua cac set (C danh so lai BE) -> muon doi chieu
giua cac set thi dung (group_id, address).

Vi du:
  from src.benchmark.dataset_loader import load_benchmark
  bd = load_benchmark("A")
  train_samples, train_events = bd.split("train")
"""
from __future__ import annotations

import hashlib
import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Iterator, Optional, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

SETS = ("A", "B", "C")
SPLITS = ("train", "val", "test")
DELTA_BY_SET = {"A": 86_400, "B": 86_400, "C": 0}

SAMPLE_COLUMNS = ["sample_id", "group_id", "set", "address", "source", "events_dir", "label_ref", "y_true",
                  "split", "t_star_ts", "t_star_utc", "t_star_month", "first_activity_ts",
                  "age_days_at_tstar", "age_bucket", "n_be_in_group"]
PUBLIC_SAMPLE_COLUMNS = ["sample_id", "group_id", "set", "split", "address", "t_star_ts", "t_star_month",
                         "age_bucket"]
LABEL_COLUMNS = ["label_ref", "y_true", "source", "events_dir", "n_be_in_group"]
HIDDEN_SAMPLE_COLUMNS = LABEL_COLUMNS + ["first_activity_ts", "age_days_at_tstar", "t_star_utc"]

RAW_EVENT_COLUMNS = ["target_address", "source", "tx_hash", "block_number", "timestamp", "tx_index",
                     "trace_id", "from_address", "to_address", "value_raw", "token_address", "token_decimal",
                     "method_id", "function_name", "call_type", "is_error", "contract_created", "gas_used",
                     "is_profit_sharing_tx"]
EVENT_COLUMNS = ["sample_id", "source", "tx_hash", "block_number", "timestamp", "tx_index", "trace_id",
                 "from_address", "to_address", "value_raw", "token_address", "token_decimal", "method_id",
                 "function_name", "call_type", "is_error", "contract_created", "gas_used"]
FORBIDDEN_EVENT_COLUMNS = ("is_profit_sharing_tx", "in_sigmetrics_tx_log")
NON_FEATURE_IDENTIFIERS = ("sample_id", "group_id", "address", "tx_hash", "from_address", "to_address",
                           "token_address", "contract_created", "trace_id")


class BenchmarkIntegrityError(RuntimeError):
    """Benchmark tren dia khac voi ban da freeze, hoac du lieu sai cau truc."""


@dataclass(frozen=True)
class BenchmarkPaths:
    root: Path = ROOT
    samples_dir: str = "data/interim/benchmark_daas"
    p_events: str = "data/interim/daas_accounts/events.parquet"
    be_events: str = "data/interim/benign_pool/events.parquet"
    manifest: str = "reports/benchmark_daas/benchmark_manifest.json"

    def samples_file(self, set_name: str) -> Path:
        return Path(self.root) / self.samples_dir / f"samples_{set_name}.csv"

    def manifest_file(self) -> Path:
        return Path(self.root) / self.manifest

    def events_file_for(self, events_dir: str) -> Path:
        mapping = {Path(self.p_events).parent.as_posix(): self.p_events,
                   Path(self.be_events).parent.as_posix(): self.be_events}
        key = Path(str(events_dir)).as_posix()
        if key not in mapping:
            raise BenchmarkIntegrityError(f"events_dir khong ho tro: {events_dir}")
        return Path(self.root) / mapping[key]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_set(set_name: str) -> str:
    s = str(set_name).upper()
    if s not in SETS:
        raise ValueError(f"set phai la mot trong {SETS}, nhan duoc {set_name!r}")
    return s


_warned_no_manifest = set()


def verify_manifest(set_name: str, paths: Optional[BenchmarkPaths] = None) -> bool:
    """So SHA-256 cua samples_{set}.csv voi manifest. Lech -> loi. Chua co manifest -> canh bao."""
    paths = paths or BenchmarkPaths()
    set_name = _check_set(set_name)
    mf = paths.manifest_file()
    if not mf.exists():
        if (str(mf), set_name) not in _warned_no_manifest:
            warnings.warn(f"Chua co manifest {mf}; chua the xac nhan samples_{set_name}.csv da freeze. "
                          "Chay scripts/benchmark/audit_benchmark.py de audit va freeze.", stacklevel=3)
            _warned_no_manifest.add((str(mf), set_name))
        return False
    man = json.loads(mf.read_text(encoding="utf-8"))
    rec = man.get("files", {}).get(f"samples_{set_name}")
    if rec is None:
        raise BenchmarkIntegrityError(f"manifest khong co muc samples_{set_name}")
    got = sha256(paths.samples_file(set_name))
    if got != rec["sha256"]:
        raise BenchmarkIntegrityError(
            f"samples_{set_name}.csv da thay doi so voi ban freeze (sha256 {got[:12]}... != {rec['sha256'][:12]}...)")
    return True


def read_samples_raw(set_name: str, paths: Optional[BenchmarkPaths] = None, verify: bool = True) -> pd.DataFrame:
    """Doc samples day du (CO nhan). Chi dung noi bo, cho audit va pu_masks."""
    paths = paths or BenchmarkPaths()
    set_name = _check_set(set_name)
    f = paths.samples_file(set_name)
    if not f.exists():
        raise FileNotFoundError(f)
    if verify:
        verify_manifest(set_name, paths)
    s = pd.read_csv(f)
    miss = [c for c in SAMPLE_COLUMNS if c not in s.columns]
    if miss:
        raise BenchmarkIntegrityError(f"samples_{set_name}.csv thieu cot {miss}")
    if (s["set"].astype(str) != set_name).any():
        raise BenchmarkIntegrityError(f"samples_{set_name}.csv chua dong cua set khac")
    s["address"] = s["address"].astype(str).str.lower()
    s["t_star_ts"] = s["t_star_ts"].astype("int64")
    s["y_true"] = s["y_true"].astype(int)
    return s


def _order(df: pd.DataFrame) -> pd.DataFrame:
    """Thu tu on dinh, khong phu thuoc nhan (P khong luon dung dau moi nhom)."""
    key = df["sample_id"].map(lambda x: hashlib.sha1(str(x).encode()).hexdigest())
    return df.assign(_k=key).sort_values("_k", kind="mergesort").drop(columns="_k").reset_index(drop=True)


def load_samples(set_name: str, paths: Optional[BenchmarkPaths] = None, verify: bool = True,
                 splits: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """Metadata cong khai cho view: KHONG co nhan hay cot sinh tu nhan."""
    s = read_samples_raw(set_name, paths, verify)
    if splits is not None:
        s = s[s["split"].isin(list(splits))]
    return _order(s[PUBLIC_SAMPLE_COLUMNS].copy())


def load_reference_labels(set_name: str, paths: Optional[BenchmarkPaths] = None,
                          verify: bool = True) -> pd.DataFrame:
    """Nhan tham chieu (y_true). CHI dung cho tao PU mask va danh gia, khong dua vao view/model."""
    s = read_samples_raw(set_name, paths, verify)
    return _order(s[["sample_id", "group_id", "split", "label_ref", "y_true", "age_bucket"]].copy())


# ------------------------------------------------------------------ events
_EVENT_CACHE: Dict[Tuple[str, float, int], pd.DataFrame] = {}


def clear_cache() -> None:
    _EVENT_CACHE.clear()


def _read_events_file(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    st = path.stat()
    key = (str(path.resolve()), st.st_mtime, st.st_size)
    if key not in _EVENT_CACHE:
        ev = pd.read_parquet(path)
        miss = [c for c in RAW_EVENT_COLUMNS if c not in ev.columns]
        if miss:
            raise BenchmarkIntegrityError(f"{path} thieu cot {miss}")
        ev = ev[RAW_EVENT_COLUMNS].copy()
        ev["target_address"] = ev["target_address"].astype(str).str.lower()
        ev["timestamp"] = ev["timestamp"].astype("int64")
        ev["is_profit_sharing_tx"] = ev["is_profit_sharing_tx"].astype(bool)
        _EVENT_CACHE[key] = ev
    return _EVENT_CACHE[key]


def load_events_internal(set_name: str, paths: Optional[BenchmarkPaths] = None, verify: bool = True,
                         splits: Optional[Iterable[str]] = None, drop_exact_duplicates: bool = True,
                         remove_ps_for_b: bool = True) -> Tuple[pd.DataFrame, dict]:
    """Events da cat t* (CON giu is_profit_sharing_tx de audit). Khong dua truc tiep cho view."""
    paths = paths or BenchmarkPaths()
    set_name = _check_set(set_name)
    s = read_samples_raw(set_name, paths, verify)
    if splits is not None:
        s = s[s["split"].isin(list(splits))]
    stats = {"set": set_name, "samples": len(s), "rows_matched": 0, "rows_after_cut": 0,
             "rows_after_tstar": 0, "exact_duplicates_dropped": 0, "ps_rows_removed": 0}
    parts = []
    for events_dir, sub in s.groupby("events_dir"):
        raw = _read_events_file(paths.events_file_for(events_dir))
        raw = raw[raw["target_address"].isin(set(sub["address"]))]
        m = raw.merge(sub[["sample_id", "address", "t_star_ts"]], left_on="target_address",
                      right_on="address", how="inner", validate="many_to_one")
        stats["rows_matched"] += len(m)
        cut = m["timestamp"] < m["t_star_ts"]
        stats["rows_after_tstar"] += int((~cut).sum())
        m = m[cut]
        if drop_exact_duplicates:
            n0 = len(m)
            m = m.drop_duplicates(subset=["sample_id"] + RAW_EVENT_COLUMNS)
            stats["exact_duplicates_dropped"] += n0 - len(m)
        parts.append(m)
    ev = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=RAW_EVENT_COLUMNS + ["sample_id"])
    if set_name == "B" and remove_ps_for_b:
        stats["ps_rows_removed"] = int(ev["is_profit_sharing_tx"].sum())
        ev = ev[~ev["is_profit_sharing_tx"]]
    stats["rows_after_cut"] = len(ev)
    present = set(ev["sample_id"])
    stats["samples_without_events"] = int((~s["sample_id"].isin(present)).sum())
    ev = ev.sort_values(["sample_id", "timestamp", "block_number", "tx_index", "source"],
                        kind="mergesort", na_position="last").reset_index(drop=True)
    return ev, stats


def load_events(set_name: str, paths: Optional[BenchmarkPaths] = None, verify: bool = True,
                splits: Optional[Iterable[str]] = None, drop_exact_duplicates: bool = True,
                return_stats: bool = False):
    """Events cho view: da cat timestamp < t*, Set B da bo profit-sharing, khong co cot sinh tu nhan."""
    ev, stats = load_events_internal(set_name, paths, verify, splits, drop_exact_duplicates)
    ev = ev[EVENT_COLUMNS].reset_index(drop=True)
    assert_no_label_leakage(events=ev)
    return (ev, stats) if return_stats else ev


def assert_no_label_leakage(samples: Optional[pd.DataFrame] = None, events: Optional[pd.DataFrame] = None) -> None:
    """Goi truoc khi dua du lieu vao view/model."""
    if samples is not None:
        bad = [c for c in HIDDEN_SAMPLE_COLUMNS if c in samples.columns]
        if bad:
            raise BenchmarkIntegrityError(f"samples chua cot sinh tu nhan: {bad}")
    if events is not None:
        bad = [c for c in FORBIDDEN_EVENT_COLUMNS if c in events.columns]
        if bad:
            raise BenchmarkIntegrityError(f"events chua cot sinh tu nhan: {bad}")


@dataclass
class BenchmarkData:
    set_name: str
    samples: pd.DataFrame
    events: pd.DataFrame
    stats: dict = field(default_factory=dict)

    def split(self, name: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
        if name not in SPLITS:
            raise ValueError(name)
        s = self.samples[self.samples["split"] == name].reset_index(drop=True)
        e = self.events[self.events["sample_id"].isin(set(s["sample_id"]))].reset_index(drop=True)
        return s, e

    def iter_accounts(self, split: Optional[str] = None) -> Iterator[Tuple[pd.Series, pd.DataFrame]]:
        """(dong samples, events cua tai khoan sap theo thoi gian) - tien cho View 2/3."""
        s = self.samples if split is None else self.samples[self.samples["split"] == split]
        groups = dict(tuple(self.events.groupby("sample_id", sort=False)))
        empty = self.events.iloc[0:0]
        for _, row in s.iterrows():
            yield row, groups.get(row["sample_id"], empty)


def load_benchmark(set_name: str, paths: Optional[BenchmarkPaths] = None, verify: bool = True,
                   splits: Optional[Iterable[str]] = None, drop_exact_duplicates: bool = True) -> BenchmarkData:
    samples = load_samples(set_name, paths, verify, splits)
    events, stats = load_events(set_name, paths, verify, splits, drop_exact_duplicates, return_stats=True)
    assert_no_label_leakage(samples=samples, events=events)
    return BenchmarkData(_check_set(set_name), samples, events, stats)


def _main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Tom tat nhanh benchmark (khong in nhan, khong in dia chi).")
    ap.add_argument("--set", default="A", choices=list(SETS))
    a = ap.parse_args()
    bd = load_benchmark(a.set)
    print(f"Set {bd.set_name}: {len(bd.samples)} mau | {len(bd.events)} su kien sau cat t*")
    print(bd.samples["split"].value_counts().reindex(SPLITS).to_string())
    print("stats:", bd.stats)
    print("cot samples:", list(bd.samples.columns))
    print("cot events :", list(bd.events.columns))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
