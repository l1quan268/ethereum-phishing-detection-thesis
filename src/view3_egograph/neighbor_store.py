"""
Kho lich su doi tac cho View 3 (doc/ghi), khong goi API.

Bo cuc (khong commit, nam trong data/raw/):
  data/raw/view3_neighbors/<2 ky tu dau>/<address>.parquet   cot HIST_COLS + chunk_tmax
  data/raw/view3_neighbors/manifest.csv                      1 dong / doi tac

Moi "chunk" = mot lan lay giam dan tu endblock cua mot nhom t* (chunk_tmax = t* lon nhat cua nhom).
Doi tac khong bi cat chi co 1 chunk phu toan bo lich su den t* lon nhat.
Khi dung do thi cho vi tam co t*: chon chunk co chunk_tmax >= t* nho nhat (gan t* nhat), roi loc ts < t*.
"""
from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path

import pandas as pd

from src.view3_egograph.common import HIST_COLS

MANIFEST_COLS = ["address", "status", "n_rows", "truncated", "first_ts", "is_contract", "created_ts",
                 "chunks", "n_uncovered_tstar", "error"]


def addr_path(root: Path, addr: str) -> Path:
    a = addr.lower()
    return Path(root) / a[2:4] / f"{a}.parquet"


class NeighborStore:
    def __init__(self, root: Path, cache_size: int = 4096):
        self.root = Path(root)
        self.cache: OrderedDict[str, pd.DataFrame | None] = OrderedDict()
        self.cache_size = cache_size
        mp = self.root / "manifest.csv"
        self.manifest = {}
        if mp.exists():
            m = pd.read_csv(mp, dtype={"address": str})
            for r in m.to_dict("records"):
                self.manifest[str(r["address"]).lower()] = r

    def meta(self, addr: str) -> dict:
        r = self.manifest.get(addr.lower())
        if r is None:
            return {"address": addr.lower()}
        return {"address": addr.lower(), "truncated": bool(r.get("truncated", False)),
                "first_ts": None if pd.isna(r.get("first_ts")) else int(r["first_ts"]),
                "is_contract": bool(r.get("is_contract", False)),
                "created_ts": None if pd.isna(r.get("created_ts")) else int(r["created_ts"]),
                "status": r.get("status")}

    def _load(self, addr: str) -> pd.DataFrame | None:
        a = addr.lower()
        if a in self.cache:
            self.cache.move_to_end(a)
            return self.cache[a]
        r = self.manifest.get(a)
        p = addr_path(self.root, a)
        df = None
        if r is not None and r.get("status") == "ok" and p.exists():
            df = pd.read_parquet(p)
        self.cache[a] = df
        if len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return df

    def history(self, addr: str, t_star: int) -> pd.DataFrame | None:
        """Lich su doi tac phu hop voi t* (None neu chua thu / loi).
        Chi tra ve DUNG MOT chunk -> giao dich nam o phan giao giua cac chunk khong bi dem dup.
        Khong khu trung trong chunk: ban ghi trung hash nhung khac nguon (normal / internal / ERC-20)
        hoac nhieu trace internal giong nhau trong cung giao dich la ban ghi that."""
        df = self._load(addr)
        if df is None:
            return None
        tm = sorted(df["chunk_tmax"].unique())
        ok = [t for t in tm if t >= t_star]
        pick = ok[0] if ok else tm[-1]
        return df.loc[df["chunk_tmax"] == pick, HIST_COLS]


def write_history(root: Path, addr: str, df: pd.DataFrame) -> None:
    p = addr_path(root, addr)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p, index=False)


def append_manifest(root: Path, rows: list[dict]) -> None:
    if not rows:
        return
    mp = Path(root) / "manifest.csv"
    df = pd.DataFrame(rows)
    for c in MANIFEST_COLS:
        if c not in df:
            df[c] = None
    df["chunks"] = df["chunks"].map(lambda x: json.dumps(x) if isinstance(x, list) else x)
    df[MANIFEST_COLS].to_csv(mp, mode="a", header=not mp.exists(), index=False)


def done_addresses(root: Path) -> set[str]:
    mp = Path(root) / "manifest.csv"
    if not mp.exists():
        return set()
    m = pd.read_csv(mp, dtype={"address": str})
    return set(m.loc[m["status"] == "ok", "address"].str.lower())
