#!/usr/bin/env python3
"""
V3-00b - Thu lich su doi tac truoc t* qua Etherscan (chay 1 lan cho ca benchmark, tiep tuc duoc khi dung).

Quy tac (docs/VIEW3_BASELINE_VI.md muc 7.2):
  - Moi doi tac: chunk dau lay GIAM DAN (sort=desc) tu endblock = block cua t_max (t* lon nhat), toi da --max-records
    ban ghi cho moi loai (txlist, txlistinternal, tokentx) -> giu giao dich GAN t* nhat.
  - Neu cham tran (hub): truncated = 1; lay them first_ts that (sort=asc, offset=1) cho tung loai;
    cac t* nho hon moc cu nhat da phu -> nhom theo thang, goi them chunk (toi da --max-chunks).
  - getcontractcreation (5 dia chi / lan) de biet doi tac la hop dong (va thoi diem tao neu API tra ve).
  - Ghi data/raw/view3_neighbors/<aa>/<addr>.parquet + manifest.csv; dia chi da 'ok' se bo qua khi chay lai.
  - Khoa API doc tu .env (ETHERSCAN_API_KEY), khong in khoa.
Chua kiem chung trong phien viet code: gioi han 10.000 ban ghi/lan va truong 'timestamp' cua getcontractcreation
-> xem docs.etherscan.io truoc khi chay that.

Chay:
  python -m src.view3_egograph.v00_collect_neighbors --neighbors data/interim/view3/neighbors_k64.csv --rate 4
  python -m src.view3_egograph.v00_collect_neighbors --neighbors ... --limit 50      # chay thu 50 doi tac
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.view3_egograph.common import HIST_COLS, _int  # noqa: E402
from src.view3_egograph.neighbor_store import append_manifest, done_addresses, write_history  # noqa: E402

ACTIONS = {"txlist": "normal", "txlistinternal": "internal", "tokentx": "erc20"}


def rows_from_api(action: str, res: list, chunk_tmax: int) -> pd.DataFrame:
    src = ACTIONS[action]
    out = []
    for r in res or []:
        raw = float(_int(r.get("value"), 0))
        if src == "erc20":
            eth, tok = 0.0, raw / (10.0 ** max(_int(r.get("tokenDecimal"), 18), 0))
        else:
            eth, tok = raw / 1e18, 0.0
        out.append({"hash": str(r.get("hash", "")).lower(), "ts": _int(r.get("timeStamp")),
                    "from": str(r.get("from", "")).lower(), "to": str(r.get("to", "")).lower(),
                    "src": src, "eth": eth, "tok": tok, "err": float(_int(r.get("isError"), 0)),
                    "chunk_tmax": int(chunk_tmax)})
    return pd.DataFrame(out, columns=HIST_COLS + ["chunk_tmax"])


def _result(d: dict) -> list:
    res = d.get("result")
    return res if str(d.get("status")) == "1" and isinstance(res, list) else []


def fetch_chunk(client, addr: str, endblock: int, chunk_tmax: int, max_records: int):
    """Mot chunk: 3 loai, sort=desc tu endblock. Tra ve (df, saturated, oldest_ts_of_saturated_types)."""
    parts, saturated, oldest = [], False, None
    for action in ACTIONS:
        d = client.query(module="account", action=action, address=addr, startblock=0, endblock=int(endblock),
                         page=1, offset=int(max_records), sort="desc")
        res = _result(d)
        df = rows_from_api(action, res, chunk_tmax)
        parts.append(df)
        if len(res) >= max_records:
            saturated = True
            o = int(df["ts"].min())
            oldest = o if oldest is None else max(oldest, o)      # vung phu dang tin = giao cua cac loai bi cat
    return pd.concat(parts, ignore_index=True), saturated, oldest


def first_ts(client, addr: str) -> int | None:
    ts = []
    for action in ACTIONS:
        d = client.query(module="account", action=action, address=addr, startblock=0, endblock=99_999_999,
                         page=1, offset=1, sort="asc")
        res = _result(d)
        if res:
            ts.append(_int(res[0].get("timeStamp")))
    return min(ts) if ts else None


def month_groups(tstars: list[int]) -> list[int]:
    """t* lon nhat cua moi thang (giam dan)."""
    s = pd.Series(sorted(tstars))
    key = pd.to_datetime(s, unit="s", utc=True).dt.strftime("%Y-%m")
    return sorted(s.groupby(key).max().tolist(), reverse=True)


def collect_one(client, addr: str, tstars: list[int], max_records: int, max_chunks: int) -> tuple[pd.DataFrame, dict]:
    t_max = max(tstars)
    df, sat, oldest = fetch_chunk(client, addr, client.block_by_time(t_max - 1, "before"), t_max, max_records)
    chunks, parts = [t_max], [df]
    truncated, ftime = False, None
    if sat:
        truncated = True
        ftime = first_ts(client, addr)
        pending = [t for t in month_groups(tstars) if oldest is not None and t < oldest]
        while pending and len(chunks) < max_chunks:
            t = pending[0]
            d2, s2, o2 = fetch_chunk(client, addr, client.block_by_time(t - 1, "before"), t, max_records)
            parts.append(d2); chunks.append(t)
            pending = [x for x in pending[1:] if not (o2 is None or x >= o2)] if s2 else []
        uncovered = len(pending)
    else:
        uncovered = 0
        if len(df):
            ftime = int(df["ts"].min())
    out = pd.concat(parts, ignore_index=True)
    meta = {"address": addr, "status": "ok", "n_rows": len(out), "truncated": truncated, "first_ts": ftime,
            "chunks": chunks, "n_uncovered_tstar": uncovered, "error": ""}
    return out, meta


def contract_info(client, addrs: list[str]) -> dict[str, dict]:
    info = {}
    for i in range(0, len(addrs), 5):
        batch = addrs[i:i + 5]
        try:
            res = client.contract_creation(batch)
        except Exception:                                        # noqa: BLE001
            res = []
        for r in res or []:
            ca = str(r.get("contractAddress", "")).lower()
            ts = r.get("timestamp")
            info[ca] = {"is_contract": True, "created_ts": _int(ts) if ts not in (None, "") else None}
    return info


def run(client, neighbors: pd.DataFrame, root: Path, max_records: int, max_chunks: int, limit: int | None = None,
        log_every: int = 200) -> dict:
    root = Path(root)
    done = done_addresses(root)
    todo = neighbors[~neighbors["address"].str.lower().isin(done)]
    if limit:
        todo = todo.head(limit)
    stats = {"todo": len(todo), "ok": 0, "error": 0, "truncated": 0}
    t0 = time.time()
    batch_meta = []
    for i, r in enumerate(todo.itertuples(index=False), 1):
        addr = str(r.address).lower()
        tstars = [int(x) for x in json.loads(r.t_star_list)]
        try:
            hist, meta = collect_one(client, addr, tstars, max_records, max_chunks)
            write_history(root, addr, hist)
            stats["ok"] += 1; stats["truncated"] += int(meta["truncated"])
        except Exception as ex:                                    # noqa: BLE001
            meta = {"address": addr, "status": "error", "error": str(ex)[:200]}
            stats["error"] += 1
        batch_meta.append(meta)
        if len(batch_meta) >= 50 or i == len(todo):
            ok_addrs = [m["address"] for m in batch_meta if m.get("status") == "ok"]
            ci = contract_info(client, ok_addrs)
            for m in batch_meta:
                c = ci.get(m["address"], {})
                m["is_contract"] = bool(c.get("is_contract", False))
                m["created_ts"] = c.get("created_ts")
            append_manifest(root, batch_meta)
            batch_meta = []
        if i % log_every == 0:
            el = time.time() - t0
            print(f"  {i}/{len(todo)} | ok {stats['ok']} loi {stats['error']} hub {stats['truncated']} | "
                  f"{el / 60:.1f} phut, con ~{el / i * (len(todo) - i) / 3600:.1f} gio", flush=True)
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--neighbors", default=str(ROOT / "data/interim/view3/neighbors_k64.csv"))
    ap.add_argument("--out-root", default=str(ROOT / "data/raw/view3_neighbors"))
    ap.add_argument("--cache-dir", default=str(ROOT / "data/cache/view3_etherscan"))
    ap.add_argument("--rate", type=float, default=4.0, help="so lan goi / giay (dat theo goi API)")
    ap.add_argument("--max-records", type=int, default=10_000)
    ap.add_argument("--max-chunks", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--keep-json-cache", action="store_true", help="giu cache JSON cua lich su (ton dia)")
    a = ap.parse_args(argv)

    from dotenv import load_dotenv
    from src.view2.etherscan_client import EtherscanClient
    load_dotenv(ROOT / ".env")
    key = os.getenv("ETHERSCAN_API_KEY")
    if not key:
        raise SystemExit("Khong tim thay ETHERSCAN_API_KEY trong .env")
    print(f"[OK] Da nap ETHERSCAN_API_KEY ({len(key)} ky tu).")
    class _Client(EtherscanClient):
        """Khong giu cache JSON cho module=account (lich su da luu parquet; tranh hang tram nghin file lon).
        block_by_time / getcontractcreation van duoc cache."""

        def query(self, **params):
            d = super().query(**params)
            if params.get("module") == "account" and not a.keep_json_cache:
                p = self._cache_path({"chainid": self.chainid, **params})
                if p.exists():
                    p.unlink()
            return d

    client = _Client(key, Path(a.cache_dir), rate_limit=a.rate)
    nb = pd.read_csv(a.neighbors, dtype={"address": str})
    stats = run(client, nb, Path(a.out_root), a.max_records, a.max_chunks, a.limit)
    print("xong:", stats, "| network calls:", client.n_network_calls, "| cache hits:", client.n_cache_hits)


if __name__ == "__main__":
    main()
