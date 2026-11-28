#!/usr/bin/env python3
"""
Thu thap lich su giao dich + kiem tra EOA cho cac BE (Real-CATS) trong benchmark DaaS.

Dau vao : data/interim/benchmark_daas/samples.csv        (chi doc cac dong label_ref == "BE")
          data/raw/daas/profit_sharing_transactions.log  (danh dau PS, phuc vu Setting B)
          .env : ETHERSCAN_API_KEY                         (giong code partner)
Dau ra  : data/interim/benign_accounts/account_types.csv
          data/interim/benign_accounts/accounts.csv
          data/interim/benign_accounts/events.parquet    (cung schema events.parquet cua P)
          reports/benchmark_daas/be_collection_report.csv
          data/interim/benign_accounts/_parts/            (checkpoint theo batch, dung de resume)

Tai su dung code partner (KHONG sua):
  src.view2.etherscan_client.EtherscanClient   (cache theo hash tham so, retry, rate limit,
                                                tu chia doi khoang khoi khi cham tran 10.000)
  src.view2.collect_events.SOURCE_ACTION, EVENT_COLUMNS, normalize_rows
  scripts.daas.s02_account_types.classify       (quy tac eoa / eoa_7702 / unknown cua P)

Quy tac:
  - Loai tai khoan theo S02: co creation info -> contract; eth_getCode = 0x -> eoa;
    0xef0100||address -> eoa_7702; con lai -> unknown.
    Loi API / ket qua thieu -> type_error (KHONG BAO GIO coi la EOA).
  - Moi BE dung t_star_ts rieng: lay khoi [0, block(t*, before)], roi chi giu timestamp < t*.
  - normal truoc; neu >= 9.000 normal tx truoc t* -> heavy, bo qua internal/erc20 (tiet kiem call).
  - Khoang khoi cham tran khong chia duoc nua (saturated) -> loai, vi du lieu co the bi cat.
  - Loc chat luong giong P: 0 event truoc t* -> loai; >= 9.000 normal tx truoc t* -> loai.
  - Tinh lai tuoi vi tai t* tu su kien thuc te; nhom tuoi phai khop nhom cua P da ghep.
  - Khong tao U, khong train, khong sua samples.csv hay du lieu P.

Chay:
  python scripts/benchmark/collect_be_events.py --selftest     # kiem tra offline, khong goi mang
  python scripts/benchmark/collect_be_events.py --dry-run      # kiem tra dau vao + uoc tinh call
  python scripts/benchmark/collect_be_events.py                # chay full (tu resume)
  python scripts/benchmark/collect_be_events.py --retry-errors # chay lai cac batch co loi API
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for _s in (sys.stdout, sys.stderr):  # tranh UnicodeEncodeError khi in duong dan co dau tren Windows
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
EVENT_STATUSES = {"kept"}  # --keep-all-events them "age_mismatch" de ghep lai offline theo tuoi that
sys.path.insert(0, str(ROOT))
from src.view2.etherscan_client import EtherscanClient, EtherscanError  # noqa: E402
from src.view2.collect_events import SOURCE_ACTION, EVENT_COLUMNS, normalize_rows  # noqa: E402
from scripts.daas.s02_account_types import classify  # noqa: E402

DAY = 86_400
HEAVY_NORMAL_TX = 9_000
SOURCES = ["normal", "internal", "erc20"]          # giong collect_account_events cua P
AGE_LABELS = ["<1d", "1-7d", "7-30d", ">=30d"]
AGE_EDGES = [-1, 1, 7, 30, 1e9]                    # giong build_samples.py
P_EVENT_COLUMNS = [c for c in EVENT_COLUMNS if c != "in_sigmetrics_tx_log"] + ["is_profit_sharing_tx"]
INT64_NULLABLE = ["tx_index", "token_decimal", "gas_used"]

FATAL_PATTERNS = ["invalid api key", "missing/invalid", "api key", "max daily", "daily limit",
                  "limit reached", "upgrade", "access denied", "forbidden"]

DEFAULTS = dict(
    samples="data/interim/benchmark_daas/samples.csv",
    ps_tx="data/raw/daas/profit_sharing_transactions.log",
    out_dir="data/interim/benign_accounts",
    report="reports/benchmark_daas/be_collection_report.csv",
    cache_dir="data/cache/benign",
)
PROTECTED = ["data/interim/daas_accounts", "data/interim/benchmark_daas", "data/raw"]


class FatalAPIError(RuntimeError):
    pass


class FatalGuard:
    """Dung chuong trinh khi loi API nghiem trong hoac qua nhieu loi lien tiep."""

    def __init__(self, max_consecutive: int):
        self.max_consecutive = max_consecutive
        self.consecutive = 0
        self.n_errors = 0

    def ok(self):
        self.consecutive = 0

    def error(self, ex: Exception):
        self.n_errors += 1
        self.consecutive += 1
        msg = str(ex).lower()
        if any(p in msg for p in FATAL_PATTERNS):
            raise FatalAPIError(f"loi API nghiem trong: {str(ex)[:200]}")
        if self.consecutive >= self.max_consecutive:
            raise FatalAPIError(f"{self.consecutive} loi API lien tiep, loi cuoi: {str(ex)[:200]}")


# --------------------------------------------------------------------------- helpers
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def age_bucket(days: float) -> str:
    if days is None or (isinstance(days, float) and math.isnan(days)):
        return ""
    return str(pd.cut([days], AGE_EDGES, labels=AGE_LABELS)[0])


def enforce_event_schema(ev: pd.DataFrame) -> pd.DataFrame:
    ev = ev.reindex(columns=P_EVENT_COLUMNS)
    for c in ["block_number", "timestamp", "is_error"]:
        ev[c] = ev[c].astype("int64")
    for c in INT64_NULLABLE:
        ev[c] = ev[c].astype("Int64")
    ev["is_profit_sharing_tx"] = ev["is_profit_sharing_tx"].astype(bool)
    for c in ["target_address", "source", "tx_hash", "from_address", "to_address", "value_raw",
              "token_address", "method_id", "function_name", "call_type", "contract_created"]:
        ev[c] = ev[c].astype(object)
    ev["trace_id"] = ev["trace_id"].astype(object)
    return ev


def empty_events() -> pd.DataFrame:
    return enforce_event_schema(pd.DataFrame(columns=P_EVENT_COLUMNS))


def load_be(samples_path: Path) -> pd.DataFrame:
    s = pd.read_csv(samples_path)
    need = {"sample_id", "group_id", "address", "label_ref", "split", "t_star_ts",
            "first_activity_ts", "age_bucket"}
    miss = need - set(s.columns)
    if miss:
        raise SystemExit(f"[CRITICAL] samples.csv thieu cot: {sorted(miss)}")
    be = s[s["label_ref"] == "BE"].copy()
    be["address"] = be["address"].astype(str).str.lower()
    if be["address"].duplicated().any():
        raise SystemExit("[CRITICAL] dia chi BE bi trung trong samples.csv")
    p_addr = set(s.loc[s["label_ref"] == "P", "address"].astype(str).str.lower())
    if be["address"].isin(p_addr).any():
        raise SystemExit("[CRITICAL] BE trung voi P trong samples.csv")
    be = be.sort_values("sample_id", kind="mergesort").reset_index(drop=True)
    be["t_star_ts"] = be["t_star_ts"].astype("int64")
    return be


def read_set(p: Path) -> set:
    return {l.strip().lower() for l in p.read_text(encoding="utf-8").splitlines() if l.strip()}


# --------------------------------------------------------------------------- core
def classify_batch(client, addrs: List[str], guard: FatalGuard) -> Dict[str, dict]:
    """Quy tac S02, nhung loi API -> type_error thay vi ngam dinh EOA."""
    out: Dict[str, dict] = {a: {"address": a, "kind": None, "code_len": None,
                                "creation_ts": None, "type_error": ""} for a in addrs}
    for i in range(0, len(addrs), 5):
        chunk = addrs[i:i + 5]
        try:
            for r in client.contract_creation(chunk):
                a = (r.get("contractAddress") or "").lower()
                if a in out:
                    out[a].update(kind="contract", creation_ts=int(r.get("timestamp") or 0) or None)
            guard.ok()
        except EtherscanError as ex:
            guard.error(ex)
            for a in chunk:
                out[a].update(kind="type_error", type_error=f"getcontractcreation: {str(ex)[:150]}")
    for a in addrs:
        if out[a]["kind"] is not None:
            continue
        try:
            d = client.query(module="proxy", action="eth_getCode", address=a, tag="latest")
            guard.ok()
        except EtherscanError as ex:
            guard.error(ex)
            out[a].update(kind="type_error", type_error=f"eth_getCode: {str(ex)[:150]}")
            continue
        code = d.get("result") if isinstance(d, dict) else None
        if not isinstance(code, str) or not code.lower().startswith("0x"):
            out[a].update(kind="type_error", type_error=f"eth_getCode: ket qua thieu/khong hop le {str(code)[:60]}")
            continue
        code = code.lower()
        out[a].update(kind=classify(code), code_len=(len(code) - 2) // 2)
    return out


def collect_account(client, addr: str, t_star: int, ps_set: set, guard: FatalGuard,
                    end_block_cache: Dict[int, int]) -> dict:
    """Thu normal -> internal -> erc20 trong [0, block(t*)], giu timestamp < t*."""
    rec = {"status_collect": "ok", "error": "", "saturated": "", "end_block": None,
           "n_events_fetched": 0, "heavy": False, "events": None}
    try:
        if t_star not in end_block_cache:
            end_block_cache[t_star] = client.block_by_time(t_star, closest="before")
            guard.ok()
        end_block = end_block_cache[t_star]
        rec["end_block"] = end_block
        rows: List[dict] = []
        for s in SOURCES:
            res = client.list_range(SOURCE_ACTION[s], addr, 0, end_block)
            guard.ok()
            if res["saturated_ranges"]:
                rec["saturated"] += f"{s}:{res['saturated_ranges']};"
                rec["status_collect"] = "saturated"
                break
            rows += normalize_rows(addr, s, res["rows"], set())
            if s == "normal":
                n_norm = len({r["tx_hash"] for r in rows if r["source"] == "normal" and r["timestamp"] < t_star})
                if n_norm >= HEAVY_NORMAL_TX:
                    rec["heavy"] = True
                    break
    except EtherscanError as ex:
        guard.error(ex)
        rec.update(status_collect="api_error", error=str(ex)[:200])
        return rec
    ev = pd.DataFrame(rows, columns=EVENT_COLUMNS).drop(columns=["in_sigmetrics_tx_log"])
    rec["n_events_fetched"] = len(ev)
    ev = ev[ev["timestamp"] < t_star].copy()
    ev["is_profit_sharing_tx"] = ev["tx_hash"].isin(ps_set)
    rec["events"] = enforce_event_schema(ev) if len(ev) else empty_events()
    return rec


def summarize(row: pd.Series, t: dict, rec: Optional[dict]) -> dict:
    t_star = int(row["t_star_ts"])
    out = {"sample_id": row["sample_id"], "group_id": row["group_id"], "split": row["split"],
           "address": row["address"], "t_star_ts": t_star, "kind": t["kind"],
           "age_bucket_ref": row["age_bucket"], "realcats_first_ts": int(row["first_activity_ts"]),
           "status_collect": None, "error": t.get("type_error", ""), "saturated": "", "end_block": None,
           "n_events_fetched": 0, "n_events_pre": 0, "n_normal_tx_pre": 0, "n_internal_pre": 0,
           "n_erc20_pre": 0, "n_tx_pre": 0, "n_ps_tx_pre": 0, "first_seen_ts": None,
           "age_days_at_tstar": None, "age_bucket_new": "", "age_bucket_match": False,
           "first_seen_minus_realcats_days": None}
    if rec is not None:
        ev = rec["events"]
        out.update(status_collect=rec["status_collect"], saturated=rec["saturated"],
                   end_block=rec["end_block"], n_events_fetched=rec["n_events_fetched"])
        if rec["error"]:
            out["error"] = rec["error"]
        if ev is not None and len(ev):
            first = int(ev["timestamp"].min())
            age = (t_star - first) / DAY
            out.update(n_events_pre=len(ev),
                       n_normal_tx_pre=int(ev.loc[ev.source == "normal", "tx_hash"].nunique()),
                       n_internal_pre=int((ev.source == "internal").sum()),
                       n_erc20_pre=int((ev.source == "erc20").sum()),
                       n_tx_pre=int(ev["tx_hash"].nunique()),
                       n_ps_tx_pre=int(ev.loc[ev.is_profit_sharing_tx, "tx_hash"].nunique()),
                       first_seen_ts=first, age_days_at_tstar=age, age_bucket_new=age_bucket(age),
                       first_seen_minus_realcats_days=(first - int(row["first_activity_ts"])) / DAY)
            out["age_bucket_match"] = out["age_bucket_new"] == row["age_bucket"]
        if rec["heavy"]:
            out["n_normal_tx_pre"] = max(out["n_normal_tx_pre"], HEAVY_NORMAL_TX)
    # trang thai cuoi (thu tu uu tien)
    if t["kind"] == "type_error":
        st = "type_error"
    elif t["kind"] not in ("eoa", "eoa_7702"):
        st = "not_eoa"
    elif out["status_collect"] == "api_error":
        st = "api_error"
    elif out["status_collect"] == "saturated":
        st = "saturated"
    elif out["n_normal_tx_pre"] >= HEAVY_NORMAL_TX:
        st = "heavy"
    elif out["n_events_pre"] == 0:
        st = "no_events_pre"
    elif not out["age_bucket_match"]:
        st = "age_mismatch"
    else:
        st = "kept"
    out["status"] = st
    return out


def process_batch(client, batch: pd.DataFrame, ps_set: set, guard: FatalGuard,
                  end_block_cache: Dict[int, int], log=print):
    addrs = batch["address"].tolist()
    types = classify_batch(client, addrs, guard)
    acc_rows, ev_parts = [], []
    for _, row in batch.iterrows():
        t = types[row["address"]]
        rec = None
        if t["kind"] in ("eoa", "eoa_7702"):
            rec = collect_account(client, row["address"], int(row["t_star_ts"]), ps_set, guard, end_block_cache)
            if rec["events"] is not None and len(rec["events"]) and not rec["heavy"] \
                    and rec["status_collect"] == "ok":
                ev_parts.append(rec["events"])
        acc_rows.append(summarize(row, t, rec))
    types_df = pd.DataFrame(list(types.values()))
    acc_df = pd.DataFrame(acc_rows)
    keep = set(acc_df.loc[acc_df.status.isin(EVENT_STATUSES), "address"])
    ev = pd.concat(ev_parts, ignore_index=True) if ev_parts else empty_events()
    ev = enforce_event_schema(ev[ev["target_address"].isin(keep)]) if len(ev) else empty_events()
    return types_df, acc_df, ev


# --------------------------------------------------------------------------- checkpoint / run
def part_paths(parts: Path, k: int) -> dict:
    b = f"batch_{k:04d}"
    return {"types": parts / f"{b}_types.csv", "accounts": parts / f"{b}_accounts.csv",
            "events": parts / f"{b}_events.parquet", "done": parts / f"{b}.done"}


def run_collection(client, be: pd.DataFrame, ps_set: set, out_dir: Path, report_path: Path,
                   batch_size: int, max_consecutive: int, retry_errors: bool, samples_sha: str,
                   log=print) -> int:
    parts = out_dir / "_parts"
    parts.mkdir(parents=True, exist_ok=True)
    state_path = parts / "state.json"
    n_batches = math.ceil(len(be) / batch_size)
    state = {"samples_sha256": samples_sha, "batch_size": batch_size, "n_be": len(be)}
    if state_path.exists():
        old = json.loads(state_path.read_text(encoding="utf-8"))
        if {k: old.get(k) for k in state} != state:
            log(f"[CRITICAL] checkpoint khong khop dau vao hien tai: {old} != {state}. "
                f"Doi ten/xoa thu muc {parts} neu muon chay lai tu dau.")
            return 4
    else:
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    if retry_errors:
        n_re = 0
        for k in range(n_batches):
            pp = part_paths(parts, k)
            if pp["done"].exists():
                a = pd.read_csv(pp["accounts"])
                if a["status"].isin(["api_error", "type_error"]).any():
                    pp["done"].unlink(); n_re += 1
        log(f"[INFO] --retry-errors: mo lai {n_re} batch co loi API")

    guard = FatalGuard(max_consecutive)
    end_block_cache: Dict[int, int] = {}
    t0 = time.time()
    calls0, hits0 = client.n_network_calls, client.n_cache_hits
    stop_reason, done_now = "completed", 0
    try:
        for k in range(n_batches):
            pp = part_paths(parts, k)
            if pp["done"].exists():
                continue
            batch = be.iloc[k * batch_size:(k + 1) * batch_size]
            tb = time.time()
            types_df, acc_df, ev = process_batch(client, batch, ps_set, guard, end_block_cache, log)
            types_df.to_csv(pp["types"], index=False)
            acc_df.to_csv(pp["accounts"], index=False)
            ev.to_parquet(pp["events"], index=False)
            pp["done"].write_text(datetime.now(timezone.utc).isoformat(), encoding="utf-8")
            done_now += 1
            vc = acc_df["status"].value_counts().to_dict()
            log(f"[batch {k + 1}/{n_batches}] {len(batch)} BE | {vc} | {len(ev)} event | "
                f"{time.time() - tb:.0f}s | goi mang tich luy run nay: {client.n_network_calls - calls0}")
    except FatalAPIError as ex:
        stop_reason = f"fatal: {ex}"
        log(f"[DUNG] {ex}\n       Batch dang chay KHONG duoc danh dau xong; chay lai lenh cu de resume.")
    except KeyboardInterrupt:
        stop_reason = "interrupted (Ctrl+C)"
        log("[DUNG] nguoi dung ngat. Chay lai lenh cu de resume.")

    run_row = {"run_end_utc": datetime.now(timezone.utc).isoformat(), "seconds": round(time.time() - t0, 1),
               "batches_done_this_run": done_now, "network_calls": client.n_network_calls - calls0,
               "cache_hits": client.n_cache_hits - hits0, "api_errors": guard.n_errors, "stop_reason": stop_reason}
    runs_path = parts / "runs.csv"
    pd.DataFrame([run_row]).to_csv(runs_path, mode="a", header=not runs_path.exists(), index=False)

    merge_and_report(be, parts, n_batches, out_dir, report_path, run_row, log)
    if stop_reason.startswith("fatal"):
        return 3
    if stop_reason.startswith("interrupted"):
        return 130
    return 0


def merge_and_report(be: pd.DataFrame, parts: Path, n_batches: int, out_dir: Path,
                     report_path: Path, run_row: dict, log=print):
    done = [k for k in range(n_batches) if part_paths(parts, k)["done"].exists()]
    types = pd.concat([pd.read_csv(part_paths(parts, k)["types"]) for k in done], ignore_index=True) \
        if done else pd.DataFrame(columns=["address", "kind", "code_len", "creation_ts", "type_error"])
    acc = pd.concat([pd.read_csv(part_paths(parts, k)["accounts"]) for k in done], ignore_index=True) \
        if done else pd.DataFrame(columns=["address", "status", "split", "group_id"])
    evs = [pd.read_parquet(part_paths(parts, k)["events"]) for k in done]
    evs = [e for e in evs if len(e)]
    ev = enforce_event_schema(pd.concat(evs, ignore_index=True)) if evs else empty_events()

    # kiem tra truoc khi ghi
    problems = []
    if list(ev.columns) != P_EVENT_COLUMNS:
        problems.append("schema events khac P")
    if len(ev):
        tmap = dict(zip(be["address"], be["t_star_ts"]))
        if (ev["timestamp"] >= ev["target_address"].map(tmap)).any():
            problems.append("co su kien >= t*")
        if not ev["target_address"].isin(set(acc.loc[acc.status.isin(EVENT_STATUSES), "address"])).all():
            problems.append("events chua tai khoan bi loai")
    if acc["address"].duplicated().any():
        problems.append("tai khoan bi trung giua cac batch")

    out_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    types.to_csv(out_dir / "account_types.csv", index=False)
    acc.to_csv(out_dir / "accounts.csv", index=False)
    ev.to_parquet(out_dir / "events.parquet", index=False)

    runs = pd.read_csv(parts / "runs.csv") if (parts / "runs.csv").exists() else pd.DataFrame()
    rep = []
    add = lambda sec, metric, value, split="": rep.append((sec, split, metric, value))  # noqa: E731
    add("progress", "be_input", len(be))
    add("progress", "batches_total", n_batches)
    add("progress", "batches_done", len(done))
    add("progress", "be_processed", len(acc))
    add("progress", "be_remaining", len(be) - len(acc))
    add("progress", "complete", len(done) == n_batches)
    add("api", "network_calls_this_run", run_row["network_calls"])
    add("api", "cache_hits_this_run", run_row["cache_hits"])
    add("api", "network_calls_all_runs", int(runs["network_calls"].sum()) if len(runs) else 0)
    add("api", "api_errors_this_run", run_row["api_errors"])
    add("api", "seconds_this_run", run_row["seconds"])
    add("api", "stop_reason", run_row["stop_reason"])
    for kname, n in types["kind"].value_counts().items():
        add("account_type", f"kind_{kname}", int(n))
    for st, n in acc["status"].value_counts().items():
        add("status", st, int(n))
    add("status", "success_collect", int(acc["status"].isin(["kept", "heavy", "no_events_pre", "age_mismatch"]).sum()))
    add("status", "failed_api", int(acc["status"].isin(["api_error", "type_error"]).sum()))
    add("status", "excluded_quality", int(acc["status"].isin(["not_eoa", "saturated", "heavy", "no_events_pre", "age_mismatch"]).sum()))
    if len(acc):
        kept = acc[acc.status == "kept"]
        for sp in ["train", "val", "test"]:
            add("by_split", "be_kept", int((kept.split == sp).sum()), sp)
            g = kept[kept.split == sp].groupby("group_id").size()
            add("by_split", "groups_with_2_be_kept", int((g == 2).sum()), sp)
            add("by_split", "groups_with_1_be_kept", int((g == 1).sum()), sp)
        d = pd.to_numeric(acc["first_seen_minus_realcats_days"], errors="coerce").dropna()
        if len(d):
            add("check", "first_seen_vs_realcats_median_abs_days", round(float(d.abs().median()), 4))
            add("check", "first_seen_vs_realcats_abs_gt_1d", int((d.abs() > 1).sum()))
        add("check", "events_rows", len(ev))
        add("check", "events_ps_rows", int(ev["is_profit_sharing_tx"].sum()) if len(ev) else 0)
    add("check", "validation_problems", "; ".join(problems) if problems else "none")
    pd.DataFrame(rep, columns=["section", "split", "metric", "value"]).to_csv(report_path, index=False)

    log("\n===== TOM TAT BE =====")
    log(f"batch xong: {len(done)}/{n_batches} | BE da xu ly: {len(acc)}/{len(be)} | con lai: {len(be) - len(acc)}")
    if len(acc):
        log("trang thai: " + str(acc["status"].value_counts().to_dict()))
        log("loai tai khoan: " + str(types["kind"].value_counts().to_dict()))
    log(f"goi mang run nay: {run_row['network_calls']} | cache: {run_row['cache_hits']} | "
        f"tong goi mang moi lan chay: {int(runs['network_calls'].sum()) if len(runs) else 0}")
    log(f"kiem tra: {'; '.join(problems) if problems else 'OK'}")
    log(f"-> {out_dir}  |  {report_path}")


# --------------------------------------------------------------------------- self test (offline)
class FakeClient:
    """Gia lap EtherscanClient, khong goi mang."""

    def __init__(self, scenario: Dict[str, dict], fatal_after: Optional[int] = None):
        self.sc = scenario
        self.n_network_calls = 0
        self.n_cache_hits = 0
        self.fatal_after = fatal_after
        self.calls_by_action: Dict[str, int] = {}

    def _tick(self, action):
        self.n_network_calls += 1
        self.calls_by_action[action] = self.calls_by_action.get(action, 0) + 1
        if self.fatal_after is not None and self.n_network_calls > self.fatal_after:
            raise EtherscanError("txlist: Invalid API Key")

    def contract_creation(self, addresses):
        self._tick("getcontractcreation")
        return [{"contractAddress": a, "timestamp": "1600000000"} for a in addresses
                if self.sc.get(a, {}).get("contract")]

    def query(self, **p):
        self._tick(p["action"])
        s = self.sc.get(p["address"], {})
        if s.get("code_error"):
            raise EtherscanError("eth_getCode that bai sau 5 lan: HTTP 503")
        if s.get("code_none"):
            return {"jsonrpc": "2.0", "id": 1, "result": None}
        return {"jsonrpc": "2.0", "id": 1, "result": s.get("code", "0x")}

    def block_by_time(self, ts, closest="before"):
        self._tick("getblocknobytime")
        return int(ts // 12)

    def list_range(self, action, address, startblock, endblock, **kw):
        self._tick(action)
        s = self.sc.get(address, {})
        if s.get("saturated") and action == "txlist":
            return {"rows": [], "saturated_ranges": [(0, endblock)]}
        return {"rows": [r for r in s.get(action, []) if int(r["blockNumber"]) <= endblock],
                "saturated_ranges": []}


def _tx(h, ts, frm="0xa", to="0xb", value="1"):
    return {"hash": h, "blockNumber": str(ts // 12), "timeStamp": str(ts), "transactionIndex": "1",
            "from": frm, "to": to, "value": value, "input": "0xa9059cbb0000", "isError": "0",
            "gasUsed": "21000", "functionName": "", "contractAddress": "", "tokenDecimal": "18",
            "traceId": "0", "type": "call"}


def selftest() -> int:
    T = 1_700_000_000
    a = [f"0x{i:040x}" for i in range(1, 13)]
    sc = {
        a[0]: {"txlist": [_tx("0x01", T - 3 * DAY), _tx("0x02", T + 10)],      # eoa, 1-7d, co su kien sau t*
               "txlistinternal": [_tx("0xabc", T - 2 * DAY)], "tokentx": [_tx("0x03", T - DAY)]},
        a[1]: {"contract": True},                                               # contract
        a[2]: {"code": "0x6080604052"},                                         # unknown
        a[3]: {"code": "0xef0100" + "11" * 20, "txlist": [_tx("0x04", T - 2 * DAY)]},  # eoa_7702
        a[4]: {"code_error": True},                                             # loi API -> type_error
        a[5]: {"code_none": True},                                              # ket qua thieu -> type_error
        a[6]: {"txlist": [_tx(f"0xh{i}", T - 5 * DAY + i) for i in range(HEAVY_NORMAL_TX)]},  # heavy
        a[7]: {"txlist": [_tx("0x05", T + 100)]},                               # chi co su kien sau t*
        a[8]: {"saturated": True},                                              # cham tran
        a[9]: {"txlist": [_tx("0x06", T - 40 * DAY)]},                          # lech nhom tuoi
        a[10]: {"txlist": [_tx("0x07", T - 3 * DAY)]},
        a[11]: {"txlist": [_tx("0x08", T - 3 * DAY)]},
    }
    be = pd.DataFrame({"sample_id": [f"G{i:05d}_BE1" for i in range(12)], "group_id": [f"G{i:05d}" for i in range(12)],
                       "address": a, "label_ref": "BE", "split": "train", "t_star_ts": T,
                       "first_activity_ts": T - 3 * DAY, "age_bucket": "1-7d"})
    ps = {"0xabc"}
    fails = []
    tmp = Path(tempfile.mkdtemp(prefix="be_selftest_"))
    quiet = lambda *x, **k: None  # noqa: E731
    try:
        # lan 1: loi nghiem trong sau vai call -> phai dung, ma 3
        rc = run_collection(FakeClient(sc, fatal_after=13), be, ps, tmp / "out", tmp / "rep.csv",
                            batch_size=4, max_consecutive=5, retry_errors=False, samples_sha="x", log=quiet)
        if rc != 3:
            fails.append(f"fatal stop: ma tra ve {rc} != 3")
        n_done1 = len(list((tmp / "out/_parts").glob("*.done")))
        if n_done1 != 1:
            fails.append(f"fatal stop: {n_done1} batch xong, ky vong 1 (batch dang chay khong duoc danh dau)")
        # lan 2: resume voi client tot -> phai hoan tat
        fc = FakeClient(sc)
        rc = run_collection(fc, be, ps, tmp / "out", tmp / "rep.csv", batch_size=4, max_consecutive=5,
                            retry_errors=False, samples_sha="x", log=quiet)
        if rc != 0:
            fails.append(f"resume: ma tra ve {rc}")
        if len(list((tmp / "out/_parts").glob("*.done"))) != 3:
            fails.append("resume: chua du 3 batch")
        acc = pd.read_csv(tmp / "out/accounts.csv").set_index("address")
        ev = pd.read_parquet(tmp / "out/events.parquet")
        expect = {a[0]: "kept", a[1]: "not_eoa", a[2]: "not_eoa", a[3]: "kept", a[4]: "type_error",
                  a[5]: "type_error", a[6]: "heavy", a[7]: "no_events_pre", a[8]: "saturated",
                  a[9]: "age_mismatch", a[10]: "kept", a[11]: "kept"}
        for k, v in expect.items():
            if acc.loc[k, "status"] != v:
                fails.append(f"{k[-4:]}: status {acc.loc[k, 'status']} != {v}")
        types = pd.read_csv(tmp / "out/account_types.csv").set_index("address")
        for k, v in {a[1]: "contract", a[2]: "unknown", a[3]: "eoa_7702", a[0]: "eoa", a[4]: "type_error"}.items():
            if types.loc[k, "kind"] != v:
                fails.append(f"kind {k[-4:]}: {types.loc[k, 'kind']} != {v}")
        if list(ev.columns) != P_EVENT_COLUMNS:
            fails.append("schema events khac P_EVENT_COLUMNS")
        if (ev["timestamp"] >= T).any():
            fails.append("co su kien >= t*")
        if set(ev["target_address"]) != {a[0], a[3], a[10], a[11]}:
            fails.append("events chua tai khoan bi loai / thieu tai khoan kept")
        if int(ev["is_profit_sharing_tx"].sum()) != 1:
            fails.append("danh dau PS sai")
        if acc.loc[a[0], "n_events_pre"] != 3:
            fails.append("cat t* sai cho tai khoan 1")
        if str(ev["tx_index"].dtype) != "Int64" or str(ev["timestamp"].dtype) != "int64":
            fails.append("dtype events sai")
        if fc.calls_by_action.get("txlistinternal", 0) != fc.calls_by_action.get("txlist", 0) - 2:  # heavy + saturated: bo internal
            fails.append(f"heavy/saturated van goi internal: {fc.calls_by_action}")
        # so sanh voi events.parquet that cua P neu co
        p_ev = ROOT / "data/interim/daas_accounts/events.parquet"
        if p_ev.exists():
            try:
                import pyarrow.parquet as pq
                ps_schema = pq.read_schema(p_ev)
                if ps_schema.names != P_EVENT_COLUMNS:
                    fails.append(f"ten cot P that khac: {ps_schema.names}")
                me = pq.read_schema(tmp / "out/events.parquet")
                # string va large_string la cung kieu chuoi (chi khac do dai offset 32/64-bit trong Arrow)
                norm = lambda t: "string" if str(t) in ("string", "large_string", "utf8", "large_utf8") else str(t)  # noqa: E731
                diff = [(n, str(ps_schema.field(n).type), str(me.field(n).type)) for n in P_EVENT_COLUMNS
                        if norm(ps_schema.field(n).type) != norm(me.field(n).type)
                        and str(me.field(n).type) != "null"]
                if diff:
                    fails.append(f"kieu cot khac P: {diff}")
                print(f"[selftest] da doi chieu schema voi {p_ev.relative_to(ROOT)}")
            except ImportError:
                print("[selftest] khong co pyarrow -> bo qua doi chieu schema P that")
        else:
            print("[selftest] khong thay events.parquet cua P -> bo qua doi chieu schema that")
        print(f"[selftest] lan 1 dung dung luc sau {n_done1} batch; lan 2 resume xong.")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if fails:
        print("[selftest] THAT BAI:\n  - " + "\n  - ".join(fails))
        return 1
    print("[selftest] OK: phan loai, cat t*, heavy, saturated, PS, schema, dung khi loi, resume")
    return 0


# --------------------------------------------------------------------------- main
def estimate(be: pd.DataFrame) -> dict:
    n = len(be)
    est = {"getcontractcreation": math.ceil(n / 5), "eth_getCode": n,
           "getblocknobytime": int(be["t_star_ts"].nunique()), "txlist": n, "txlistinternal": n, "tokentx": n}
    est["total_min"] = sum(est.values())
    return est


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k, v in DEFAULTS.items():
        ap.add_argument("--" + k.replace("_", "-"), default=v)
    ap.add_argument("--batch-size", type=int, default=100)
    ap.add_argument("--rate-limit", type=float, default=2.0, help="call/giay (partner mac dinh 2.0)")
    ap.add_argument("--max-consecutive-errors", type=int, default=5)
    ap.add_argument("--retry-errors", action="store_true", help="chay lai cac batch co api_error/type_error")
    ap.add_argument("--dry-run", action="store_true", help="khong goi mang; kiem tra dau vao + uoc tinh")
    ap.add_argument("--selftest", action="store_true", help="kiem tra logic offline voi client gia lap")
    ap.add_argument("--keep-all-events", action="store_true",
                    help="luu ca su kien cua BE age_mismatch (de ghep lai theo tuoi that); nen dung out-dir rieng")
    a = ap.parse_args()

    if a.selftest:
        return selftest()

    samples, ps_path = ROOT / a.samples, ROOT / a.ps_tx
    out_dir, report = ROOT / a.out_dir, ROOT / a.report
    for prot in PROTECTED:
        if out_dir.resolve() == (ROOT / prot).resolve() or (ROOT / prot).resolve() in out_dir.resolve().parents:
            print(f"[CRITICAL] out-dir {out_dir} nam trong vung bao ve {prot}")
            return 4
    for f in (samples, ps_path):
        if not f.exists():
            print(f"[CRITICAL] thieu dau vao: {f}")
            return 1
    be = load_be(samples)
    ps_set = read_set(ps_path)
    est = estimate(be)
    print(f"[OK] {len(be)} BE | {be['t_star_ts'].nunique()} moc t* | {len(ps_set):,} PS tx | "
          f"{math.ceil(len(be) / a.batch_size)} batch x {a.batch_size}")
    print(f"[UOC TINH] toi thieu {est['total_min']:,} call ({est}); them trang cho vi nhieu giao dich.")
    print(f"           o {a.rate_limit} call/s ~ {est['total_min'] / a.rate_limit / 3600:.1f} gio (chua tinh do tre mang)")

    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    key = os.getenv("ETHERSCAN_API_KEY")
    if a.dry_run:
        print(f"[dry-run] ETHERSCAN_API_KEY: {'co' if key and key != 'your_etherscan_api_key_here' else 'THIEU'}")
        print(f"[dry-run] cot events se ghi: {P_EVENT_COLUMNS}")
        parts = out_dir / "_parts"
        done = len(list(parts.glob("*.done"))) if parts.exists() else 0
        print(f"[dry-run] checkpoint hien co: {done} batch xong. Khong goi mang, khong ghi file.")
        return 0
    if not key or key == "your_etherscan_api_key_here":
        sys.exit("[CRITICAL] Thieu ETHERSCAN_API_KEY trong .env")

    client = EtherscanClient(key, ROOT / a.cache_dir, rate_limit=a.rate_limit)
    if a.keep_all_events:
        EVENT_STATUSES.add("age_mismatch")
    return run_collection(client, be, ps_set, out_dir, report, a.batch_size, a.max_consecutive_errors,
                          a.retry_errors, sha256(samples))


if __name__ == "__main__":
    sys.exit(main())