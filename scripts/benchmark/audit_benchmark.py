#!/usr/bin/env python3
"""
Audit benchmark A/B/C truoc khi freeze (offline, khong goi API, khong sua du lieu).

Kiem tra (FAIL = phai sua truoc khi freeze; WARN = can ghi trong khoa luan; INFO = so lieu mo ta):
  S  cau truc tung set : cot, set, sample_id/dia chi duy nhat, nhan nhat quan, nhom 1 P + 1..2 BE,
                         split dung moc, tuoi vi va nhom tuoi nhat quan, P/BE cung nhom tuoi.
  P  doi chieu nguon   : P co trong DaaS accounts va t* = evidence + delta; BE khong thuoc DaaS,
                         la EOA trong kho BE, va t* <= moc da thu lich su BE.
  X  giua cac set      : B la tap con cua A; C cung nhom voi A, t*_C = t*_A - 1 ngay;
                         sample_id cua BE co doi dia chi giua cac set khong (WARN).
  E  su kien (qua dataset_loader): moi mau co >= 1 su kien sau cat; khong su kien >= t*;
                         set B khong con PS; tuoi vi tinh lai tu su kien khop first_activity_ts.
  L  ro ri             : du lieu tra cho view khong chua cot sinh tu nhan.
  D  mo ta             : so su kien, tuoi vi, ty le dia chi "vanity" 0x0000... theo P/BE (shortcut).
  R  doi chieu sets_report.csv.

Neu khong co FAIL: ghi reports/benchmark_daas/benchmark_manifest.json (SHA-256 + so luong) = freeze.
Manifest da ton tai va khac -> FAIL, tru khi them --refreeze.

Chay:  python scripts/benchmark/audit_benchmark.py
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
from src.benchmark import dataset_loader as dl  # noqa: E402

DAY = 86_400
T_VAL, T_TEST, T_END = (int(pd.Timestamp(x, tz="UTC").timestamp()) for x in ("2024-01-01", "2024-04-01", "2024-08-01"))
AGE_LABELS = ["<1d", "1-7d", "7-30d", ">=30d"]
AGE_EDGES = [-1, 1, 7, 30, 1e9]


class Audit:
    def __init__(self):
        self.rows = []

    def add(self, check, set_name, status, detail, value=""):
        self.rows.append({"check": check, "set": set_name, "status": status, "detail": detail, "value": value})

    def ok(self, check, set_name, cond, detail, value="", warn=False):
        self.add(check, set_name, "PASS" if cond else ("WARN" if warn else "FAIL"), detail, value)
        return cond

    def df(self):
        return pd.DataFrame(self.rows, columns=["check", "set", "status", "detail", "value"])


def bucket(days):
    return pd.cut(pd.Series(days, dtype="float64"), AGE_EDGES, labels=AGE_LABELS).astype(str).to_numpy()


def split_of(t):
    t = np.asarray(t)
    return np.where(t < T_VAL, "train", np.where(t < T_TEST, "val", "test"))


def audit_structure(au: Audit, name: str, s: pd.DataFrame):
    au.ok("S1_columns", name, all(c in s.columns for c in dl.SAMPLE_COLUMNS), "du cot samples")
    au.ok("S2_unique_sample_id", name, not s["sample_id"].duplicated().any(), "sample_id duy nhat")
    au.ok("S3_unique_address", name, not s["address"].duplicated().any(), "dia chi duy nhat trong set")
    lab = ((s.label_ref == "P") == (s.y_true == 1)) & ((s.y_true == 1) == (s.source == "daas")) & \
          ((s.y_true == 1) == (s.events_dir.astype(str).str.contains("daas_accounts")))
    au.ok("S4_label_consistency", name, bool(lab.all()), "label_ref / y_true / source / events_dir nhat quan")
    g = s.groupby("group_id")
    n_p, n_be = g["y_true"].sum(), g["y_true"].apply(lambda x: (x == 0).sum())
    au.ok("S5_group_shape", name, bool((n_p == 1).all() and n_be.between(1, 2).all()), "moi nhom 1 P + 1..2 BE",
          f"nhom 1:2 = {int((n_be == 2).sum())}, nhom 1:1 = {int((n_be == 1).sum())}")
    au.ok("S6_group_consistent", name, bool((g["split"].nunique() == 1).all() and (g["t_star_ts"].nunique() == 1).all()
                                            and (g["age_bucket"].nunique() == 1).all()),
          "trong nhom cung split, t*, nhom tuoi")
    au.ok("S7_n_be_in_group", name, bool((s["n_be_in_group"] == s["group_id"].map(n_be)).all()), "n_be_in_group dung")
    au.ok("S8_split_bounds", name, bool((split_of(s.t_star_ts) == s.split.to_numpy()).all() and (s.t_star_ts < T_END).all()),
          "split dung moc 2024-01-01 / 2024-04-01, t* < 2024-08-01")
    au.ok("S9_activity_before_tstar", name, bool((s.first_activity_ts < s.t_star_ts).all()), "bat dau hoat dong truoc t*")
    age = (s.t_star_ts - s.first_activity_ts) / DAY
    au.ok("S10_age_consistent", name, bool(np.allclose(age, s.age_days_at_tstar) and (bucket(age) == s.age_bucket.to_numpy()).all()),
          "age_days_at_tstar va age_bucket khop first_activity_ts")
    for sp in dl.SPLITS:
        for lr in ["P", "BE"]:
            au.add("S11_counts", name, "INFO", f"{sp} {lr}", int(((s.split == sp) & (s.label_ref == lr)).sum()))


def audit_sources(au: Audit, name: str, s: pd.DataFrame, p_acc: pd.DataFrame, be_acc: pd.DataFrame, scam: set):
    delta = dl.DELTA_BY_SET[name]
    p = s[s.y_true == 1].merge(p_acc[["address", "evidence_ts", "first_seen_ts"]], on="address", how="left")
    au.ok("P1_p_in_daas", name, bool(p.evidence_ts.notna().all()), "moi P co trong DaaS accounts.csv")
    au.ok("P2_p_tstar_rule", name, bool((p.t_star_ts == p.evidence_ts + delta).all()), f"t* cua P = evidence + {delta}s")
    au.ok("P3_p_first_seen", name, bool((p.first_activity_ts == p.first_seen_ts).all()), "first_activity_ts cua P = first_seen_ts")
    b = s[s.y_true == 0].merge(be_acc[["address", "t_star_ts", "kind", "status", "first_seen_ts"]].rename(
        columns={"t_star_ts": "t_coll"}), on="address", how="left")
    au.ok("P4_be_not_daas", name, not b.address.isin(set(p_acc.address)).any(), "BE khong thuoc DaaS")
    au.ok("P5_be_in_pool", name, bool(b.t_coll.notna().all() and b.kind.isin(["eoa", "eoa_7702"]).all()
                                      and b.status.isin(["kept", "age_mismatch"]).all()), "BE la EOA trong kho BE")
    au.ok("P6_be_coverage", name, bool((b.t_star_ts <= b.t_coll).all()), "t* <= moc da thu lich su BE (khong thieu du lieu)")
    au.ok("P7_be_first_seen", name, bool((b.first_activity_ts == b.first_seen_ts).all()), "first_activity_ts cua BE = first_seen_ts kho BE")
    if scam:
        au.ok("P8_be_not_scam_list", name, not b.address.isin(scam).any(), "BE khong nam trong danh sach scam HF")


def audit_cross(au: Audit, S: dict):
    A = S["A"]
    key = ["group_id", "address", "t_star_ts", "split", "y_true"]
    b = S["B"].merge(A[key], on=key, how="left", indicator=True)
    au.ok("X1_B_subset_A", "B", bool((b["_merge"] == "both").all()), "moi dong B trung dong A (nhom, dia chi, t*, split)")
    c = S["C"].merge(A[["group_id", "address", "t_star_ts"]].rename(columns={"t_star_ts": "tA"}),
                     on=["group_id", "address"], how="left")
    au.ok("X2_C_from_A", "C", bool(c.tA.notna().all() and (c.t_star_ts == c.tA - DAY).all()),
          "C cung nhom/dia chi voi A va t*_C = t*_A - 1 ngay")
    for k in ["B", "C"]:
        m = S[k].merge(A[["sample_id", "address"]], on="sample_id", how="left", suffixes=("", "_A"))
        n = int((m.address_A.notna() & (m.address != m.address_A)).sum())
        au.ok("X3_sample_id_stable", k, n == 0, "cung sample_id -> cung dia chi voi set A "
              "(neu WARN: doi chieu giua set bang group_id + address)", n, warn=True)


def audit_events(au: Audit, name: str, s: pd.DataFrame, paths):
    ev, st = dl.load_events_internal(name, paths, verify=False)
    au.ok("E1_every_sample_has_events", name, st["samples_without_events"] == 0, "moi mau co >= 1 su kien sau cat",
          st["samples_without_events"])
    tm = ev["sample_id"].map(dict(zip(s.sample_id, s.t_star_ts)))
    au.ok("E2_no_future_events", name, bool((ev["timestamp"] < tm).all()), "khong su kien >= t*", st["rows_after_tstar"])
    if name == "B":
        au.ok("E3_B_no_ps", name, not ev["is_profit_sharing_tx"].any(), "set B khong con giao dich PS", st["ps_rows_removed"])
    raw, _ = dl.load_events_internal(name, paths, verify=False, drop_exact_duplicates=False, remove_ps_for_b=False)
    first = raw.groupby("sample_id")["timestamp"].min()
    au.ok("E4_age_from_events", name, bool((s.set_index("sample_id")["first_activity_ts"] == first.reindex(s.sample_id)).all()),
          "tuoi vi tinh lai tu su kien (truoc t*) khop first_activity_ts cho ca P va BE")
    au.add("E5_exact_duplicates", name, "INFO", "dong su kien trung y het da bo (P va BE xu ly nhu nhau)",
           st["exact_duplicates_dropped"])
    pub = dl.load_events(name, paths, verify=False)
    au.ok("L1_events_no_label_cols", name, not any(c in pub.columns for c in dl.FORBIDDEN_EVENT_COLUMNS),
          "events tra cho view khong co cot sinh tu nhan")
    samp = dl.load_samples(name, paths, verify=False)
    au.ok("L2_samples_no_label_cols", name, not any(c in samp.columns for c in dl.HIDDEN_SAMPLE_COLUMNS),
          "samples tra cho view khong co nhan")
    # mo ta (shortcut)
    lab = s.set_index("sample_id")["label_ref"]
    n_ev = ev.groupby("sample_id").size().reindex(s.sample_id).fillna(0)
    n_tx = ev.groupby("sample_id")["tx_hash"].nunique().reindex(s.sample_id).fillna(0)
    has_ps = raw[raw.is_profit_sharing_tx].groupby("sample_id").size().reindex(s.sample_id).fillna(0) > 0
    for lr in ["P", "BE"]:
        ids = lab.index[lab == lr]
        sub = s[s.label_ref == lr]
        vanity = sub.address.str.startswith("0x0000") | sub.address.str.endswith("0000")
        au.add("D1_events_median", name, "INFO", f"{lr}: trung vi so su kien truoc t*", float(n_ev[ids].median()))
        au.add("D2_tx_median", name, "INFO", f"{lr}: trung vi so giao dich truoc t*", float(n_tx[ids].median()))
        au.add("D3_age_median_days", name, "INFO", f"{lr}: trung vi tuoi vi tai t* (ngay)", round(float(sub.age_days_at_tstar.median()), 3))
        au.add("D4_has_ps_before_tstar", name, "INFO", f"{lr}: ty le co giao dich PS truoc t* (truoc khi bo)", round(float(has_ps[ids].mean()), 4))
        au.add("D5_vanity_address", name, "INFO", f"{lr}: ty le dia chi dang 0x0000.../...0000", round(float(vanity.mean()), 4))
    # tuoi trong tung nhom tuoi: nhom ">=30d" rat rong, P va BE co the lech manh
    for b in AGE_LABELS:
        pa = s[(s.label_ref == "P") & (s.age_bucket == b)].age_days_at_tstar
        ba = s[(s.label_ref == "BE") & (s.age_bucket == b)].age_days_at_tstar
        if len(pa) and len(ba):
            ratio = float(ba.median()) / max(float(pa.median()), 1e-9)
            au.ok("D6_age_within_bucket", name, ratio <= 2.0,
                  f"nhom {b}: trung vi tuoi BE / P (<= 2 la can bang)",
                  f"P {pa.median():.2f}d, BE {ba.median():.2f}d, x{ratio:.1f}", warn=True)


def audit_report(au: Audit, S: dict, report: Path):
    if not report.exists():
        au.add("R1_sets_report", "", "WARN", "khong thay sets_report.csv de doi chieu")
        return
    r = pd.read_csv(report)
    for k, s in S.items():
        bad = []
        for sp in dl.SPLITS:
            for metric, lr in [("p", "P"), ("be", "BE")]:
                v = r[(r["set"] == k) & (r["split"] == sp) & (r["metric"] == metric) & r["age_bucket"].isna()]["value"]
                if len(v) and int(float(v.iloc[0])) != int(((s.split == sp) & (s.label_ref == lr)).sum()):
                    bad.append(f"{sp}/{lr}")
        au.ok("R1_sets_report", k, not bad, "so luong khop sets_report.csv", ",".join(bad))


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--p-accounts", default="data/interim/daas_accounts/accounts.csv")
    ap.add_argument("--be-accounts", default="data/interim/benign_pool/accounts.csv")
    ap.add_argument("--scam-list", default="data/raw/benign/fraud_by_activity/addr_labels_balanced.csv")
    ap.add_argument("--sets-report", default="reports/benchmark_daas/sets_report.csv")
    ap.add_argument("--out", default="reports/benchmark_daas/audit_report.csv")
    ap.add_argument("--refreeze", action="store_true", help="ghi de manifest da co")
    a = ap.parse_args()
    paths = dl.BenchmarkPaths()
    au = Audit()

    S = {k: dl.read_samples_raw(k, paths, verify=False) for k in dl.SETS}
    p_acc = pd.read_csv(ROOT / a.p_accounts)
    p_acc["address"] = p_acc["address"].str.lower()
    be_acc = pd.read_csv(ROOT / a.be_accounts)
    be_acc["address"] = be_acc["address"].str.lower()
    scam = set()
    if (ROOT / a.scam_list).exists():
        hf = pd.read_csv(ROOT / a.scam_list, usecols=["address", "is_scam"])
        scam = set(hf.loc[hf.is_scam == 1, "address"].str.lower())

    for k, s in S.items():
        print(f"[..] audit set {k}")
        audit_structure(au, k, s)
        audit_sources(au, k, s, p_acc, be_acc, scam)
        audit_events(au, k, s, paths)
    audit_cross(au, S)
    audit_report(au, S, ROOT / a.sets_report)

    # freeze
    mf = paths.manifest_file()
    files = {f"samples_{k}": paths.samples_file(k) for k in dl.SETS}
    files.update({"p_events": ROOT / paths.p_events, "be_events": ROOT / paths.be_events,
                  "p_accounts": ROOT / a.p_accounts, "be_pool_accounts": ROOT / a.be_accounts})
    hashes = {n: {"path": p.relative_to(ROOT).as_posix(), "sha256": dl.sha256(p), "bytes": p.stat().st_size}
              for n, p in files.items()}
    if mf.exists() and not a.refreeze:
        old = json.loads(mf.read_text(encoding="utf-8")).get("files", {})
        diff = [n for n in hashes if old.get(n, {}).get("sha256") != hashes[n]["sha256"]]
        au.ok("F1_manifest_unchanged", "", not diff, "du lieu trung voi manifest da freeze", ",".join(diff))

    rep = au.df()
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    rep.to_csv(out, index=False)
    n_fail, n_warn = int((rep.status == "FAIL").sum()), int((rep.status == "WARN").sum())
    print("\n" + rep[rep.status != "INFO"].to_string(index=False))
    print("\n-- So lieu mo ta (INFO) --")
    info = rep[rep.status == "INFO"]
    print(info[info.check.str.startswith("D")].pivot_table(index=["set", "detail"], values="value", aggfunc="first").to_string())

    if n_fail == 0 and (not mf.exists() or a.refreeze):
        counts = {k: {sp: {lr: int(((s.split == sp) & (s.label_ref == lr)).sum()) for lr in ["P", "BE"]}
                      for sp in dl.SPLITS} for k, s in S.items()}
        man = {"name": "benchmark_daas_v1", "frozen_utc": datetime.now(timezone.utc).isoformat(), "git_commit": git_commit(),
               "rules": {"t_star": "A,B: evidence_ts + 86400; C: evidence_ts", "set_B": "remove profit-sharing events (P and BE)",
                         "cut": "timestamp < t_star_ts per sample", "splits": "train < 2024-01-01 <= val < 2024-04-01 <= test < 2024-08-01",
                         "age_buckets": AGE_LABELS, "exact_duplicate_events": "dropped by dataset_loader"},
               "files": hashes, "counts": counts}
        mf.parent.mkdir(parents=True, exist_ok=True)
        mf.write_text(json.dumps(man, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[FREEZE] da ghi {mf.relative_to(ROOT)}")
    print(f"\n-> {out.relative_to(ROOT)} | FAIL={n_fail} WARN={n_warn}")
    if n_fail:
        print("[FAIL] chua freeze. Xem cac dong FAIL o tren.")
        return 2
    print("[OK] audit dat")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
