#!/usr/bin/env python3
"""
Ghep lai DaaS P voi kho BE theo TUOI VI THAT va xuat 3 bo benchmark A / B / C (offline, khong goi API).

Vi sao can: build_samples.py ghep theo first_time cua Real-CATS; khi thu lich su that,
44% BE hoa ra gia hon. Script nay ghep lai bang first_seen_ts tinh tu giao dich on-chain.

Dau vao : data/interim/daas_accounts/accounts.csv, events.parquet   (P, cua partner, chi doc)
          data/interim/benign_pool/accounts.csv, events.parquet     (kho BE, tu --keep-all-events)
Dau ra  : data/interim/benchmark_daas/samples_A.csv, samples_B.csv, samples_C.csv
          reports/benchmark_daas/sets_report.csv
          (KHONG ghi de samples.csv cu)

Quy tac (theo README partner, cua so Real-CATS):
  Split theo t*: train < 2024-01-01 <= val < 2024-04-01 <= test < 2024-08-01.
  Set A: t* = evidence_ts + 1 ngay. Mot P ghep toi da 2 BE cung nhom tuoi that tai t*
         (<1d, 1-7d, 7-30d, >=30d), BE phai co giao dich truoc t* va da duoc thu lich su
         den it nhat t* (t* <= t* luc thu) -> khong can goi them API. Khong dung lai BE.
         Thu tu ghep: test -> val -> train; trong split: tron (seed 0) roi tre truoc;
         chon BE co ngay bat dau gan P nhat.
  Set B: cung nhom voi A, bo moi giao dich profit-sharing o CA P va BE; giu tai khoan con
         >= 1 su kien truoc t*.
  Set C: t* = evidence_ts (delta = 0), cung nhom voi A. Giu P co >= 1 su kien truoc evidence;
         giu BE co >= 1 su kien truoc t* moi va cung nhom tuoi voi P tai t* moi; split tinh lai.
  Moi set: giu nhom khi P con lai va co >= --min-be BE con lai.

Chay:
  python scripts/benchmark/build_benchmark_sets.py
  python scripts/benchmark/build_benchmark_sets.py --min-be 2   # chi giu nhom du 1:2
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

DAY = 86_400
SEED = 0
K = 2
AGE_LABELS = ["<1d", "1-7d", "7-30d", ">=30d"]
AGE_EDGES = [-1, 1, 7, 30, 1e9]
AGE_LO = {"<1d": 0, "1-7d": 1, "7-30d": 7, ">=30d": 30}
AGE_HI = {"<1d": 1, "1-7d": 7, "7-30d": 30, ">=30d": 1e6}
SPLITS = ["train", "val", "test"]


def ts(s):
    return int(pd.Timestamp(s, tz="UTC").timestamp())


T_VAL, T_TEST, T_END = ts("2024-01-01"), ts("2024-04-01"), ts("2024-08-01")


def split_of(t):
    t = np.asarray(t)
    return np.where(t < T_VAL, "train", np.where(t < T_TEST, "val", "test"))


def bucket(days):
    return pd.cut(pd.Series(days, dtype="float64"), AGE_EDGES, labels=AGE_LABELS).astype(str).to_numpy()


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


class EventIndex:
    """Dem nhanh so su kien truoc mot moc t cho tung dia chi (tat ca / khong-PS)."""

    def __init__(self, ev: pd.DataFrame):
        ev = ev.sort_values(["target_address", "timestamp"], kind="mergesort")
        self.all, self.nonps = {}, {}
        for a, g in ev.groupby("target_address", sort=False):
            t = g["timestamp"].to_numpy("int64")
            self.all[a] = t
            self.nonps[a] = t[~g["is_profit_sharing_tx"].to_numpy(bool)]

    def before(self, addr, t, nonps=False):
        arr = (self.nonps if nonps else self.all).get(addr)
        return 0 if arr is None else int(np.searchsorted(arr, t, side="left"))


def load_events(path: Path) -> pd.DataFrame:
    ev = pd.read_parquet(path, columns=["target_address", "timestamp", "is_profit_sharing_tx"])
    ev["target_address"] = ev["target_address"].astype(str).str.lower()
    ev["timestamp"] = ev["timestamp"].astype("int64")
    ev["is_profit_sharing_tx"] = ev["is_profit_sharing_tx"].astype(bool)
    return ev


def match_A(p: pd.DataFrame, be: pd.DataFrame, rep: list):
    be = be.sort_values("first_seen_ts", kind="mergesort").reset_index(drop=True)
    fs = be["first_seen_ts"].to_numpy("int64")
    tcoll = be["t_coll"].to_numpy("int64")
    used = np.zeros(len(be), bool)
    groups = []
    for sp in ["test", "val", "train"]:
        q = p[p["split"] == sp].sample(frac=1, random_state=SEED).sort_values("age_days", kind="mergesort")
        for _, r in q.iterrows():
            t, b, f = int(r["t_star_ts"]), r["age_bucket"], int(r["first_seen_ts"])
            lo = np.searchsorted(fs, t - AGE_HI[b] * DAY, side="left")
            hi = np.searchsorted(fs, t - AGE_LO[b] * DAY, side="left")
            idx = np.arange(lo, hi)
            idx = idx[~used[idx] & (tcoll[idx] >= t) & (fs[idx] < t)]
            if len(idx) == 0:
                continue
            pick = idx[np.argsort(np.abs(fs[idx] - f), kind="mergesort")[:K]]
            used[pick] = True
            groups.append((r, be.loc[pick]))
    rep.append(("A", "", "", "be_used", int(used.sum())))
    return groups


def rows_for(set_name, gid, pr, bes, t, sp, p_bucket, be_age):
    g = f"G{gid:05d}"
    out = [dict(sample_id=f"{g}_P", group_id=g, set=set_name, address=pr["address"], source="daas",
                events_dir="data/interim/daas_accounts", label_ref="P", y_true=1, split=sp, t_star_ts=t,
                first_activity_ts=int(pr["first_seen_ts"]), age_days_at_tstar=(t - int(pr["first_seen_ts"])) / DAY,
                age_bucket=p_bucket)]
    for n, (_, b) in enumerate(bes.iterrows(), 1):
        out.append(dict(sample_id=f"{g}_BE{n}", group_id=g, set=set_name, address=b["address"], source="real_cats",
                        events_dir="data/interim/benign_pool", label_ref="BE", y_true=0, split=sp, t_star_ts=t,
                        first_activity_ts=int(b["first_seen_ts"]), age_days_at_tstar=be_age(b),
                        age_bucket=p_bucket))
    return out


def build_sets(groups, p_idx: EventIndex, be_idx: EventIndex, min_be: int, rep: list):
    A, B, C = [], [], []
    drop = {"B_p_empty": 0, "B_be_empty": 0, "C_p_no_history": 0, "C_be_no_history": 0, "C_be_bucket": 0}
    for gid, (pr, bes) in enumerate(groups):
        tA = int(pr["t_star_ts"])
        sp = str(pr["split"])
        A += rows_for("A", gid, pr, bes, tA, sp, pr["age_bucket"], lambda b: (tA - int(b["first_seen_ts"])) / DAY)
        # B
        if p_idx.before(pr["address"], tA, nonps=True) == 0:
            drop["B_p_empty"] += 1
        else:
            ok = bes[[be_idx.before(a, tA, nonps=True) > 0 for a in bes["address"]]]
            drop["B_be_empty"] += len(bes) - len(ok)
            if len(ok) >= min_be:
                B += rows_for("B", gid, pr, ok, tA, sp, pr["age_bucket"], lambda b: (tA - int(b["first_seen_ts"])) / DAY)
        # C
        tC = int(pr["evidence_ts"])
        if p_idx.before(pr["address"], tC) == 0:
            drop["C_p_no_history"] += 1
            continue
        pb = bucket([(tC - int(pr["first_seen_ts"])) / DAY])[0]
        keep = []
        for _, b in bes.iterrows():
            if be_idx.before(b["address"], tC) == 0:
                drop["C_be_no_history"] += 1
            elif bucket([(tC - int(b["first_seen_ts"])) / DAY])[0] != pb:
                drop["C_be_bucket"] += 1
            else:
                keep.append(b.name)
        if len(keep) >= min_be:
            C += rows_for("C", gid, pr, bes.loc[keep], tC, str(split_of([tC])[0]), pb,
                          lambda b: (tC - int(b["first_seen_ts"])) / DAY)
    for k, v in drop.items():
        rep.append((k[0], "", "", k[2:], v))
    return [pd.DataFrame(x) for x in (A, B, C)]


def finalize(s: pd.DataFrame) -> pd.DataFrame:
    s = s.copy()
    n_be = s[s.label_ref == "BE"].groupby("group_id").size()
    s["n_be_in_group"] = s["group_id"].map(n_be).fillna(0).astype(int)
    s["t_star_utc"] = pd.to_datetime(s["t_star_ts"], unit="s", utc=True).dt.strftime("%Y-%m-%d %H:%M:%S")
    s["t_star_month"] = pd.to_datetime(s["t_star_ts"], unit="s", utc=True).dt.strftime("%Y-%m")
    cols = ["sample_id", "group_id", "set", "address", "source", "events_dir", "label_ref", "y_true", "split",
            "t_star_ts", "t_star_utc", "t_star_month", "first_activity_ts", "age_days_at_tstar", "age_bucket",
            "n_be_in_group"]
    return s[cols]


def validate(s: pd.DataFrame, name: str, p_idx, be_idx, tcoll: dict, p_all: set) -> list:
    e = []
    if s["address"].duplicated().any():
        e.append(f"{name}: dia chi trung")
    if (s["first_activity_ts"] >= s["t_star_ts"]).any():
        e.append(f"{name}: bat dau sau t*")
    if (bucket(s["age_days_at_tstar"]) != s["age_bucket"].to_numpy()).any():
        e.append(f"{name}: lech nhom tuoi")
    be = s[s.label_ref == "BE"]
    if be["address"].isin(p_all).any():
        e.append(f"{name}: BE trung P")
    if (be["t_star_ts"] > be["address"].map(tcoll)).any():
        e.append(f"{name}: t* vuot moc da thu lich su BE")
    if (split_of(s["t_star_ts"]) != s["split"].to_numpy()).any() or (s["t_star_ts"] >= T_END).any():
        e.append(f"{name}: sai split")
    if s.groupby("group_id")["label_ref"].apply(lambda x: (x == "P").sum()).ne(1).any():
        e.append(f"{name}: nhom khong co dung 1 P")
    nonps = name == "B"
    for a, t, src in zip(s["address"], s["t_star_ts"], s["source"]):
        idx = p_idx if src == "daas" else be_idx
        if idx.before(a, int(t), nonps=nonps) == 0:
            e.append(f"{name}: tai khoan khong co su kien truoc t*")
            break
    return e


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--p-accounts", default="data/interim/daas_accounts/accounts.csv")
    ap.add_argument("--p-events", default="data/interim/daas_accounts/events.parquet")
    ap.add_argument("--be-accounts", default="data/interim/benign_pool/accounts.csv")
    ap.add_argument("--be-events", default="data/interim/benign_pool/events.parquet")
    ap.add_argument("--out-dir", default="data/interim/benchmark_daas")
    ap.add_argument("--report", default="reports/benchmark_daas/sets_report.csv")
    ap.add_argument("--min-be", type=int, default=1, choices=[1, 2])
    a = ap.parse_args()

    paths = {k: ROOT / getattr(a, k) for k in ["p_accounts", "p_events", "be_accounts", "be_events"]}
    for k, f in paths.items():
        if not f.exists():
            print(f"[CRITICAL] thieu {f}")
            return 1
    rep = [("input_sha256", "", "", f.name if "accounts" not in k else k, sha256(f)) for k, f in paths.items()]

    p = pd.read_csv(paths["p_accounts"])
    p["address"] = p["address"].astype(str).str.lower()
    p_all = set(p["address"])
    rep.append(("input", "", "", "p_accounts", len(p)))
    p["t_star_ts"] = (p["evidence_ts"] + DAY).astype("int64")
    p = p[p["t_star_ts"] < T_END].copy()
    p["age_days"] = (p["t_star_ts"] - p["first_seen_ts"]) / DAY
    p["age_bucket"] = bucket(p["age_days"])
    p["split"] = split_of(p["t_star_ts"])
    rep.append(("input", "", "", "p_in_window", len(p)))

    be = pd.read_csv(paths["be_accounts"])
    be["address"] = be["address"].astype(str).str.lower()
    rep.append(("input", "", "", "be_accounts", len(be)))
    be = be[be["status"].isin(["kept", "age_mismatch"]) & be["first_seen_ts"].notna()].copy()
    be = be[~be["address"].isin(p_all)].drop_duplicates("address")
    be["first_seen_ts"] = be["first_seen_ts"].astype("int64")
    be["t_coll"] = be["t_star_ts"].astype("int64")
    rep.append(("input", "", "", "be_pool_usable", len(be)))
    tcoll = dict(zip(be["address"], be["t_coll"]))

    print("[..] doc events P va BE")
    p_idx = EventIndex(load_events(paths["p_events"]))
    be_ev = load_events(paths["be_events"])
    missing = set(be["address"]) - set(be_ev["target_address"])
    if missing:
        print(f"[WARN] {len(missing)} BE trong kho khong co events -> loai")
        be = be[~be["address"].isin(missing)]
    be_idx = EventIndex(be_ev)

    for sp in SPLITS:
        for b in AGE_LABELS:
            rep.append(("pool", sp, b, "p_candidates", int(((p.split == sp) & (p.age_bucket == b)).sum())))

    groups = match_A(p, be, rep)
    sets = build_sets(groups, p_idx, be_idx, a.min_be, rep)
    if a.min_be == 2:
        sets[0] = sets[0][sets[0].groupby("group_id")["label_ref"].transform(lambda x: (x == "BE").sum()) >= 2]
    out = ROOT / a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    errors = []
    print(f"\n== Ket qua (min_be={a.min_be}) ==")
    for name, s in zip("ABC", sets):
        s = finalize(s)
        errors += validate(s, name, p_idx, be_idx, tcoll, p_all)
        s.to_csv(out / f"samples_{name}.csv", index=False)
        pp, bb = s[s.label_ref == "P"], s[s.label_ref == "BE"]
        tab = pd.crosstab(pp["split"], pp["age_bucket"]).reindex(index=SPLITS, columns=AGE_LABELS, fill_value=0)
        tab["P"] = tab.sum(axis=1)
        tab["BE"] = bb["split"].value_counts().reindex(SPLITS, fill_value=0)
        tab["nhom_1:2"] = pp[pp.n_be_in_group == 2]["split"].value_counts().reindex(SPLITS, fill_value=0)
        print(f"\n-- Set {name}: {len(pp)} P + {len(bb)} BE = {len(s)} --")
        print(tab.to_string())
        for sp in SPLITS:
            rep.append((name, sp, "", "p", int((pp.split == sp).sum())))
            rep.append((name, sp, "", "be", int((bb.split == sp).sum())))
            rep.append((name, sp, "", "groups_2be", int(((pp.split == sp) & (pp.n_be_in_group == 2)).sum())))
            for b in AGE_LABELS:
                rep.append((name, sp, b, "p", int(((pp.split == sp) & (pp.age_bucket == b)).sum())))
                rep.append((name, sp, b, "be", int(((bb.split == sp) & (bb.age_bucket == b)).sum())))
    rep.append(("check", "", "", "validation_errors", "; ".join(errors) if errors else "none"))
    r = ROOT / a.report
    r.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rep, columns=["set", "split", "age_bucket", "metric", "value"]).to_csv(r, index=False)
    print(f"\n-> {out}\\samples_A/B/C.csv | {r}")
    if errors:
        print("[FAIL] " + "; ".join(errors))
        return 2
    print("[OK] all validation checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())