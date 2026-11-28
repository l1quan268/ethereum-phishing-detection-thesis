"""Build the DaaS P x Real-CATS BE candidate cohort (shared by View 1/2/3).

Matches each DaaS positive (P) with 2 Real-CATS benign references (BE) that
started activity before the P's t* and fall in the same wallet-age bucket at t*.

Setting A:   t* = evidence_ts + 1 day
Window:      t* < 2024-08-01 (Real-CATS BE first activity ends 2024-08-05)
Splits:      train t* < 2024-01-01 <= val < 2024-04-01 <= test < 2024-08-01
Age buckets: (-1,1], (1,7], (7,30], (30,inf) days at t*
Matching:    test -> val -> train; inside a split, P shuffled (seed 0) then
             sorted by age (youngest first); each P takes the first 2 unused BE
             (ordered by first activity time) whose age at t* is in the same
             bucket. A BE is never reused. A P that finds < 2 BE is dropped,
             and the BE it took stay consumed (same as the original analysis).

Only past information is used: P first_seen_ts / evidence_ts and BE first_time.
BE last_time, lifetime and all aggregate columns are NOT read.

No network, no API, no model. Does not modify any input file.

Outputs
  data/interim/benchmark_daas/samples.csv
  reports/benchmark_daas/matching_report.csv
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DAY = 86_400
DELTA_A = DAY  # Setting A
SEED = 0
K = 2  # BE per P

AGE_LABELS = ["<1d", "1-7d", "7-30d", ">=30d"]
AGE_EDGES = [-1, 1, 7, 30, 1e9]
AGE_LO = {"<1d": 0, "1-7d": 1, "7-30d": 7, ">=30d": 30}
AGE_HI = {"<1d": 1, "1-7d": 7, "7-30d": 30, ">=30d": 1e6}

SPLITS = ["train", "val", "test"]
MATCH_ORDER = ["test", "val", "train"]


def ts(s: str) -> int:
    return int(pd.Timestamp(s, tz="UTC").timestamp())


T_VAL = ts("2024-01-01")
T_TEST = ts("2024-04-01")
T_END = ts("2024-08-01")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def to_epoch(s: pd.Series) -> pd.Series:
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    return (s - epoch).dt.total_seconds().astype("int64")


def load_p(path: Path, rep: list) -> pd.DataFrame:
    p = pd.read_csv(path)
    p["address"] = p["address"].astype(str).str.lower()
    rep.append(("input", "", "", "", "p_rows", len(p)))
    p["t_star_ts"] = (p["evidence_ts"] + DELTA_A).astype("int64")
    p["age_days"] = (p["t_star_ts"] - p["first_seen_ts"]) / DAY
    p = p[p["t_star_ts"] < T_END].copy()
    rep.append(("input", "", "", "", "p_in_window", len(p)))
    p["split"] = np.where(p["t_star_ts"] < T_VAL, "train",
                          np.where(p["t_star_ts"] < T_TEST, "val", "test"))
    p["age_bucket"] = pd.cut(p["age_days"], AGE_EDGES, labels=AGE_LABELS).astype(str)
    return p


def load_be(be_path: Path, hf_path: Path, p_all: set, rep: list) -> pd.DataFrame:
    be = pd.read_csv(be_path, sep="\t", low_memory=False, usecols=["address", "first_time"])
    be["address"] = be["address"].astype(str).str.lower()
    rep.append(("input", "", "", "", "be_rows", len(be)))
    be["ft"] = pd.to_datetime(be["first_time"], format="%Y/%m/%d %H:%M", utc=True, errors="coerce")
    be = be[be["ft"].notna()]
    rep.append(("input", "", "", "", "be_valid_first_time", len(be)))

    hf = pd.read_csv(hf_path, usecols=["address", "is_scam"])
    scam = set(hf.loc[hf["is_scam"] == 1, "address"].astype(str).str.lower())
    rep.append(("input", "", "", "", "hf_scam_addresses", len(scam)))

    in_p = be["address"].isin(p_all)
    in_scam = be["address"].isin(scam)
    rep.append(("filter", "", "", "", "be_dropped_overlap_p", int(in_p.sum())))
    rep.append(("filter", "", "", "", "be_dropped_hf_scam", int((in_scam & ~in_p).sum())))
    be = be[~in_p & ~in_scam]
    n0 = len(be)
    be = be.drop_duplicates("address", keep="first")
    rep.append(("filter", "", "", "", "be_dropped_duplicate", n0 - len(be)))
    rep.append(("filter", "", "", "", "be_usable", len(be)))

    be = be.copy()
    be["first_ts"] = to_epoch(be["ft"])
    # deterministic order: first activity time, ties by original file order
    be = be.sort_values("first_ts", kind="mergesort")
    return be


def match(p: pd.DataFrame, be: pd.DataFrame, rep: list):
    arr = be["first_ts"].to_numpy()
    ids = be.index.to_numpy()
    used: set = set()
    pairs = []  # (p_index, [be_index, ...])
    partial_be = 0
    for sp in MATCH_ORDER:
        q = p[p["split"] == sp].sample(frac=1, random_state=SEED)
        q = q.sort_values("age_days", kind="mergesort")
        for i, t, b in zip(q.index, q["t_star_ts"], q["age_bucket"]):
            a = np.searchsorted(arr, t - AGE_HI[b] * DAY)  # BE age at t* <= hi
            z = np.searchsorted(arr, t - AGE_LO[b] * DAY)  # BE age at t* > lo (start < t*)
            chosen = []
            for j in ids[a:z]:
                if j not in used:
                    chosen.append(j)
                    if len(chosen) == K:
                        break
            used.update(chosen)
            if len(chosen) == K:
                pairs.append((i, chosen))
            else:
                partial_be += len(chosen)
    rep.append(("matching", "", "", "", "be_consumed_by_unmatched_p", partial_be))
    rep.append(("matching", "", "", "", "be_consumed_total", len(used)))
    return pairs


def build_samples(p: pd.DataFrame, be: pd.DataFrame, pairs) -> pd.DataFrame:
    rows = []
    for gid, (i, bes) in enumerate(pairs):
        pr = p.loc[i]
        group = f"G{gid:05d}"
        rows.append(dict(sample_id=f"{group}_P", group_id=group, address=pr["address"],
                         source="daas", label_ref="P", y_true=1, split=pr["split"],
                         t_star_ts=int(pr["t_star_ts"]), first_activity_ts=int(pr["first_seen_ts"]),
                         age_days_at_tstar=float(pr["age_days"]), age_bucket=pr["age_bucket"]))
        for n, j in enumerate(bes, 1):
            br = be.loc[j]
            age = (int(pr["t_star_ts"]) - int(br["first_ts"])) / DAY
            rows.append(dict(sample_id=f"{group}_BE{n}", group_id=group, address=br["address"],
                             source="real_cats", label_ref="BE", y_true=0, split=pr["split"],
                             t_star_ts=int(pr["t_star_ts"]), first_activity_ts=int(br["first_ts"]),
                             age_days_at_tstar=age, age_bucket=pr["age_bucket"]))
    s = pd.DataFrame(rows)
    s["t_star_utc"] = pd.to_datetime(s["t_star_ts"], unit="s", utc=True).dt.strftime("%Y-%m-%d %H:%M:%S")
    s["t_star_month"] = pd.to_datetime(s["t_star_ts"], unit="s", utc=True).dt.strftime("%Y-%m")
    s["age_bucket_be_check"] = pd.cut(s["age_days_at_tstar"], AGE_EDGES, labels=AGE_LABELS).astype(str)
    return s


def validate(s: pd.DataFrame, p_all: set, scam_free: bool) -> list:
    errors = []
    if s["address"].duplicated().any():
        errors.append("duplicate address in samples")
    if s["sample_id"].duplicated().any():
        errors.append("duplicate sample_id")
    be = s[s["label_ref"] == "BE"]
    if be["address"].isin(p_all).any():
        errors.append("BE overlaps DaaS P")
    if (be["first_activity_ts"] >= be["t_star_ts"]).any():
        errors.append("BE starts at/after t* (future)")
    if (s["age_bucket"] != s["age_bucket_be_check"]).any():
        errors.append("age bucket mismatch")
    g = s.groupby("group_id")["label_ref"].agg(lambda x: (x == "P").sum() * 10 + (x == "BE").sum())
    if not (g == 10 + K).all():
        errors.append("group is not 1 P + K BE")
    if s.groupby("group_id")["split"].nunique().max() > 1:
        errors.append("group spans several splits")
    bad = ((s["split"] == "train") & (s["t_star_ts"] >= T_VAL)) | \
          ((s["split"] == "val") & ((s["t_star_ts"] < T_VAL) | (s["t_star_ts"] >= T_TEST))) | \
          ((s["split"] == "test") & ((s["t_star_ts"] < T_TEST) | (s["t_star_ts"] >= T_END)))
    if bad.any():
        errors.append("split boundary violated")
    if not scam_free:
        errors.append("BE overlaps HF scam list")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--accounts", default="data/interim/daas_accounts/accounts.csv")
    ap.add_argument("--be", default="data/raw/benign/real_cats/BE.tsv")
    ap.add_argument("--hf", default="data/raw/benign/fraud_by_activity/addr_labels_balanced.csv")
    ap.add_argument("--out-samples", default="data/interim/benchmark_daas/samples.csv")
    ap.add_argument("--out-report", default="reports/benchmark_daas/matching_report.csv")
    args = ap.parse_args()

    acc, be_path, hf_path = (ROOT / args.accounts, ROOT / args.be, ROOT / args.hf)
    out_s, out_r = ROOT / args.out_samples, ROOT / args.out_report
    for f in (acc, be_path, hf_path):
        if not f.exists():
            print(f"[ERROR] missing input: {f}")
            return 1
    for f in (out_s, out_r):
        if f.exists():
            print(f"[INFO] will overwrite own output: {f.relative_to(ROOT)}")

    rep: list = []
    for name, f in (("accounts.csv", acc), ("BE.tsv", be_path), ("addr_labels_balanced.csv", hf_path)):
        rep.append(("input_sha256", "", "", "", name, sha256(f)))

    p_full = pd.read_csv(acc, usecols=["address"])
    p_all = set(p_full["address"].astype(str).str.lower())
    p = load_p(acc, rep)
    be = load_be(be_path, hf_path, p_all, rep)

    for sp in SPLITS:
        for b in AGE_LABELS:
            n = int(((p["split"] == sp) & (p["age_bucket"] == b)).sum())
            rep.append(("p_before_match", sp, "", b, "p", n))

    pairs = match(p, be, rep)
    s = build_samples(p, be, pairs)

    hf = pd.read_csv(hf_path, usecols=["address", "is_scam"])
    scam = set(hf.loc[hf["is_scam"] == 1, "address"].astype(str).str.lower())
    scam_free = not s.loc[s["label_ref"] == "BE", "address"].isin(scam).any()
    errors = validate(s, p_all, scam_free)

    # report: by split, split x age, split x month
    pp = s[s["label_ref"] == "P"]
    bb = s[s["label_ref"] == "BE"]
    for sp in SPLITS:
        n_in = int((p["split"] == sp).sum())
        n_m = int((pp["split"] == sp).sum())
        rep.append(("by_split", sp, "", "", "p_candidates", n_in))
        rep.append(("by_split", sp, "", "", "p_matched", n_m))
        rep.append(("by_split", sp, "", "", "be_matched", int((bb["split"] == sp).sum())))
        rep.append(("by_split", sp, "", "", "match_rate", round(n_m / n_in, 4) if n_in else 0))
        for b in AGE_LABELS:
            rep.append(("by_split_age", sp, "", b, "p_matched", int(((pp["split"] == sp) & (pp["age_bucket"] == b)).sum())))
    p_month = pd.to_datetime(p["t_star_ts"], unit="s", utc=True).dt.strftime("%Y-%m")
    for m in sorted(p_month.unique()):
        sp = p.loc[p_month == m, "split"].iloc[0]
        rep.append(("by_month", sp, m, "", "p_candidates", int((p_month == m).sum())))
        rep.append(("by_month", sp, m, "", "p_matched", int((pp["t_star_month"] == m).sum())))
        rep.append(("by_month", sp, m, "", "be_matched", int((bb["t_star_month"] == m).sum())))
    rep.append(("total", "", "", "", "p_matched", len(pp)))
    rep.append(("total", "", "", "", "be_matched", len(bb)))
    rep.append(("total", "", "", "", "accounts", len(s)))
    rep.append(("check", "", "", "", "be_start_within_60s_of_tstar",
                int(((bb["t_star_ts"] - bb["first_activity_ts"]) < 60).sum())))
    rep.append(("check", "", "", "", "validation_errors", "; ".join(errors) if errors else "none"))

    out_s.parent.mkdir(parents=True, exist_ok=True)
    out_r.parent.mkdir(parents=True, exist_ok=True)
    cols = ["sample_id", "group_id", "address", "source", "label_ref", "y_true", "split",
            "t_star_ts", "t_star_utc", "t_star_month", "first_activity_ts",
            "age_days_at_tstar", "age_bucket"]
    s[cols].to_csv(out_s, index=False)
    pd.DataFrame(rep, columns=["section", "split", "month", "age_bucket", "metric", "value"]).to_csv(out_r, index=False)

    # console summary (no addresses printed)
    print("== Inputs / filters ==")
    for r in rep:
        if r[0] in ("input", "filter", "matching"):
            print(f"  {r[4]:<32} {r[5]}")
    print("== Matched (P / BE) by split ==")
    tab = pd.crosstab(pp["split"], pp["age_bucket"]).reindex(index=SPLITS, columns=AGE_LABELS, fill_value=0)
    tab["P"] = tab.sum(axis=1)
    tab["BE"] = bb["split"].value_counts().reindex(SPLITS, fill_value=0)
    print(tab.to_string())
    print(f"== Total: {len(pp)} P + {len(bb)} BE = {len(s)} accounts ==")
    print(f"samples -> {out_s.relative_to(ROOT)}")
    print(f"report  -> {out_r.relative_to(ROOT)}")
    if errors:
        print("[FAIL] " + "; ".join(errors))
        return 2
    print("[OK] all validation checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())