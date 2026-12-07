#!/usr/bin/env python3
"""
V04 - Bang ket qua RQ1 / RQ2 cho View 2 tu cac file V02 (khong can torch).

Dau vao : reports/view2/v02_<tag>_<X>.csv          (chia theo thoi gian)
          reports/view2/v02_<tag>_<X>_random.csv   (chia ngau nhien theo nhom, --split random)
Dau ra  : reports/view2/rq/                      (gom toan bo ket qua RQ cua View 2 vao mot cho)
            rq1/rq1_temporal_vs_random_<tag>.csv   temporal vs random, ghep cap theo (bo, c, loss, seed)
                                                   delta = temporal - random (am: chia ngau nhien danh gia cao hon)
            rq1/months_<tag>_<X>.csv               chi so test theo tung thang t* (sao chep tu V02)
            rq2/rq2_pn_vs_nnpu_<tag>.csv           nnPU - PN, ghep cap theo (bo, split, c, seed); so seed nnPU thang
            rq2/summary_<tag>_<X>[_random].csv     bang tong hop V02 (sao chep)
            README.md                              muc luc cac file va cach doc
Ghi chu : moi cap chi co n = so seed (mac dinh 3) -> bao cao trung binh +- do lech chuan va so lan thang,
          khong ket luan co y nghia thong ke.
Chay    : python -m scripts.run --name view2_rq_tables --outputs reports/view2/rq/README.md
              -- src.view2_sequence.v04_rq_tables
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
METRICS = ["pr_auc", "roc_auc", "macro_f1", "f1_p", "ece", "brier"]
LOWER_BETTER = {"ece", "brier"}


def load(rep: Path, tag: str) -> pd.DataFrame:
    parts = []
    for s in "ABC":
        for suf, mode in (("", "temporal"), ("_random", "random")):
            f = rep / f"v02_{tag}_{s}{suf}.csv"
            if f.exists():
                parts.append(pd.read_csv(f).assign(split_mode=mode))
    if not parts:
        raise SystemExit(f"khong thay reports/view2/v02_{tag}_*.csv")
    return pd.concat(parts, ignore_index=True)


def fmt(x: pd.Series) -> str:
    return f"{x.mean():.3f} ± {x.std(ddof=1):.3f}" if len(x) > 1 else f"{x.mean():.3f}"


def rq1(R: pd.DataFrame) -> pd.DataFrame:
    key = ["set", "c", "loss", "seed"]
    T = R[R.split_mode == "temporal"].set_index(key)[METRICS]
    Q = R[R.split_mode == "random"].set_index(key)[METRICS]
    J = T.join(Q, lsuffix="_temporal", rsuffix="_random", how="inner").reset_index()
    if J.empty:
        return J
    rows = []
    for (s, c, l), x in J.groupby(["set", "c", "loss"]):
        r = {"set": s, "c": c, "loss": l, "n_seeds": len(x)}
        for m in ["pr_auc", "roc_auc", "macro_f1", "f1_p"]:
            d = x[f"{m}_temporal"] - x[f"{m}_random"]
            r[f"{m}_temporal"] = fmt(x[f"{m}_temporal"]); r[f"{m}_random"] = fmt(x[f"{m}_random"])
            r[f"{m}_delta"] = round(d.mean(), 4); r[f"{m}_random_higher"] = f"{int((d < 0).sum())}/{len(d)}"
        rows.append(r)
    return pd.DataFrame(rows).sort_values(["set", "c", "loss"], ascending=[True, False, False])


def rq2(R: pd.DataFrame) -> pd.DataFrame:
    key = ["set", "split_mode", "c", "seed"]
    A = R[R.loss == "pn"].set_index(key)[METRICS]
    B = R[R.loss == "nnpu"].set_index(key)[METRICS]
    J = A.join(B, lsuffix="_pn", rsuffix="_nnpu", how="inner").reset_index()
    rows = []
    for (s, sp, c), x in J.groupby(["set", "split_mode", "c"]):
        r = {"set": s, "split_mode": sp, "c": c, "n_seeds": len(x)}
        for m in METRICS:
            d = x[f"{m}_nnpu"] - x[f"{m}_pn"]
            better = (d < 0) if m in LOWER_BETTER else (d > 0)    # ECE, Brier: thap hon la tot hon
            r[f"{m}_pn"] = fmt(x[f"{m}_pn"]); r[f"{m}_nnpu"] = fmt(x[f"{m}_nnpu"])
            r[f"{m}_diff"] = round(d.mean(), 4); r[f"{m}_nnpu_wins"] = f"{int(better.sum())}/{len(d)}"
        rows.append(r)
    return pd.DataFrame(rows).sort_values(["split_mode", "set", "c"], ascending=[False, True, False])


def write_readme(out: Path, tag: str, files: list[str]):
    lines = [f"# Ket qua RQ1 / RQ2 - View 2 ({tag})", "",
             "Sinh tu dong boi `python -m src.view2_sequence.v04_rq_tables`. Khong sua tay.", "",
             "| File | Noi dung |", "|---|---|"]
    desc = {"rq1_temporal": "RQ1: chia theo thoi gian vs ngau nhien; delta = temporal - random (am: random danh gia cao hon)",
            "months_": "RQ1: PR-AUC / ROC-AUC tren test theo tung thang t*",
            "rq2_pn": "RQ2: nnPU - PN ghep cap theo seed; nnpu_wins = so seed nnPU tot hon (ECE, Brier: thap hon la tot)",
            "summary_": "Bang tong hop V02 (mean +- std qua seed)"}
    for f in files:
        d = next((v for k, v in desc.items() if Path(f).name.startswith(k)), "")
        lines.append(f"| `{f}` | {d} |")
    lines += ["", "Moi cap so sanh chi co n = so seed: bao cao xu huong, khong ket luan y nghia thong ke."]
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="extended_dup1")
    ap.add_argument("--report-dir", default=str(ROOT / "reports/view2"))
    ap.add_argument("--out-dir", default=None, help="mac dinh <report-dir>/rq")
    a = ap.parse_args(argv)
    rep = Path(a.report_dir)
    out = Path(a.out_dir) if a.out_dir else rep / "rq"
    (out / "rq1").mkdir(parents=True, exist_ok=True); (out / "rq2").mkdir(parents=True, exist_ok=True)
    R = load(rep, a.tag)
    t1, t2 = rq1(R), rq2(R)
    f1 = out / "rq1" / f"rq1_temporal_vs_random_{a.tag}.csv"
    f2 = out / "rq2" / f"rq2_pn_vs_nnpu_{a.tag}.csv"
    t1.to_csv(f1, index=False)
    t2.to_csv(f2, index=False)
    copied = []
    for s in "ABC":
        for src, dst in ((rep / f"v02_{a.tag}_{s}_months.csv", out / "rq1" / f"months_{a.tag}_{s}.csv"),
                         (rep / f"v02_{a.tag}_{s}_summary.csv", out / "rq2" / f"summary_{a.tag}_{s}.csv"),
                         (rep / f"v02_{a.tag}_{s}_random_summary.csv", out / "rq2" / f"summary_{a.tag}_{s}_random.csv")):
            if src.exists():
                dst.write_bytes(src.read_bytes()); copied.append(dst.relative_to(out).as_posix())
    write_readme(out, a.tag, [f1.relative_to(out).as_posix(), f2.relative_to(out).as_posix()] + copied)
    pd.set_option("display.width", 200)
    for m in ["pr_auc", "macro_f1"]:
        print(f"== RQ1: temporal vs random ({m}; delta = temporal - random)")
        if len(t1):
            print(t1[["set", "c", "loss", f"{m}_temporal", f"{m}_random", f"{m}_delta", f"{m}_random_higher"]].to_string(index=False))
        else:
            print("  (chua co file *_random.csv - chay V02 voi --split random)")
        print()
    for m in ["pr_auc", "macro_f1", "ece"]:
        print(f"== RQ2: nnPU - PN ({m})")
        print(t2[["set", "split_mode", "c", f"{m}_pn", f"{m}_nnpu", f"{m}_diff", f"{m}_nnpu_wins"]].to_string(index=False))
        print()
    print(f"\n-> {out}  (xem {out / 'README.md'})")


if __name__ == "__main__":
    main()
