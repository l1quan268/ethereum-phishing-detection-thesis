"""
Audit CHI DOC: khi PN tham chieu doi sang 'count' (khong trong so) va 'balanced' la do nhay, run cu nao van dung?

Ly do dung duoc: moi to hop trong luoi duoc huan luyen DOC LAP va TAT DINH (seed dat lai o dau moi to hop),
nen chon tren luoi da loc (chi pos_weight 1 / chi balanced) == lay argmax tren cac dong tuong ung cua
hparam_search.csv da luu, cung quy tac (duyet theo grid_index, chi thay khi > best + 1e-12).
  - reuse_<policy> = True : to hop duoc chon cu cung la to hop se duoc chon o luoi da loc
                            -> ket qua cu TRUNG voi ket qua chay lai (dung de doi chieu tat dinh sau khi chay lai).
  - reuse_<policy> = False: phai huan luyen lai run do theo luoi da loc.
Khong copy, khong tron ket qua cu vao thu muc moi: thu muc moi van chay day du; bang nay de du toan va kiem tra.

Chay:  python -m src.view1_account.pn_reference_audit --sources mlp baselines
Dau ra: reports/view1/protocol_sync/pn_reference_reuse.csv, pn_reference_reuse_summary.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.view1_account import protocol as PC  # noqa: E402

REPORT_DIR = "reports/view1/protocol_sync"
SOURCES = {"mlp": "reports/view1/mlp/hparam_search.csv", "baselines": "reports/view1/baselines/hparam_search.csv"}
KEYS = ["source", "model", "protocol", "set", "config", "regime", "label_rate"]


def select(g: pd.DataFrame):
    """Cung quy tac chon nhu train_mlp / train_baselines."""
    best = None
    for _, r in g.sort_values("grid_index").iterrows():
        if best is None or r.val_pr_auc > best.val_pr_auc + 1e-12:
            best = r
    return best


def audit(search: pd.DataFrame, source: str) -> pd.DataFrame:
    rows = []
    for rid, g in search.groupby("run_id", sort=False):
        p = rid.split("|")
        model = p[3]
        kinds = g.params.map(lambda s: PC.weight_kind(model, json.loads(s)))
        a = select(g)
        row = {"source": source, "run_id": rid, "protocol": p[0], "set": p[1], "config": p[2], "model": model,
               "regime": p[4], "label_rate": float(p[5][1:]), "seed": int(p[6][1:]),
               "selected_grid_index": int(a.grid_index), "selected_weight": kinds.loc[a.name],
               "selected_val_pr_auc": float(a.val_pr_auc)}
        for pol in (PC.PN_REFERENCE, PC.PN_SENSITIVITY):
            sub = g[kinds == pol]
            if sub.empty:
                row.update({f"{pol}_grid_index": None, f"reuse_{pol}": False, f"{pol}_val_pr_auc": None,
                            f"{pol}_params": None})
                continue
            b = select(sub)
            row.update({f"{pol}_grid_index": int(b.grid_index), f"{pol}_params": b.params,
                        f"{pol}_val_pr_auc": float(b.val_pr_auc), f"reuse_{pol}": bool(b.grid_index == a.grid_index)})
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None, root: Path = ROOT) -> int:
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", nargs="+", default=list(SOURCES), choices=list(SOURCES))
    ap.add_argument("--report-dir", default=REPORT_DIR)
    a = ap.parse_args(argv)
    root = Path(root)
    parts = []
    for s in a.sources:
        f = root / SOURCES[s]
        if not f.exists():
            print(f"[WARN] chua co {f.as_posix()} -> NOT RUN cho nguon {s}")
            continue
        parts.append(audit(pd.read_csv(f), s))
    if not parts:
        print("[CRITICAL] khong co nguon nao de audit")
        return 2
    R = pd.concat(parts, ignore_index=True)
    S = (R.groupby(KEYS, dropna=False)
          .agg(n_runs=("run_id", "count"), reuse_count=(f"reuse_{PC.PN_REFERENCE}", "sum"),
               reuse_balanced=(f"reuse_{PC.PN_SENSITIVITY}", "sum"),
               selected_balanced=("selected_weight", lambda x: int((x == PC.PN_SENSITIVITY).sum())))
          .reset_index())
    rep = root / a.report_dir
    rep.mkdir(parents=True, exist_ok=True)
    R.to_csv(rep / "pn_reference_reuse.csv", index=False)
    S.to_csv(rep / "pn_reference_reuse_summary.csv", index=False)
    tot = R.groupby(["source", "model"]).agg(n=("run_id", "count"), reuse_count=(f"reuse_{PC.PN_REFERENCE}", "sum"),
                                             reuse_balanced=(f"reuse_{PC.PN_SENSITIVITY}", "sum"))
    print(tot.to_string())
    print(f"-> {(rep / 'pn_reference_reuse.csv').as_posix()} (chi doc, khong sua ket qua cu)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
