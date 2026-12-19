#!/usr/bin/env python3
"""
Chay ma tran thuc nghiem RQ1-RQ3 (180 lan, docs/KE_HOACH_BANG_KET_QUA_RQ1_RQ3.md) qua src/fusion/train_fusion.py.

- Moi lan chay = (bo, cua so/cutoff, to hop, loss, c, seed); to hop 1/2/3 la goc nhin don le trong CUNG khung Fusion.
- Giao thuc co dinh: PN-count, prior formula, batch nnPU phan tang, toi da 200 epoch / patience 20,
  View 1 no_age_rec, View 3 B_k64 (bo dac trung truncated).
- Tiep tuc khi bi ngat: truoc moi lan chay doc file ket qua <report-root>/fusion/fusion_<X>_<cutoff>.csv,
  khoa da co -> bo qua. Ket qua ghi ngay sau moi lan chay.
- Goi train_fusion qua ham Python (FusionRunner), nhom cac lan chay cung (bo, file chia) de nap du lieu 1 lan.
- Log: <report-root>/results/run_log.csv (khoa, trang thai ok/loi/bo qua, thoi gian, thong bao loi).
- Bang thong tin mau: <report-root>/results/sample_meta_<X>.csv.

Thu muc:
  --data-root   thu muc chua data/ HOAC chinh thu muc data/ (mac dinh repo; Kaggle: /kaggle/working/data)
  --report-root ket qua: <report-root>/fusion/*.csv, <report-root>/results/... (mac dinh reports)
  --out-root    du doan: <out-root>/fusion/set_<X>/<cutoff>/preds/*.parquet (mac dinh data/processed)

Vi du:
  python scripts/run_experiments.py --part all --dry-run
  python scripts/run_experiments.py --part rq1 --sets A --combos 1,2,12 --dry-run   # loc to hop
  python scripts/run_experiments.py --part rq1 --sets A --device cuda --report-root /kaggle/working/reports --out-root /kaggle/working/out
  python scripts/run_experiments.py --part all --sets A --max-runs 6 --report-root reports/_smoke --out-root reports/_smoke --device cpu --fixed-epochs 2
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from dataclasses import replace
from collections import Counter, OrderedDict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.experiment_plan import (  # noqa: E402
    COMBOS_ALL,
    CUTOFF_ORDER,
    FEATURE_CONFIG,
    NNPU_BATCHING,
    PN_WEIGHT,
    PRIOR_MODE,
    RUN_COMBO_ORDER,
    RUN_KEY,
    V3_TAG,
    PlannedRun,
    build_matrix,
    build_sample_meta,
    frame_keys,
    resolve_data_root,
    sample_meta_inputs,
    split_file_for,
)

LOG_COLUMNS = ["time", "part"] + RUN_KEY + ["status", "seconds", "pr_auc", "best_epoch", "message"]


RESULT_SUFFIX = ""          # "_v3pop" khi --v3-keep-popularity (khop hau to cua FusionRunner)


def result_file(report_root: Path, set_name: str, cutoff: str) -> Path:
    return Path(report_root) / "fusion" / f"fusion_{set_name}_{cutoff}{RESULT_SUFFIX}.csv"


def keys_in_file(path: Path) -> set:
    """Khoa da chay xong. Chi tinh dong do pipeline moi ghi (co preds_file = co file du doan tung mau);
    dong cu (truoc khi dong bo giao thuc / thieu cot) bi chay lai va thay the theo khoa."""
    if not path.exists():
        return set()
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return set()
    if "preds_file" not in df.columns:
        return set()
    return set(frame_keys(df[df["preds_file"].notna() & (df["preds_file"].astype(str) != "")]))


def done_keys(report_root: Path, runs: list[PlannedRun]) -> set:
    out = set()
    for s, cut in {(r.set, r.cutoff) for r in runs}:
        out |= keys_in_file(result_file(report_root, s, cut))
    return out


def group_runs(runs: list[PlannedRun]) -> "OrderedDict[tuple, list[PlannedRun]]":
    """Nhom theo (bo, cutoff); trong nhom: c giam dan, seed, loss (pn truoc), to hop (123 truoc)."""
    cut_rank = {c: i for i, c in enumerate(CUTOFF_ORDER)}
    combo_rank = {c: i for i, c in enumerate(RUN_COMBO_ORDER)}
    groups: OrderedDict = OrderedDict()
    for r in sorted(runs, key=lambda r: (r.set, cut_rank.get(r.cutoff, 99), -r.c, r.seed,
                                         r.loss != "pn", combo_rank[r.combo])):
        groups.setdefault((r.set, r.cutoff), []).append(r)
    return groups


def fusion_argv(set_name: str, cutoff: str, combos: list[str], a: argparse.Namespace) -> list[str]:
    split_mode = "random" if cutoff.startswith("random_seed") else "temporal"
    return [
        "--set", set_name, "--combos", ",".join(combos),
        "--split-file", str(split_file_for(Path(a.data_root), set_name, cutoff)),
        "--split-mode", split_mode, "--cutoff", cutoff,
        "--data-root", str(a.data_root),
        "--feature-setting", FEATURE_CONFIG, "--v3-tag", V3_TAG,
        "--pn-weight", PN_WEIGHT, "--prior-mode", PRIOR_MODE, "--nnpu-batching", NNPU_BATCHING,
        "--max-epochs", str(a.max_epochs), "--patience", str(a.patience), "--fixed-epochs", str(a.fixed_epochs),
        "--device", a.device,
        *(["--v3-keep-popularity"] if getattr(a, "v3_keep_popularity", False) else []),
        "--report-dir", str(Path(a.report_root) / "fusion"),
        "--out-dir", str(Path(a.out_root) / "fusion"),
    ]


def group_argv(set_name: str, cutoff: str, rs: list, a: argparse.Namespace) -> list[str]:
    combos = [c for c in COMBOS_ALL if c in {r.combo for r in rs}]
    return fusion_argv(set_name, cutoff, combos, a)


def matrix_input_files(groups, a: argparse.Namespace) -> "OrderedDict[Path, str]":
    """
    Moi file du lieu ma cac lan chay doc: lay tu fusion_input_paths (cung duong dan voi FusionRunner)
    + file build_sample_meta doc. Gia tri = nhom (dung cho dong goi / bao cao dung luong).
    """
    from src.fusion.train_fusion import fusion_input_paths, parse_args  # noqa: E402
    group_of = {"eval_labels": "nhan", "pu_masks": "nhan", "split_file": "file_chia", "split": "file_chia",
                "v1_features": "view1", "v1_meta": "view1", "v2_sequences": "view2", "v2_index": "view2",
                "v3_graphs": "view3", "v3_npz": "view3", "v3_index": "view3"}
    out: OrderedDict = OrderedDict()
    for (s, cut), rs in groups.items():
        for k, p in fusion_input_paths(parse_args(group_argv(s, cut, rs, a))).items():
            out.setdefault(Path(p).resolve(), group_of[k])
    for s in sorted({s for s, _ in groups}):
        for k, p in sample_meta_inputs(s, a.data_root).items():
            if p is not None:
                out.setdefault(Path(p).resolve(), group_of[k])
    return out


def check_inputs(groups, a: argparse.Namespace) -> list[tuple]:
    """Moi file FusionRunner se doc phai ton tai; chuoi View 2 phai khop file chia. Khong huan luyen."""
    from src.fusion.train_fusion import check_v2_split, fusion_input_paths, parse_args  # noqa: E402
    from src.view2_sequence.v01_build_sequences import load_split_override  # noqa: E402

    out = []
    for (s, cut), rs in groups.items():
        try:
            paths = fusion_input_paths(parse_args(group_argv(s, cut, rs, a)))
            miss = [p.as_posix() for p in paths.values() if not Path(p).exists()]
            if miss:
                raise FileNotFoundError(f"thieu {miss}")
            if "v2_index" in paths:
                ev = pd.read_csv(paths["eval_labels"], dtype={"sample_id": str})[["sample_id"]].drop_duplicates()
                ev["split"] = ev["sample_id"].map(load_split_override(paths["split_file"]))
                check_v2_split(pd.read_csv(paths["v2_index"]), ev, paths["v2_index"].parent)
            v2 = paths.get("v2_index")
            out.append((s, cut, "OK", f"{len(paths)} file" + (f"; V2={v2.parent.parent.name}" if v2 else "")))
        except Exception as e:  # noqa: BLE001
            out.append((s, cut, "LOI", str(e)))
    for s in sorted({s for s, _ in groups}):
        miss = [p.as_posix() for p in sample_meta_inputs(s, a.data_root).values() if p is None or not Path(p).exists()]
        out.append((s, "sample_meta", "OK" if not miss else "LOI", "; ".join(miss)))
    return out


def upgrade_log(path: Path) -> None:
    """Nang header run_log cu (thieu cot moi, vd v3_drop_popularity) len LOG_COLUMNS.

    Dong co so truong bang header cu doc theo header cu; dong co so truong bang
    LOG_COLUMNS (da ghi theo ban moi vao file header cu) doc theo LOG_COLUMNS.
    """
    import csv
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    if not rows or rows[0] == LOG_COLUMNS:
        return
    old_hdr = rows[0]
    recs = []
    for r in rows[1:]:
        if len(r) == len(LOG_COLUMNS):
            recs.append(dict(zip(LOG_COLUMNS, r)))
        else:
            recs.append(dict(zip(old_hdr, r)))
    pd.DataFrame([{k: d.get(k, "") for k in LOG_COLUMNS} for d in recs],
                 columns=LOG_COLUMNS).to_csv(path, index=False)


def append_log(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        upgrade_log(path)
    row = pd.DataFrame([{k: rec.get(k, "") for k in LOG_COLUMNS}])
    row.to_csv(path, mode="a", header=not path.exists(), index=False)


def log_record(r: PlannedRun, status: str, seconds: float = 0.0, row: dict | None = None, msg: str = "") -> dict:
    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "part": r.part, **r.as_row(),
           "status": status, "seconds": round(seconds, 2), "message": msg}
    if row:
        rec["pr_auc"] = row.get("pr_auc", "")
        rec["best_epoch"] = row.get("best_epoch", "")
    return rec


def print_counts(runs: list[PlannedRun]) -> None:
    print(f"Tong so lan chay: {len(runs)}")
    for name, fn in [("RQ", lambda r: r.part.upper()), ("bo", lambda r: r.set), ("to hop", lambda r: r.combo),
                     ("cua so", lambda r: r.window)]:
        cnt = Counter(fn(r) for r in runs)
        order = COMBOS_ALL if name == "to hop" else sorted(cnt)
        print(f"  theo {name}: " + ", ".join(f"{k}={cnt[k]}" for k in order if k in cnt))
    cnt = Counter((r.part.upper(), r.set) for r in runs)
    print("  theo RQ x bo: " + ", ".join(f"{p}/{s}={n}" for (p, s), n in sorted(cnt.items())))


def main(argv=None) -> int:
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", default="all", choices=["rq1", "rq2", "rq3", "all"])
    ap.add_argument("--sets", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C"])
    ap.add_argument("--combos", default=None, help="loc to hop, vd 1,2,12 (mac dinh: tat ca)")
    ap.add_argument("--dry-run", action="store_true", help="chi in danh sach, so lan chay va kiem tra dau vao")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--data-root", default=str(ROOT))
    ap.add_argument("--report-root", default=str(ROOT / "reports"))
    ap.add_argument("--out-root", default=str(ROOT / "data/processed"))
    ap.add_argument("--max-runs", type=int, default=0, help="toi da N lan chay that (khong tinh lan bo qua)")
    ap.add_argument("--max-epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--fixed-epochs", type=int, default=0, help="CHI dung cho smoke test")
    ap.add_argument("--v3-keep-popularity", action="store_true",
                    help="bien the: giu 6 dac trung do pho bien doi tac cua View 3 (mac dinh BO). Chi chay cac to hop "
                         "co View 3; ket qua fusion_<X>_<cutoff>_v3pop.csv, khong vao bang chinh")
    a = ap.parse_args(argv)
    a.data_root = resolve_data_root(a.data_root)
    a.report_root = Path(a.report_root).resolve()
    a.out_root = Path(a.out_root).resolve()

    parts = ("rq1", "rq2", "rq3") if a.part == "all" else (a.part,)
    runs = build_matrix(parts, sets=a.sets)
    n_matrix = len(runs)
    if a.combos:
        keep = {c.strip() for c in a.combos.split(",") if c.strip()}
        bad = keep - set(COMBOS_ALL)
        if bad:
            ap.error(f"to hop khong hop le: {sorted(bad)}")
        runs = [r for r in runs if r.combo in keep]
    if a.v3_keep_popularity:
        global RESULT_SUFFIX
        RESULT_SUFFIX = "_v3pop"
        runs = [replace(r, v3_drop_popularity=False) for r in runs if "3" in r.combo]
        print(f"[bien the _v3pop] giu do pho bien doi tac: {len(runs)} lan chay co View 3")
    groups = group_runs(runs)

    if a.dry_run:
        for i, r in enumerate(sum(groups.values(), []), 1):
            print(f"{i:4d}  {r.part.upper():3s}  {r.set}  {r.cutoff:13s} combo={r.combo:3s} {r.loss:4s} c={r.c:<4g} seed={r.seed}")
        print()
        if a.combos:
            print(f"Loc to hop {a.combos}: {len(runs)} / {n_matrix} lan chay")
        print_counts(runs)
        print(f"\nKiem tra dau vao theo nhom (bo, cutoff) | data-root = {a.data_root.as_posix()}:")
        res = check_inputs(groups, a)
        for s, cut, st, msg in res:
            print(f"  [{st}] {s} {cut:13s} {msg}")
        n_ok = sum(st == "OK" for _, cut, st, _ in res if cut != "sample_meta")
        print(f"  => {n_ok} / {len(groups)} nhom du dau vao")
        done = done_keys(a.report_root, runs)
        print(f"\nDa co ket qua trong {a.report_root.as_posix()}/fusion: {sum(r.key() in done for r in runs)} / {len(runs)}")
        return 0

    from src.fusion import train_fusion as tf  # noqa: E402  (nap torch chi khi chay that)

    log_path = a.report_root / "results" / "run_log.csv"
    (a.report_root / "results").mkdir(parents=True, exist_ok=True)
    for s in sorted({r.set for r in runs}):
        try:
            meta = build_sample_meta(s, a.data_root)
            meta.to_csv(a.report_root / "results" / f"sample_meta_{s}.csv", index=False)
        except Exception as e:  # noqa: BLE001
            print(f"[canh bao] khong tao duoc sample_meta_{s}: {e}")

    n_ok = n_err = n_skip = executed = 0
    t_all = time.time()
    for (s, cut), rs in groups.items():
        res_p = result_file(a.report_root, s, cut)
        pending = []
        for r in rs:
            if r.key() in keys_in_file(res_p):
                n_skip += 1
                append_log(log_path, log_record(r, "skipped", msg="da co ket qua"))
            else:
                pending.append(r)
        if a.max_runs:
            pending = pending[:max(a.max_runs - executed, 0)]
        if not pending:
            continue
        combos = [c for c in COMBOS_ALL if c in {r.combo for r in pending}]
        print(f"\n=== Nhom bo {s} | {cut} | {len(pending)} lan chay | combos {','.join(combos)}")
        try:
            runner = tf.FusionRunner(tf.parse_args(fusion_argv(s, cut, combos, a)))
        except Exception as e:  # noqa: BLE001
            msg = f"{type(e).__name__}: {e}"
            print(f"  [LOI nap du lieu] {msg}")
            for r in pending:
                n_err += 1
                executed += 1
                append_log(log_path, log_record(r, "error", msg=msg))
            continue
        for r in pending:
            if r.key() in keys_in_file(res_p):            # kiem tra lai ngay truoc khi chay
                n_skip += 1
                append_log(log_path, log_record(r, "skipped", msg="da co ket qua"))
                continue
            t0 = time.time()
            try:
                row, preds = runner.run(r.combo, r.c, r.seed, r.loss)
                runner.save(row, preds)
                n_ok += 1
                dt = time.time() - t0
                append_log(log_path, log_record(r, "ok", dt, row))
                print(f"  [ok] {r.part.upper()} combo={r.combo:3s} {r.loss:4s} c={r.c:<4g} seed={r.seed} "
                      f"ep={row['best_epoch']} PR-AUC={row['pr_auc']:.4f} ({dt:.1f}s)")
            except Exception as e:  # noqa: BLE001
                n_err += 1
                dt = time.time() - t0
                msg = f"{type(e).__name__}: {e}"
                append_log(log_path, log_record(r, "error", dt, msg=msg))
                print(f"  [LOI] combo={r.combo} {r.loss} c={r.c} seed={r.seed}: {msg}")
                traceback.print_exc()
            executed += 1
        if a.max_runs and executed >= a.max_runs:
            break

    done = done_keys(a.report_root, runs)
    missing = sum(r.key() not in done for r in runs)
    print(f"\n=== Tong ket ({time.time() - t_all:.0f}s): ok={n_ok}, loi={n_err}, bo qua={n_skip}, "
          f"con thieu {missing} / {len(runs)} lan chay cua ma tran ({a.part}, bo {' '.join(a.sets)})")
    print(f"Log: {log_path.as_posix()}")
    return 0 if n_err == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
