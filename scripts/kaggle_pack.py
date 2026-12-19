#!/usr/bin/env python3
"""
Dong goi code + du lieu de chay ma tran thuc nghiem RQ1-RQ3 (180 lan) tren Kaggle.

Danh sach file du lieu KHONG liet ke thu cong: lay tu scripts/run_experiments.matrix_input_files
(= src.fusion.train_fusion.fusion_input_paths cho tung nhom (bo, file chia) - cung duong dan voi FusionRunner -
va cac file build_sample_meta doc), cong samples_<X>.csv. Sau do (mac dinh) DOI CHIEU bang cach nap that
FusionRunner cho tung nhom + build_sample_meta, ghi lai moi file duoc mo duoi data/ (audit hook "open");
file nao duoc mo ma khong co trong danh sach -> bao loi.

Dau ra (dist/ da nam trong .gitignore):
  dist/kaggle_code.zip     src/, scripts/, requirements.txt, docs/KE_HOACH_BANG_KET_QUA_RQ1_RQ3.md
                           (khong .env, .venv*, data/, reports/, claude_output/, .claude/, __pycache__)
  dist/kaggle_data.zip     chi cac file tren, giu cau truc data/...
  dist/manifest_kaggle.csv zip, nhom, duong dan, so byte, SHA-256 tung file

Chay: python scripts/kaggle_pack.py [--no-verify-open]
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from collections import OrderedDict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_experiments as rx  # noqa: E402
from src.analysis.experiment_plan import build_matrix, build_sample_meta  # noqa: E402
from src.benchmark.dataset_loader import BenchmarkPaths  # noqa: E402

CODE_ITEMS = ["src", "scripts", "requirements.txt", "docs/KE_HOACH_BANG_KET_QUA_RQ1_RQ3.md"]
EXCLUDE_PARTS = {"__pycache__", ".venv", ".claude", "claude_output", "data", "reports", ".pytest_cache", ".git"}
FORBIDDEN_DATA = ("data/raw/", "data/cache/")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _excluded(rel: Path) -> bool:
    if any(part in EXCLUDE_PARTS or part.startswith(".venv") for part in rel.parts):
        return True
    name = rel.name
    return name == ".env" or name.startswith(".env.") or name.endswith((".pyc", ".pyo"))


def code_files() -> list[Path]:
    out = []
    for item in CODE_ITEMS:
        p = ROOT / item
        if p.is_file():
            out.append(p)
        else:
            out += sorted(f for f in p.rglob("*") if f.is_file() and not _excluded(f.relative_to(ROOT)))
    return out


def matrix_args(data_root: Path) -> argparse.Namespace:
    """Tham so giong run_experiments mac dinh (giao thuc ke hoach) de lay duong dan dau vao."""
    return argparse.Namespace(data_root=data_root, report_root=ROOT / "reports", out_root=ROOT / "data/processed",
                              max_epochs=200, patience=20, fixed_epochs=0, device="cpu")


def data_files(data_root: Path) -> "OrderedDict[Path, str]":
    runs = build_matrix()
    groups = rx.group_runs(runs)
    files = rx.matrix_input_files(groups, matrix_args(data_root))
    for s in sorted({r.set for r in runs}):                      # mau co nhan (yeu cau dong goi; dung cho audit)
        files.setdefault(BenchmarkPaths(root=data_root).samples_file(s).resolve(), "mau")
    return files


def verify_opened(data_root: Path, declared: set) -> tuple[set, set]:
    """Nap that FusionRunner cho moi nhom + build_sample_meta; ghi moi file duoi data/ duoc mo qua open()."""
    from src.fusion import train_fusion as tf  # noqa: E402

    data_dir = (data_root / "data").resolve()
    opened: set = set()

    def hook(event, args):
        if event == "open" and args and isinstance(args[0], (str, bytes, Path)):
            try:
                p = Path(args[0] if not isinstance(args[0], bytes) else args[0].decode()).resolve()
            except Exception:  # noqa: BLE001
                return
            if p.is_relative_to(data_dir) and p.is_file():
                opened.add(p)

    sys.addaudithook(hook)
    a = matrix_args(data_root)
    for (s, cut), rs in rx.group_runs(build_matrix()).items():
        tf.FusionRunner(tf.parse_args(rx.group_argv(s, cut, rs, a)), log=lambda *_: None)
    for s in ("A", "B", "C"):
        build_sample_meta(s, data_root)
    return opened - declared, declared - opened


def main(argv=None) -> int:
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=str(ROOT))
    ap.add_argument("--dist", default=str(ROOT / "dist"))
    ap.add_argument("--no-verify-open", action="store_true", help="bo buoc nap that de doi chieu file duoc mo")
    a = ap.parse_args(argv)
    data_root = Path(a.data_root).resolve()
    dist = Path(a.dist)
    dist.mkdir(parents=True, exist_ok=True)

    files = data_files(data_root)
    miss = [p for p in files if not p.exists()]
    if miss:
        raise FileNotFoundError(f"thieu file du lieu: {[m.as_posix() for m in miss]}")
    for p in files:
        rel = p.relative_to(data_root).as_posix()
        if not rel.startswith("data/") or rel.startswith(FORBIDDEN_DATA):
            raise ValueError(f"file ngoai pham vi dong goi: {rel}")

    if not a.no_verify_open:
        extra, unseen = verify_opened(data_root, set(files))
        if extra:
            raise RuntimeError("FusionRunner mo file khong co trong danh sach: "
                               + ", ".join(p.relative_to(data_root).as_posix() for p in sorted(extra)))
        print(f"[doi chieu] nap that 9 nhom + sample_meta: khong mo file nao ngoai danh sach "
              f"({len(unseen)} file trong goi nhung runner khong mo, vd dong goi theo yeu cau: "
              + ", ".join(sorted({p.name for p in unseen})) + ")")

    rows = []
    code = code_files()
    with zipfile.ZipFile(dist / "kaggle_code.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in code:
            rel = p.relative_to(ROOT).as_posix()
            z.write(p, rel)
            rows.append({"zip": "kaggle_code.zip", "group": "code/" + rel.split("/")[0], "path": rel,
                         "bytes": p.stat().st_size, "sha256": sha256(p)})
    with zipfile.ZipFile(dist / "kaggle_data.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p, grp in files.items():
            rel = p.relative_to(data_root).as_posix()
            z.write(p, rel)
            rows.append({"zip": "kaggle_data.zip", "group": grp, "path": rel, "bytes": p.stat().st_size,
                         "sha256": sha256(p)})
    man = pd.DataFrame(rows)
    man.to_csv(dist / "manifest_kaggle.csv", index=False)

    mb = lambda b: f"{b / 2**20:.2f} MB"  # noqa: E731
    d = man[man["zip"] == "kaggle_data.zip"]
    print(f"\n=== kaggle_data.zip: {len(d)} file")
    for _, r in d.iterrows():
        print(f"  [{r['group']:9s}] {r['path']}  ({mb(r['bytes'])})")
    print("\nDung luong theo nhom (truoc nen):")
    for grp, g in man.groupby(["zip", "group"]):
        print(f"  {grp[0]:16s} {grp[1]:14s} {len(g):4d} file  {mb(g['bytes'].sum())}")
    for zname in ("kaggle_code.zip", "kaggle_data.zip"):
        raw = man.loc[man["zip"] == zname, "bytes"].sum()
        print(f"{zname}: {mb((dist / zname).stat().st_size)} (truoc nen {mb(raw)})")
    print(f"Manifest: {(dist / 'manifest_kaggle.csv').as_posix()} ({len(man)} file)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
