#!/usr/bin/env python3
"""
Chuan bi moi truong Kaggle (GPU T4/P100, Linux) va dong goi ket qua ve may local.

Vi du tren Kaggle Notebook (sau khi clone repo vao /kaggle/working/repo):
  python scripts/kaggle_prepare_env.py setup --input-dir /kaggle/input/eth-phishing-data --out-root /kaggle/working/outputs --install-missing
  python scripts/kaggle_prepare_env.py pack --out-root /kaggle/working/outputs --zip-path /kaggle/working/kaggle_results.zip
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import zipfile
from importlib import metadata
from pathlib import Path

REQUIRED_PACKAGES = [
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("pyarrow", "pyarrow"),
    ("torch", "torch"),
    ("xgboost", "xgboost"),
    ("scikit-learn", "scikit-learn"),
    ("matplotlib", "matplotlib"),
    ("pytest", "pytest"),
]

PROCESSED_SUBDIRS = ("pu_masks", "splits", "view1", "view2", "view3")
VIEW_NAMES = ("view1", "view2", "view3", "fusion")


def _check_gpu() -> dict:
    try:
        import torch
        cuda = bool(torch.cuda.is_available())
        name = torch.cuda.get_device_name(0) if cuda else "cpu"
        return {"torch": torch.__version__, "cuda": cuda, "device": name}
    except Exception as exc:
        return {"torch": None, "cuda": False, "device": f"unavailable ({exc})"}


def _missing_packages() -> list[str]:
    missing = []
    for dist_name, pip_name in REQUIRED_PACKAGES:
        try:
            metadata.version(dist_name)
        except metadata.PackageNotFoundError:
            missing.append(pip_name)
    return missing


def _link_dir(src: Path, dst: Path, force: bool = False, copy_fallback: bool = False) -> str:
    if not src.exists():
        return "skip_missing"
    if dst.is_symlink():
        if dst.resolve() == src.resolve():
            return "exists_same"
        if not force:
            return "skip_exists"
        dst.unlink()
    elif dst.exists():
        if not force:
            return "skip_exists"
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        dst.symlink_to(src.resolve(), target_is_directory=True)
        return "symlink"
    except OSError:
        if not copy_fallback:
            raise
        shutil.copytree(src, dst)
        return "copied"


def _discover_links(input_dir: Path) -> list[tuple[Path, Path]]:
    links: list[tuple[Path, Path]] = []
    proc = input_dir / "processed"
    if proc.is_dir():
        for child in sorted(proc.iterdir()):
            if child.is_dir():
                links.append((child, Path("data/processed") / child.name))
    else:
        for name in PROCESSED_SUBDIRS:
            cand = input_dir / name
            if cand.is_dir():
                links.append((cand, Path("data/processed") / name))

    interim = input_dir / "interim"
    if interim.is_dir():
        for child in sorted(interim.iterdir()):
            if child.is_dir():
                links.append((child, Path("data/interim") / child.name))
    elif (input_dir / "benchmark_daas").is_dir():
        links.append((input_dir / "benchmark_daas", Path("data/interim/benchmark_daas")))
    return links


def cmd_setup(a: argparse.Namespace) -> int:
    repo = Path(a.repo_dir).resolve()
    inp = Path(a.input_dir).resolve()
    out_root = Path(a.out_root).resolve()

    if not inp.exists():
        raise FileNotFoundError(f"Khong thay --input-dir: {inp}")

    gpu = _check_gpu()
    print(f"[ENV] repo={repo} | torch={gpu['torch']} | cuda={gpu['cuda']} ({gpu['device']})")

    missing = _missing_packages()
    if missing:
        print(f"[PKG] Thieu goi: {missing}")
        if a.install_missing:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
            missing = _missing_packages()
            print(f"[PKG] Sau khi cai: missing={missing}")
    else:
        print("[PKG] Du tat ca goi can thiet")

    links = _discover_links(inp)
    if not links:
        print(f"[WARN] Khong tim thay thu muc con (processed/, interim/, hoac pu_masks/splits/view*) trong {inp}")
    for src, rel_dst in links:
        dst = repo / rel_dst
        status = _link_dir(src, dst, force=a.force, copy_fallback=a.copy_fallback)
        print(f"[DATA] {rel_dst.as_posix():36s} <- {src} [{status}]")

    for kind in ("reports", "preds"):
        for v in VIEW_NAMES:
            (out_root / kind / v).mkdir(parents=True, exist_ok=True)
    print(f"[OUT] Thu muc ghi ket qua: {out_root}")

    checks = [
        repo / "data/processed/pu_masks/set_A/eval_labels.csv",
        repo / "data/processed/splits/set_A/temporal_default.csv",
        repo / "data/processed/view1/set_A/features.parquet",
        repo / "data/processed/view3/B_k64/set_A/view3_graphs.npz",
        repo / "data/interim/benchmark_daas/samples_A.csv",
    ]
    v2_ok = (
        (repo / "data/processed/view2/extended_dup1/set_A/view2_sequences.npz").exists()
        or (repo / "data/processed/view2/extended_dup1/temporal_default/set_A/view2_sequences.npz").exists()
    )
    print(f"[CHECK] {'[OK]' if v2_ok else '[MISS]'} data/processed/view2/extended_dup1/.../set_A/view2_sequences.npz")
    for p in checks:
        rel = p.relative_to(repo).as_posix()
        print(f"[CHECK] {'[OK]' if p.exists() else '[MISS]'} {rel}")
    return 0


def _iter_files(root: Path):
    if not root.exists():
        return
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in sorted(dirnames) if d not in {"smoke", "__pycache__"}]
        for fn in sorted(filenames):
            yield Path(dirpath) / fn


def cmd_pack(a: argparse.Namespace) -> int:
    repo = Path(a.repo_dir).resolve()
    out_root = Path(a.out_root).resolve()
    zip_path = Path(a.zip_path).resolve()
    zip_path.parent.mkdir(parents=True, exist_ok=True)

    # arcname -> Path (uu tien out_root truoc, repo sau)
    entries: dict[str, Path] = {}
    counts = {"reports": 0, "fusion_preds": 0, "view1_preds": 0, "view2_preds": 0, "view3_preds": 0}

    def add(arc: str, src: Path, bucket: str) -> None:
        if arc not in entries:
            entries[arc] = src
            counts[bucket] += 1

    # 1. Reports
    rep_roots = [(out_root / "reports" / v, f"reports/{v}") for v in VIEW_NAMES]
    rep_roots += [(repo / "reports" / v, f"reports/{v}") for v in VIEW_NAMES]
    for base, prefix in rep_roots:
        for f in _iter_files(base):
            if f.suffix.lower() in {".csv", ".md", ".json"}:
                rel = f.relative_to(base).as_posix()
                add(f"{prefix}/{rel}", f, "reports")

    # 2. Predictions (phuc vu R1-2, R2-4, R3-3, R3-4, T8)
    if not a.no_preds:
        for base in (out_root / "preds/fusion", repo / "data/processed/fusion"):
            for f in _iter_files(base):
                if f.name in {"predictions.parquet", "run_manifest.jsonl"}:
                    rel = f.relative_to(base).as_posix()
                    add(f"data/processed/fusion/{rel}", f, "fusion_preds")

        for base in (out_root / "preds/view1", repo / "data/processed/view1/v02"):
            for f in _iter_files(base):
                if f.suffix.lower() == ".csv" and f.parent.name == "preds":
                    rel = f.relative_to(base).as_posix()
                    add(f"data/processed/view1/v02/{rel}", f, "view1_preds")

        for base in (out_root / "preds/view2", repo / "data/processed/view2"):
            for f in _iter_files(base):
                if f.name in {"predictions.csv", "run_config.json"} and f.parent.name.startswith("preds"):
                    rel = f.relative_to(base).as_posix()
                    add(f"data/processed/view2/{rel}", f, "view2_preds")

        for base in (out_root / "preds/view3", repo / "data/processed/view3"):
            for f in _iter_files(base):
                if f.name == "predictions.csv" and "preds" in f.parts:
                    rel = f.relative_to(base).as_posix()
                    add(f"data/processed/view3/{rel}", f, "view3_preds")

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for arc in sorted(entries):
            zf.write(entries[arc], arcname=arc)

    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"[PACK] {zip_path} ({size_mb:.2f} MB, {len(entries)} files)")
    print(f"[PACK] Chi tiet: {counts}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_set = sub.add_parser("setup", help="Symlink du lieu tu /kaggle/input va kiem tra goi/GPU")
    p_set.add_argument("--input-dir", required=True, help="Thu muc dataset Kaggle (vd /kaggle/input/eth-phishing)")
    p_set.add_argument("--repo-dir", default=".", help="Thu muc goc repo")
    p_set.add_argument("--out-root", default="/kaggle/working/outputs", help="Thu muc ghi outputs co quyen ghi")
    p_set.add_argument("--install-missing", action="store_true", help="Tu dong pip install cac goi con thieu")
    p_set.add_argument("--force", action="store_true", help="Ghi de symlink/thu muc neu da ton tai")
    p_set.add_argument("--copy-fallback", action="store_true", help="Chep thu muc neu OS khong cho tao symlink")

    p_pack = sub.add_parser("pack", help="Dong goi reports va predictions thanh file zip")
    p_pack.add_argument("--repo-dir", default=".", help="Thu muc goc repo")
    p_pack.add_argument("--out-root", default="/kaggle/working/outputs", help="Thu muc ghi outputs tren Kaggle")
    p_pack.add_argument("--zip-path", default="/kaggle/working/kaggle_results.zip", help="File zip dau ra")
    p_pack.add_argument("--no-preds", action="store_true", help="Chi dong goi reports/, bo qua predictions")

    a = ap.parse_args(argv)
    if a.cmd == "setup":
        return cmd_setup(a)
    if a.cmd == "pack":
        return cmd_pack(a)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
