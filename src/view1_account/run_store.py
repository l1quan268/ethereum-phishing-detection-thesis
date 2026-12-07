"""
Luu tru thuc nghiem co the chay tiep (resume) cho MLP View 1. Khong phu thuoc PyTorch.

Cau truc (trong thu muc du lieu, vd data/processed/view1/mlp):
  experiment.json                 dau van tay thuc nghiem + hash dau vao tung set + lich su cac phien chay
  experiment.lock                 khoa khi dang chay (PID, may, thoi diem)
  checkpoints/set_X/<run>.pt      checkpoint (ghi boi mlp.save_checkpoint)
  _runs/set_X/<run>/              ket qua thanh phan cua tung run
      results.csv search.csv history.csv preds.parquet
      done.json                   ghi CUOI CUNG -> run duoc coi la hoan thanh

Quy tac:
  - Moi file ghi qua file tam + os.replace (khong bao gio de lai file ghi do).
  - Run co done.json hop le (run_id khop, hash file thanh phan va checkpoint khop) -> bo qua khi chay lai.
  - Run khong co done.json (bi ngat giua chung) -> huan luyen lai tu dau.
  - done.json co nhung hash sai / thieu file -> DUNG va bao loi (khong tu xoa, khong tu huan luyen lai).
  - Dau van tay khac (luoi, cau hinh huan luyen, thiet bi, phien ban torch, du lieu dau vao) -> tu choi chay.
  - Code KHONG BAO GIO xoa thu muc ket qua.
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import pandas as pd

STORE_VERSION = 1
EXPERIMENT_FILE = "experiment.json"
LOCK_FILE = "experiment.lock"
RUNS_DIR = "_runs"
DONE_FILE = "done.json"
PART_FILES = {"results": "results.csv", "search": "search.csv", "history": "history.csv", "preds": "preds.parquet"}
# Dau hieu thu muc da co ket qua kieu cu (truoc khi co resume)
LEGACY_REPORT_FILES = ("results.csv", "summary.csv", "hparam_search.csv", "training_history.csv", "run_manifest.json")
# Khoa duy nhat cua tung bang tong hop
UNIQUE_KEYS = {"results": ["run_id", "eval_split", "subset"], "search": ["run_id", "grid_index"],
               "history": ["run_id", "epoch"], "preds": ["run_id", "sample_id"]}


class StoreError(RuntimeError):
    """Loi bao ve du lieu: chuong trinh phai dung, khong tu sua."""


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


# ------------------------------------------------------------------ ghi file an toan
def atomic_write(path, writer: Callable[[Path], None]) -> Path:
    """writer(tmp) ghi vao file tam cung thu muc, sau do os.replace -> file dich hoac la ban cu, hoac la ban moi day du."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        writer(tmp)
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    return path


def write_text(path, text: str) -> Path:
    return atomic_write(path, lambda t: t.write_text(text, encoding="utf-8"))


def write_json(path, obj) -> Path:
    return write_text(path, json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=False))


def write_csv(path, df: pd.DataFrame) -> Path:
    return atomic_write(path, lambda t: df.to_csv(t, index=False))


def write_parquet(path, df: pd.DataFrame) -> Path:
    return atomic_write(path, lambda t: df.to_parquet(t, index=False))


def read_json(path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise StoreError(f"khong doc duoc {Path(path).as_posix()}: {e}") from e


# ------------------------------------------------------------------ khoa
class ExperimentLock:
    """Tao file khoa doc quyen (O_EXCL). Ton tai -> tu choi. Tu nha khoa khi thoat (ke ca Ctrl+C)."""

    def __init__(self, path):
        self.path = Path(path)
        self.held = False

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                info = self.path.read_text(encoding="utf-8").strip()
            except OSError:
                info = "?"
            raise StoreError(
                f"thu muc dang bi khoa: {self.path.as_posix()} ({info}). Neu chac chan KHONG con tien trinh nao "
                f"dang chay (vd terminal bi dong dot ngot), xoa khoa thu cong: Remove-Item \"{self.path}\"")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps({"pid": os.getpid(), "host": socket.gethostname(), "started_utc": now_utc()}))
        self.held = True
        return self

    def __exit__(self, *exc):
        if self.held:
            try:
                self.path.unlink()
            except OSError:
                pass
            self.held = False
        return False


# ------------------------------------------------------------------ bao ve thu muc
def _inside(p: Path, parent: Path) -> bool:
    try:
        p.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def guard_dirs(targets: Dict[str, Path], protected: Sequence[Path]) -> None:
    """Tu choi neu thu muc dich trung hoac nam trong thu muc duoc bao ve."""
    for name, t in targets.items():
        for p in protected:
            if _inside(Path(t), Path(p)):
                raise StoreError(f"{name} = {Path(t).as_posix()} nam trong thu muc duoc bao ve {Path(p).as_posix()}")


def legacy_outputs(report_dir: Path, data_dir: Path) -> List[str]:
    """Ket qua da co trong thu muc nhung khong thuoc thuc nghiem nao (khong co experiment.json)."""
    found = [Path(report_dir, f).as_posix() for f in LEGACY_REPORT_FILES if Path(report_dir, f).exists()]
    d = Path(data_dir)
    if d.exists():
        found += [x.as_posix() for x in sorted(d.glob("predictions_set_*.parquet"))]
        for sub in ("checkpoints", RUNS_DIR):
            if (d / sub).exists():
                found.append((d / sub).as_posix())
    return found


# ------------------------------------------------------------------ thuc nghiem (dau van tay)
def diff_fingerprint(stored: dict, current: dict) -> List[str]:
    keys = sorted(set(stored) | set(current))
    return [f"{k}: da luu={json.dumps(stored.get(k), ensure_ascii=False)} | hien tai={json.dumps(current.get(k), ensure_ascii=False)}"
            for k in keys if stored.get(k) != current.get(k)]


def open_experiment(data_dir: Path, report_dir_rel: str, fingerprint: dict, create: bool = True) -> Optional[dict]:
    """Doc va kiem tra experiment.json; chua co -> tao moi (neu create) sau khi kiem tra ket qua kieu cu.
    Tra ve None neu chua co va create=False."""
    p = Path(data_dir) / EXPERIMENT_FILE
    fp = json.loads(json.dumps(fingerprint))                          # chuan hoa kieu (tuple -> list)
    if p.exists():
        exp = read_json(p)
        if exp.get("store_version") != STORE_VERSION:
            raise StoreError(f"{p.as_posix()}: store_version {exp.get('store_version')} != {STORE_VERSION}")
        d = diff_fingerprint(exp.get("fingerprint", {}), fp)
        if d:
            raise StoreError("dau van tay thuc nghiem KHAC voi thu muc hien co -> khong tron ket qua. Khac biet:\n  - "
                             + "\n  - ".join(d) + "\nDung thu muc moi (--report-dir/--data-out) neu muon chay cau hinh khac.")
        if exp.get("report_dir") != report_dir_rel:
            raise StoreError(f"thu muc bao cao khac: da luu {exp.get('report_dir')} | hien tai {report_dir_rel}")
        return exp
    if not create:
        return None
    exp = {"store_version": STORE_VERSION, "created_utc": now_utc(), "report_dir": report_dir_rel,
           "fingerprint": fp, "inputs": {}, "sessions": []}
    write_json(p, exp)
    return exp


def save_experiment(data_dir: Path, exp: dict) -> None:
    write_json(Path(data_dir) / EXPERIMENT_FILE, exp)


def check_inputs(exp: dict, set_name: str, hashes: Dict[str, str]) -> bool:
    """Lan dau gap set -> ghi hash (tra ve True = da thay doi exp). Da co -> phai khop."""
    old = exp.setdefault("inputs", {}).get(set_name)
    if old is None:
        exp["inputs"][set_name] = dict(hashes)
        return True
    bad = [k for k in sorted(set(old) | set(hashes)) if old.get(k) != hashes.get(k)]
    if bad:
        raise StoreError(f"du lieu dau vao cua set {set_name} da thay doi so voi luc bat dau thuc nghiem: {bad}. "
                         "Khong tron ket qua; dung thu muc moi.")
    return False


# ------------------------------------------------------------------ tung run
def run_dir(data_dir: Path, set_name: str, slug: str) -> Path:
    return Path(data_dir) / RUNS_DIR / f"set_{set_name}" / slug


def run_status(rdir: Path, run_id: str, data_dir: Path) -> str:
    """'done' | 'pending'. Hong (done.json co nhung khong khop) -> StoreError."""
    done_p = Path(rdir) / DONE_FILE
    if not done_p.exists():
        return "pending"
    done = read_json(done_p)
    where = Path(rdir).as_posix()
    if done.get("run_id") != run_id:
        raise StoreError(f"{where}: done.json co run_id {done.get('run_id')!r}, ky vong {run_id!r}")
    for fname, h in done.get("files", {}).items():
        f = Path(rdir) / fname
        if not f.exists():
            raise StoreError(f"{where}: thieu {fname} du da co done.json")
        if sha256_file(f) != h:
            raise StoreError(f"{where}: {fname} bi thay doi sau khi hoan thanh (hash khong khop)")
    if set(done.get("files", {})) != set(PART_FILES.values()):
        raise StoreError(f"{where}: done.json khong liet ke du file thanh phan")
    ck = Path(data_dir) / done.get("checkpoint", "")
    if not ck.is_file():
        raise StoreError(f"{where}: thieu checkpoint {ck.as_posix()}")
    if sha256_file(ck) != done.get("checkpoint_sha256"):
        raise StoreError(f"{where}: checkpoint {ck.as_posix()} bi thay doi (hash khong khop). Khong tu huan luyen lai; "
                         "kiem tra roi doi ten/xoa thu muc run nay neu muon chay lai.")
    return "done"


def write_run(rdir: Path, data_dir: Path, run: dict, parts: Dict[str, pd.DataFrame], checkpoint: Path,
              extra: Optional[dict] = None) -> dict:
    """Ghi ket qua thanh phan roi done.json (cuoi cung). Checkpoint phai da duoc ghi truoc."""
    rdir = Path(rdir)
    rdir.mkdir(parents=True, exist_ok=True)
    done_p = rdir / DONE_FILE
    if done_p.exists():
        raise StoreError(f"{rdir.as_posix()}: run da hoan thanh, khong ghi de")
    if set(parts) != set(PART_FILES):
        raise ValueError(f"parts phai gom {sorted(PART_FILES)}")
    files = {}
    for key, fname in PART_FILES.items():
        df = parts[key]
        if (df["run_id"] != run["run_id"]).any():
            raise ValueError(f"{key}: co dong khong thuoc run {run['run_id']}")
        dup = df.duplicated(subset=UNIQUE_KEYS[key])
        if dup.any():
            raise StoreError(f"{key}: trung khoa {UNIQUE_KEYS[key]} trong run {run['run_id']}")
        (write_parquet if fname.endswith(".parquet") else write_csv)(rdir / fname, df)
        files[fname] = sha256_file(rdir / fname)
    ck = Path(checkpoint)
    done = {"store_version": STORE_VERSION, "run_id": run["run_id"], "run": run,
            "checkpoint": ck.resolve().relative_to(Path(data_dir).resolve()).as_posix(),
            "checkpoint_sha256": sha256_file(ck), "files": files, "completed_utc": now_utc(), **(extra or {})}
    write_json(done_p, done)
    return done


def iter_done_runs(data_dir: Path) -> Iterable[Path]:
    base = Path(data_dir) / RUNS_DIR
    if not base.exists():
        return []
    return sorted(p.parent for p in base.glob(f"set_*/*/{DONE_FILE}"))


def collect(data_dir: Path, sort_key: Callable[[dict], tuple]) -> Dict[str, object]:
    """Gom MOI run da hoan thanh (kiem tra hash tung run), sap xep theo sort_key(run), kiem tra khoa duy nhat."""
    entries = []
    for rdir in iter_done_runs(data_dir):
        done = read_json(rdir / DONE_FILE)
        run_status(rdir, done.get("run_id"), data_dir)              # kiem tra toan ven
        entries.append((sort_key(done["run"]), done, rdir))
    ids = [d["run_id"] for _, d, _ in entries]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise StoreError(f"run_id bi trung giua cac thu muc run: {dup}")
    entries.sort(key=lambda e: e[0])
    out: Dict[str, object] = {"runs": [d for _, d, _ in entries]}
    for key, fname in PART_FILES.items():
        frames = [(pd.read_parquet(r / fname) if fname.endswith(".parquet") else pd.read_csv(r / fname, float_precision="round_trip"))
                  for _, _, r in entries]
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        if len(df) and df.duplicated(subset=UNIQUE_KEYS[key]).any():
            raise StoreError(f"bang tong hop {key}: trung khoa {UNIQUE_KEYS[key]}")
        out[key] = df
    return out
