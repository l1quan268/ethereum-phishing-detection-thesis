"""Test chay tiep (resume), chong trung run, bao ve du lieu cua train_mlp.py (MLP that, du lieu gia lap, CPU)."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.benchmark.pu_masks import make_pu_masks  # noqa: E402
from src.view1_account import mlp as MLP  # noqa: E402
from src.view1_account import run_store as S  # noqa: E402
from src.view1_account import spec  # noqa: E402
from src.view1_account import train_mlp as T  # noqa: E402
from src.view1_account.train_baselines import SetData  # noqa: E402

# 5 run/set: temporal oracle s0, naive c0.5 s0/s1, random s0/s1; 2 to hop; vai epoch tren CPU
ARGS = ["--configs", "no_age_rec", "--protocols", "temporal", "random", "--rates", "0.5", "--seeds", "0", "1",
        "--oracle-seeds", "0", "--device", "cpu", "--quick", "--max-epochs", "6", "--patience", "3",
        "--batch-size", "64"]
N_RUNS = 5
REP, DAT = T.QUICK_REPORT_DIR, T.QUICK_DATA_OUT
OUTPUTS = ["results.csv", "summary.csv", "hparam_search.csv", "training_history.csv"]


def _frame(n, seed=0):
    rng = np.random.default_rng(seed)
    F = pd.DataFrame(rng.gamma(1.0, 5.0, size=(n, 62)), columns=spec.FEATURE_NAMES)
    for c in ["act_share_internal", "act_share_erc20", "cp_top_share", "act_first_event_in", "rec_share_events_24h"]:
        F[c] = rng.random(n)
    F["eth_net_flow"] = rng.normal(0, 10, n)
    F["act_log_out_in_ratio"] = rng.normal(0, 1, n)
    return F


def _workspace(root: Path, set_name="A", n_groups=45, seed=0):
    rng = np.random.default_rng(seed)
    rows, labels = [], []
    for g in range(n_groups):
        sp = "train" if g < 25 else ("val" if g < 35 else "test")
        age = ["<1d", "1-7d", ">=30d"][g % 3]
        for sid, y in [("P", 1), ("BE1", 0), ("BE2", 0)]:
            s = f"{set_name}{g:05d}_{sid}"
            rows.append(s)
            labels.append({"sample_id": s, "group_id": f"{set_name}{g:05d}", "split": sp, "y_true": y,
                           "age_bucket": age})
    lab = pd.DataFrame(labels)
    F = _frame(len(rows), seed)
    F.insert(0, "sample_id", rows)
    F.loc[lab.y_true == 1, "act_n_events"] += 8.0
    d = root / f"data/processed/view1/set_{set_name}"
    d.mkdir(parents=True)
    F.to_parquet(d / "features.parquet", index=False)
    lab[["sample_id", "group_id", "split", "age_bucket"]].to_csv(d / "meta.csv", index=False)
    m = root / f"data/processed/pu_masks/set_{set_name}"
    m.mkdir(parents=True)
    make_pu_masks(lab, rates=(1.0, 0.5, 0.25), seeds=(0, 1)).to_csv(m / "pu_masks.csv", index=False)
    lab.to_csv(m / "eval_labels.csv", index=False)
    return lab


class Counter:
    """Boc run_one_mlp: dem so run thuc su huan luyen; tuy chon gia lap Ctrl+C o lan goi thu `stop_at`."""

    def __init__(self, stop_at=None):
        self.n, self.stop_at, self.orig = 0, stop_at, T.run_one_mlp

    def __call__(self, *a, **k):
        self.n += 1
        if self.stop_at is not None and self.n == self.stop_at:
            raise KeyboardInterrupt
        return self.orig(*a, **k)


def _main(root, extra=(), sets=("A",)):
    return T.main(["--sets", *sets, *ARGS, *extra], root=root)


def _snapshot(root):
    out = {}
    for p in sorted(Path(root).rglob("*")):
        if p.is_file():
            out[p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _outputs(root):
    """Bang tong hop; bo cot 'seconds' (thoi gian thuc, khong tat dinh)."""
    o = {f: pd.read_csv(root / REP / f).drop(columns=["seconds"], errors="ignore") for f in OUTPUTS}
    for f in sorted((root / DAT).glob("predictions_set_*.parquet")):
        o[f.name] = pd.read_parquet(f)
    return o


def _assert_same_outputs(r1, r2):
    a, b = _outputs(r1), _outputs(r2)
    assert sorted(a) == sorted(b)
    for k in a:
        pd.testing.assert_frame_equal(a[k], b[k], obj=k)


def _assert_same_checkpoints(r1, r2, set_name="A"):
    sd = SetData(set_name, r1)
    for ck1 in sorted((r1 / DAT / "checkpoints" / f"set_{set_name}").glob("*.pt")):
        m1, pre1, cols1, meta1 = T.load_run_checkpoint(ck1)
        m2, pre2, cols2, meta2 = T.load_run_checkpoint(r2 / DAT / "checkpoints" / f"set_{set_name}" / ck1.name)
        X = sd.X
        p1 = MLP.predict_proba(m1, T.model_matrix(pre1, X, cols1))
        p2 = MLP.predict_proba(m2, T.model_matrix(pre2, X, cols2))
        assert np.array_equal(p1, p2) and meta1["params"] == meta2["params"] and meta1["threshold"] == meta2["threshold"]


@pytest.fixture
def two_roots(tmp_path):
    r1, r2 = tmp_path / "lien_mach", tmp_path / "bi_ngat"
    _workspace(r1)
    _workspace(r2)
    return r1, r2


# ------------------------------------------------------------------ ngat va chay tiep
def test_interrupt_then_resume_equals_uninterrupted(two_roots, monkeypatch):
    r1, r2 = two_roots
    assert _main(r1) == 0
    c = Counter(stop_at=3)                                     # Ctrl+C khi dang huan luyen run thu 3
    monkeypatch.setattr(T, "run_one_mlp", c)
    assert _main(r2) == 130
    assert not (r2 / DAT / S.LOCK_FILE).exists()               # khoa duoc nha
    assert pd.read_csv(r2 / REP / "results.csv").run_id.nunique() == 2   # ket qua da xong duoc tong hop ngay
    c2 = Counter()
    monkeypatch.setattr(T, "run_one_mlp", c2)
    assert _main(r2) == 0
    assert c2.n == N_RUNS - 2                                  # chi huan luyen run con thieu
    _assert_same_outputs(r1, r2)
    _assert_same_checkpoints(r1, r2)
    exp = json.loads((r2 / DAT / S.EXPERIMENT_FILE).read_text(encoding="utf-8"))
    assert [s["status"] for s in exp["sessions"]] == ["interrupted", "completed"]
    assert [(s["trained"], s["skipped"]) for s in exp["sessions"]] == [(2, 0), (3, 2)]
    man = json.loads((r2 / REP / "run_manifest.json").read_text(encoding="utf-8"))
    assert man["n_runs_done"] == N_RUNS and len(man["sessions"]) == 2


def test_crash_while_writing_run_results_is_retrained(two_roots, monkeypatch):
    r1, r2 = two_roots
    assert _main(r1) == 0
    orig, n = S.write_run, {"k": 0}

    def crash(rdir, *a, **k):                                  # checkpoint da ghi, results ghi do, chua co done.json
        n["k"] += 1
        if n["k"] == 2:
            Path(rdir).mkdir(parents=True, exist_ok=True)
            (Path(rdir) / "results.csv").write_text("ghi do", encoding="utf-8")
            raise KeyboardInterrupt
        return orig(rdir, *a, **k)

    monkeypatch.setattr(S, "write_run", crash)
    assert _main(r2) == 130
    monkeypatch.setattr(S, "write_run", orig)
    c = Counter()
    monkeypatch.setattr(T, "run_one_mlp", c)
    assert _main(r2) == 0
    assert c.n == N_RUNS - 1
    _assert_same_outputs(r1, r2)
    _assert_same_checkpoints(r1, r2)


def test_rerun_skips_all_and_deleted_marker_retrains_only_that_run(tmp_path, monkeypatch):
    _workspace(tmp_path)
    assert _main(tmp_path) == 0
    before = _outputs(tmp_path)
    c = Counter()
    monkeypatch.setattr(T, "run_one_mlp", c)
    assert _main(tmp_path) == 0 and c.n == 0
    done = sorted((tmp_path / DAT / S.RUNS_DIR / "set_A").glob(f"*/{S.DONE_FILE}"))
    assert len(done) == N_RUNS
    done[1].unlink()
    assert _main(tmp_path) == 0 and c.n == 1
    after = _outputs(tmp_path)
    for k in before:
        pd.testing.assert_frame_equal(before[k], after[k], obj=k)


# ------------------------------------------------------------------ chong tron ket qua
def test_fingerprint_or_input_change_refuses_and_changes_nothing(tmp_path, monkeypatch):
    _workspace(tmp_path)
    assert _main(tmp_path) == 0
    snap = _snapshot(tmp_path)
    c = Counter()
    monkeypatch.setattr(T, "run_one_mlp", c)
    for extra in (["--max-epochs", "7"], ["--missing-indicators"], ["--batch-size", "32"]):
        assert _main(tmp_path, [*extra]) == 2
        assert T.main(["--sets", "A", *ARGS, *extra, "--plan-only"], root=tmp_path) == 2
    assert c.n == 0 and _snapshot(tmp_path) == snap
    # thiet bi khac (gia lap: thuc nghiem da tao tren cuda)
    ep = tmp_path / DAT / S.EXPERIMENT_FILE
    raw = ep.read_bytes()
    exp = json.loads(raw)
    exp["fingerprint"]["device"] = "cuda"
    ep.write_text(json.dumps(exp), encoding="utf-8")
    assert _main(tmp_path) == 2 and c.n == 0
    ep.write_bytes(raw)
    # du lieu dau vao doi
    ev = tmp_path / "data/processed/pu_masks/set_A/eval_labels.csv"
    ev.write_bytes(ev.read_bytes() + b"\n")
    assert _main(tmp_path) == 2 and c.n == 0
    assert T.main(["--sets", "A", *ARGS, "--plan-only"], root=tmp_path) == 2


def test_corrupt_checkpoint_stops_train_aggregate_and_plan(tmp_path, monkeypatch):
    _workspace(tmp_path)
    assert _main(tmp_path) == 0
    ck = sorted((tmp_path / DAT / "checkpoints" / "set_A").glob("*.pt"))[0]
    ck.write_bytes(ck.read_bytes() + b"x")
    c = Counter()
    monkeypatch.setattr(T, "run_one_mlp", c)
    assert _main(tmp_path) == 2
    assert _main(tmp_path, ["--aggregate-only"]) == 2
    assert _main(tmp_path, ["--plan-only"]) == 2
    assert c.n == 0 and not (tmp_path / DAT / S.LOCK_FILE).exists()


def test_partial_invocations_merge_sets(tmp_path, monkeypatch):
    _workspace(tmp_path, "A")
    _workspace(tmp_path, "B", seed=1)
    assert _main(tmp_path, sets=("A",)) == 0
    assert set(pd.read_csv(tmp_path / REP / "results.csv")["set"]) == {"A"}
    assert _main(tmp_path, sets=("B",)) == 0
    r = pd.read_csv(tmp_path / REP / "results.csv")
    assert set(r["set"]) == {"A", "B"} and r.run_id.nunique() == 2 * N_RUNS
    c = Counter()
    monkeypatch.setattr(T, "run_one_mlp", c)
    assert _main(tmp_path, sets=("A",)) == 0 and c.n == 0
    r2 = pd.read_csv(tmp_path / REP / "results.csv")
    pd.testing.assert_frame_equal(r, r2)                        # chay lai A khong lam mat B
    assert r.set.tolist() == sorted(r.set.tolist())             # thu tu co dinh A truoc B
    for s in "AB":
        assert (tmp_path / DAT / f"predictions_set_{s}.parquet").exists()
    man = json.loads((tmp_path / REP / "run_manifest.json").read_text(encoding="utf-8"))
    assert man["per_set"]["A"]["done"] == N_RUNS and man["complete"] is False


def test_duplicate_arguments_do_not_duplicate_runs(tmp_path):
    runs = T.plan_mlp_runs(["temporal", "random"], ["no_age_rec", "no_age_rec"], ["no_age_rec"] * 2,
                           [0.5, 0.50], [0, 0, 1], [0, 0])
    assert len(runs) == len(set(runs)) == 1 + 2 + 2
    _workspace(tmp_path)
    assert T.main(["--sets", "A", "A", "--configs", "no_age_rec", "no_age_rec", "--protocols", "temporal",
                   "--rates", "0.5", "0.5", "--seeds", "0", "0", "--oracle-seeds", "0", "--device", "cpu", "--quick",
                   "--max-epochs", "4", "--patience", "2"], root=tmp_path) == 0
    r = pd.read_csv(tmp_path / REP / "results.csv")
    assert r.run_id.nunique() == 2 and not r.duplicated(["run_id", "eval_split", "subset"]).any()
    p = pd.read_parquet(tmp_path / DAT / "predictions_set_A.parquet")
    assert not p.duplicated(["run_id", "sample_id"]).any()


# ------------------------------------------------------------------ bao ve thu muc, khoa
def test_lock_blocks_second_process(tmp_path, monkeypatch):
    _workspace(tmp_path)
    lk = tmp_path / DAT / S.LOCK_FILE
    lk.parent.mkdir(parents=True)
    lk.write_text('{"pid": 99999}', encoding="utf-8")
    c = Counter()
    monkeypatch.setattr(T, "run_one_mlp", c)
    assert _main(tmp_path) == 2 and c.n == 0
    assert _main(tmp_path, ["--plan-only"]) == 2
    assert lk.read_text(encoding="utf-8") == '{"pid": 99999}'   # khong xoa khoa cua tien trinh khac
    lk.unlink()
    monkeypatch.setattr(T, "run_one_mlp", c.orig)
    assert _main(tmp_path) == 0


def test_protected_and_legacy_directories(tmp_path, monkeypatch):
    _workspace(tmp_path)
    old = {"reports/view1/baselines/results.csv": "lr,xgb", "data/processed/view1/baselines/predictions_set_A.parquet": "b",
           "reports/view1/mlp_quick/results.csv": "quick da duyet", "data/processed/view1/mlp_quick/checkpoints/x.pt": "q",
           "reports/view1/mlp/smoke/smoke_report.json": "{}", "reports/view1/cu/results.csv": "kieu cu"}
    for p, t in old.items():
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / p).write_text(t, encoding="utf-8")
    snap = _snapshot(tmp_path)
    c = Counter()
    monkeypatch.setattr(T, "run_one_mlp", c)
    full = ["--sets", "A", "--configs", "no_age_rec", "--protocols", "temporal", "--rates", "0.5", "--seeds", "0",
            "--oracle-seeds", "0", "--device", "cpu", "--max-epochs", "3", "--patience", "2"]
    bad = [full + ["--report-dir", "reports/view1/baselines"],
           full + ["--data-out", "data/processed/view1/baselines/mlp"],
           full + ["--report-dir", T.QUICK_REPORT_DIR],                          # full vao thu muc quick
           full + ["--quick", "--report-dir", T.REPORT_DIR],                     # quick vao thu muc full
           full + ["--quick", "--report-dir", "reports/view1/mlp_quick", "--data-out", "data/processed/view1/mlp_quick"],
           full + ["--report-dir", "reports/view1/mlp/smoke"],
           full + ["--data-out", "data/processed/pu_masks/x"]]
    for args in bad:
        assert T.main(args, root=tmp_path) == 2, args
    # thu muc tu chon co ket qua kieu cu (khong experiment.json)
    assert T.main(full + ["--report-dir", "reports/view1/cu", "--data-out", "data/processed/view1/moi"], root=tmp_path) == 2
    assert c.n == 0 and _snapshot(tmp_path) == snap
    assert not (tmp_path / "data/processed/view1/moi").exists()   # tu choi truoc khi tao thu muc
    # chay hop le: thu muc baseline/quick cu/smoke khong doi
    monkeypatch.setattr(T, "run_one_mlp", c.orig)
    assert T.main(full, root=tmp_path) == 0
    after = _snapshot(tmp_path)
    assert all(after[p] == snap[p] for p in snap)


def test_aggregate_only_and_plan_only(tmp_path, monkeypatch, capsys):
    _workspace(tmp_path)
    assert _main(tmp_path, ["--plan-only"]) == 0
    assert not (tmp_path / DAT).exists() and not (tmp_path / REP).exists()     # plan-only khong ghi gi
    c = Counter(stop_at=3)
    monkeypatch.setattr(T, "run_one_mlp", c)
    assert _main(tmp_path) == 130
    snap = _snapshot(tmp_path)
    capsys.readouterr()
    assert _main(tmp_path, ["--plan-only"]) == 0
    out = capsys.readouterr().out
    assert "da xong 2" in out and "se huan luyen 3" in out
    assert _snapshot(tmp_path) == snap
    monkeypatch.setattr(T, "run_one_mlp", c.orig)
    assert _main(tmp_path) == 0
    before = _outputs(tmp_path)
    (tmp_path / REP / "results.csv").unlink()
    (tmp_path / DAT / "predictions_set_A.parquet").unlink()
    c2 = Counter()
    monkeypatch.setattr(T, "run_one_mlp", c2)
    assert _main(tmp_path, ["--aggregate-only"]) == 0 and c2.n == 0
    after = _outputs(tmp_path)
    for k in before:
        pd.testing.assert_frame_equal(before[k], after[k], obj=k)


def test_argument_validation(tmp_path):
    _workspace(tmp_path)
    assert _main(tmp_path, ["--rates", "1.0"]) == 2
    assert _main(tmp_path, ["--plan-only", "--aggregate-only"]) == 2
    assert _main(tmp_path, ["--aggregate-only"]) == 2                          # chua co thuc nghiem


@pytest.mark.skipif(torch.cuda.is_available(), reason="may co GPU: khong gia lap duoc thieu GPU")
def test_device_cuda_without_gpu_refuses(tmp_path):
    _workspace(tmp_path)
    args = [x if x != "cpu" else "cuda" for x in ARGS]
    assert T.main(["--sets", "A", *args], root=tmp_path) == 2
    assert not (tmp_path / DAT).exists()
