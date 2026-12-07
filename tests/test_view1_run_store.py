"""Test luu tru thuc nghiem / resume (run_store.py). KHONG can PyTorch."""
import json
import os
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.view1_account import run_store as S  # noqa: E402


# ------------------------------------------------------------------ ghi file an toan
def test_atomic_write_keeps_old_file_on_failure(tmp_path):
    p = tmp_path / "a" / "results.csv"
    S.write_text(p, "old")

    def bad_writer(t):
        t.write_text("nua chung", encoding="utf-8")
        raise KeyboardInterrupt                               # bi ngat giua luc ghi

    with pytest.raises(KeyboardInterrupt):
        S.atomic_write(p, bad_writer)
    assert p.read_text(encoding="utf-8") == "old"
    assert [x.name for x in p.parent.iterdir()] == ["results.csv"]     # khong de lai file tam


def test_atomic_write_roundtrip_csv_parquet_json(tmp_path):
    df = pd.DataFrame({"run_id": ["r1", "r1"], "x": [0.1, 1 / 3], "s": ['{"a": 1}', "b,c"]})
    S.write_csv(tmp_path / "d.csv", df)
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "d.csv"), df)
    S.write_parquet(tmp_path / "d.parquet", df)
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "d.parquet"), df)
    S.write_json(tmp_path / "d.json", {"a": [1, None], "b": "LUẬN"})
    assert S.read_json(tmp_path / "d.json") == {"a": [1, None], "b": "LUẬN"}
    (tmp_path / "bad.json").write_text("{", encoding="utf-8")
    with pytest.raises(S.StoreError):
        S.read_json(tmp_path / "bad.json")


# ------------------------------------------------------------------ khoa
def test_lock_is_exclusive_and_released_even_on_interrupt(tmp_path):
    lk = tmp_path / "exp" / S.LOCK_FILE
    with S.ExperimentLock(lk):
        info = json.loads(lk.read_text(encoding="utf-8"))
        assert info["pid"] == os.getpid()
        with pytest.raises(S.StoreError, match="Remove-Item"):
            with S.ExperimentLock(lk):
                pass
        assert lk.exists()                                    # lan thu hai khong xoa khoa cua lan dau
    assert not lk.exists()
    with pytest.raises(KeyboardInterrupt):
        with S.ExperimentLock(lk):
            raise KeyboardInterrupt
    assert not lk.exists()


# ------------------------------------------------------------------ bao ve thu muc
def test_guard_dirs_inside_protected_only(tmp_path):
    prot = [tmp_path / "reports/view1/baselines", tmp_path / "reports/view1/mlp_quick"]
    for bad in ["reports/view1/baselines", "reports/view1/baselines/x", "reports/view1/mlp_quick"]:
        with pytest.raises(S.StoreError):
            S.guard_dirs({"--report-dir": tmp_path / bad}, prot)
    S.guard_dirs({"--report-dir": tmp_path / "reports/view1/mlp_quick_v2", "--data-out": tmp_path / "reports/view1"},
                 prot)                                        # ten gan giong / thu muc cha: khong chan


def test_legacy_outputs_detection(tmp_path):
    rep, dat = tmp_path / "rep", tmp_path / "dat"
    assert S.legacy_outputs(rep, dat) == []
    (rep / "smoke").mkdir(parents=True)                       # thu muc con smoke khong tinh
    assert S.legacy_outputs(rep, dat) == []
    (rep / "results.csv").write_text("x")
    (dat / "checkpoints").mkdir(parents=True)
    (dat / "predictions_set_A.parquet").write_text("x")
    assert len(S.legacy_outputs(rep, dat)) == 3


# ------------------------------------------------------------------ dau van tay
FP = {"grid": [{"lr": 0.001, "pos_weight": "balanced"}], "train_config": {"max_epochs": 200}, "device": "cuda",
      "torch": "2.14.1+cu126", "quick": False}


def test_open_experiment_create_reopen_and_refuse_mismatch(tmp_path):
    assert S.open_experiment(tmp_path, "rep", FP, create=False) is None
    assert not (tmp_path / S.EXPERIMENT_FILE).exists()        # create=False khong ghi gi
    exp = S.open_experiment(tmp_path, "rep", FP)
    assert exp["fingerprint"] == FP and exp["sessions"] == [] and exp["store_version"] == S.STORE_VERSION
    raw = (tmp_path / S.EXPERIMENT_FILE).read_bytes()
    assert S.open_experiment(tmp_path, "rep", dict(FP))["created_utc"] == exp["created_utc"]
    for change in [{"device": "cpu"}, {"torch": "2.13.0+cu126"}, {"train_config": {"max_epochs": 40}},
                   {"grid": [{"lr": 0.001, "pos_weight": 1}]}]:
        with pytest.raises(S.StoreError, match=list(change)[0]):
            S.open_experiment(tmp_path, "rep", {**FP, **change})
    with pytest.raises(S.StoreError, match="bao cao"):
        S.open_experiment(tmp_path, "rep_khac", FP)
    assert (tmp_path / S.EXPERIMENT_FILE).read_bytes() == raw  # tu choi -> khong sua experiment.json


def test_check_inputs_records_then_requires_match():
    exp = {"inputs": {}}
    h = {"features": "a", "pu_masks": "b", "eval_labels": "c"}
    assert S.check_inputs(exp, "A", h) is True
    assert S.check_inputs(exp, "A", dict(h)) is False
    with pytest.raises(S.StoreError, match="eval_labels"):
        S.check_inputs(exp, "A", {**h, "eval_labels": "x"})


# ------------------------------------------------------------------ tung run
def _parts(run_id, n=2):
    return {"results": pd.DataFrame({"run_id": [run_id] * n, "eval_split": ["val", "test"][:n], "subset": ["all"] * n,
                                     "pr_auc": [0.9, 0.8][:n]}),
            "search": pd.DataFrame({"run_id": [run_id] * 2, "grid_index": [0, 1], "val_pr_auc": [0.5, 0.6]}),
            "history": pd.DataFrame({"run_id": [run_id] * 3, "epoch": [1, 2, 3], "train_loss": [0.7, 0.6, 0.5]}),
            "preds": pd.DataFrame({"run_id": [run_id] * 2, "sample_id": ["s1", "s2"], "prob": [0.1, 0.9]})}


def _run(run_id, set_name="A", seed=0, rate=1.0, regime="pn_oracle", protocol="temporal", config="no_age_rec"):
    return {"run_id": run_id, "set": set_name, "protocol": protocol, "config": config, "regime": regime,
            "label_rate": rate, "seed": seed, "mask_seed": 0}


def _write(data, run_id, slug, **kw):
    ck = data / "checkpoints" / f"set_{kw.get('set_name', 'A')}" / f"{slug}.pt"
    ck.parent.mkdir(parents=True, exist_ok=True)
    ck.write_bytes(b"weights-" + slug.encode())
    rdir = S.run_dir(data, kw.get("set_name", "A"), slug)
    S.write_run(rdir, data, _run(run_id, **kw), _parts(run_id), ck, extra={"seconds": 1.5})
    return rdir, ck


def test_write_run_status_and_corruption_detection(tmp_path):
    rdir = S.run_dir(tmp_path, "A", "r1")
    assert S.run_status(rdir, "r1", tmp_path) == "pending"
    rdir, ck = _write(tmp_path, "r1", "r1")
    assert S.run_status(rdir, "r1", tmp_path) == "done"
    done = S.read_json(rdir / S.DONE_FILE)
    assert done["checkpoint"] == "checkpoints/set_A/r1.pt" and set(done["files"]) == set(S.PART_FILES.values())
    with pytest.raises(S.StoreError, match="khong ghi de"):
        S.write_run(rdir, tmp_path, _run("r1"), _parts("r1"), ck)
    with pytest.raises(S.StoreError, match="run_id"):
        S.run_status(rdir, "r_khac", tmp_path)
    # checkpoint bi sua
    good = ck.read_bytes()
    ck.write_bytes(good + b"x")
    with pytest.raises(S.StoreError, match="checkpoint"):
        S.run_status(rdir, "r1", tmp_path)
    ck.unlink()
    with pytest.raises(S.StoreError, match="thieu checkpoint"):
        S.run_status(rdir, "r1", tmp_path)
    ck.write_bytes(good)
    assert S.run_status(rdir, "r1", tmp_path) == "done"
    # file thanh phan bi sua / mat
    p = rdir / "results.csv"
    keep = p.read_bytes()
    p.write_bytes(keep + b"\n")
    with pytest.raises(S.StoreError, match="results.csv"):
        S.run_status(rdir, "r1", tmp_path)
    p.unlink()
    with pytest.raises(S.StoreError, match="thieu results.csv"):
        S.run_status(rdir, "r1", tmp_path)
    p.write_bytes(keep)
    assert S.run_status(rdir, "r1", tmp_path) == "done"


def test_write_run_rejects_foreign_rows_and_duplicate_keys(tmp_path):
    ck = tmp_path / "c.pt"
    ck.write_bytes(b"w")
    parts = _parts("r1")
    parts["preds"].loc[0, "run_id"] = "r2"
    with pytest.raises(ValueError):
        S.write_run(S.run_dir(tmp_path, "A", "r1"), tmp_path, _run("r1"), parts, ck)
    parts = _parts("r1")
    parts["history"].loc[1, "epoch"] = 1
    with pytest.raises(S.StoreError, match="trung khoa"):
        S.write_run(S.run_dir(tmp_path, "A", "r1"), tmp_path, _run("r1"), parts, ck)
    assert not (S.run_dir(tmp_path, "A", "r1") / S.DONE_FILE).exists()


def test_collect_sorted_verified_and_rejects_duplicate_run_ids(tmp_path):
    key = lambda r: (r["set"], r["seed"])                   # noqa: E731
    _write(tmp_path, "rB", "rB", set_name="B", seed=0)
    _write(tmp_path, "rA2", "rA2", seed=2)
    _write(tmp_path, "rA1", "rA1", seed=1)
    S.run_dir(tmp_path, "A", "dang_do").mkdir(parents=True)   # run dang do (khong done.json) -> bo qua
    c = S.collect(tmp_path, key)
    assert [d["run_id"] for d in c["runs"]] == ["rA1", "rA2", "rB"]
    assert c["results"].run_id.drop_duplicates().tolist() == ["rA1", "rA2", "rB"]
    assert len(c["preds"]) == 6 and len(c["history"]) == 9
    shutil.copytree(S.run_dir(tmp_path, "A", "rA1"), S.run_dir(tmp_path, "A", "rA1_copy"))
    with pytest.raises(S.StoreError, match="trung"):
        S.collect(tmp_path, key)


def test_collect_detects_corrupt_done_run(tmp_path):
    _, ck = _write(tmp_path, "r1", "r1")
    ck.write_bytes(b"khac")
    with pytest.raises(S.StoreError):
        S.collect(tmp_path, lambda r: r["seed"])


def test_collect_float_roundtrip_exact(tmp_path):
    """Nguong t_val = mot xac suat Val; doc lai tu CSV phai trung tung bit (neu khong, mau tai nguong bi lat nhan)."""
    import numpy as np
    vals = np.random.default_rng(0).random(2000)
    ck = tmp_path / "checkpoints" / "set_A" / "r1.pt"
    ck.parent.mkdir(parents=True, exist_ok=True)
    ck.write_bytes(b"w")
    parts = _parts("r1")
    parts["results"] = pd.DataFrame({"run_id": ["r1"] * len(vals), "eval_split": [f"v{i}" for i in range(len(vals))],
                                     "subset": ["all"] * len(vals), "threshold": vals})
    S.write_run(S.run_dir(tmp_path, "A", "r1"), tmp_path, _run("r1"), parts, ck)
    got = S.collect(tmp_path, lambda r: (r["set"],))["results"].threshold.to_numpy()
    assert np.array_equal(got, vals)
