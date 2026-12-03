"""Test src/benchmark/pu_masks.py (khong can du lieu that, khong goi API)."""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.benchmark import pu_masks as pm  # noqa: E402


@pytest.fixture
def labels():
    rows = []
    for sp, n_p in [("train", 40), ("val", 10), ("test", 10)]:
        for i in range(n_p):
            g = f"G{sp}{i:03d}"
            rows.append({"sample_id": f"{g}_P", "group_id": g, "split": sp, "y_true": 1, "label_ref": "P", "age_bucket": "<1d"})
            for k in (1, 2):
                rows.append({"sample_id": f"{g}_BE{k}", "group_id": g, "split": sp, "y_true": 0, "label_ref": "BE", "age_bucket": "<1d"})
    return pd.DataFrame(rows)


def _labeled(m, rate, seed):
    return set(m[(m.label_rate == rate) & (m.seed == seed) & (m.s_observed == 1)].sample_id)


def test_only_train_p_hidden_and_counts(labels):
    m = pm.make_pu_masks(labels, rates=(1.0, 0.5, 0.25), seeds=(0,))
    assert pm.check_masks(m, labels) == []
    x = m.merge(labels[["sample_id", "y_true"]], on="sample_id")
    ev = x[x.split != "train"]
    assert (ev.pu_role == "eval").all() and ev.s_observed.isna().all()
    tr = x[x.split == "train"]
    assert (tr.loc[tr.y_true == 0, "s_observed"] == 0).all()                  # BE luon thuoc U
    for rate, k in [(1.0, 40), (0.5, 20), (0.25, 10)]:
        g = tr[tr.label_rate == rate]
        assert int((g.s_observed == 1).sum()) == k
        assert int(((g.y_true == 1) & (g.s_observed == 0)).sum()) == 40 - k  # P bi an nam trong U
    assert int(((tr.label_rate == 1.0) & (tr.y_true == 1) & (tr.s_observed == 0)).sum()) == 0


def test_masks_nested_deterministic_and_order_free(labels):
    m1 = pm.make_pu_masks(labels, seeds=(0, 1))
    m2 = pm.make_pu_masks(labels.sample(frac=1, random_state=7), seeds=(0, 1))
    key = ["label_rate", "seed", "sample_id"]
    a = m1.sort_values(key).reset_index(drop=True)
    b = m2.sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    for seed in (0, 1):
        assert _labeled(m1, 0.25, seed) <= _labeled(m1, 0.5, seed) <= _labeled(m1, 1.0, seed)
    assert _labeled(m1, 0.5, 0) != _labeled(m1, 0.5, 1)                        # seed khac -> mask khac


def test_same_p_masks_across_sets_when_p_unchanged(labels):
    subset = labels.drop(labels.index[labels.label_ref.eq("BE")][::3])        # "set B": bot BE, P giu nguyen
    mA = pm.make_pu_masks(labels, seeds=(0,))
    mB = pm.make_pu_masks(subset, seeds=(0,))
    for rate in pm.DEFAULT_RATES:
        assert _labeled(mA, rate, 0) == _labeled(mB, rate, 0)


def test_mask_has_no_reference_labels_and_files_are_separate(labels, tmp_path, monkeypatch):
    from src.benchmark import dataset_loader as dl
    paths = dl.BenchmarkPaths(root=tmp_path)
    monkeypatch.setattr(pm, "load_reference_labels", lambda s, p, v: labels)
    summ = pm.build_and_save("A", paths=paths)
    m = pd.read_csv(tmp_path / pm.OUT_DIR / "set_A" / "pu_masks.csv")
    assert "y_true" not in m.columns and "label_ref" not in m.columns
    view = pm.load_pu_view("A", 0.5, 0, paths)
    assert list(view.columns) == ["sample_id", "group_id", "split", "pu_role", "s_observed"]
    ev = pm.load_eval_labels("A", paths)
    assert "y_true" in ev.columns
    tr = summ[(summ.split == "train") & (summ.label_rate == 0.5) & (summ.seed == 0)].iloc[0]
    assert tr.n_hidden_p == 20 and tr.n_unlabeled == 100 and abs(tr.pi_U - 0.2) < 1e-9


def test_mask_val_option(labels):
    m = pm.make_pu_masks(labels, rates=(0.5,), seeds=(0,), mask_val=True)
    assert pm.check_masks(m, labels, mask_val=True) == []
    v = m[m.split == "val"]
    assert int((v.s_observed == 1).sum()) == 5 and (m[m.split == "test"].pu_role == "eval").all()


def test_check_masks_detects_tampering(labels):
    m = pm.make_pu_masks(labels, rates=(0.5,), seeds=(0,))
    bad = m.copy()
    be_train = bad.index[(bad.split == "train") & bad.sample_id.str.contains("_BE")][0]
    bad.loc[be_train, "s_observed"] = 1
    assert pm.check_masks(bad, labels)
    bad2 = m.copy()
    bad2.loc[bad2.index[bad2.split == "test"][0], "s_observed"] = 0
    assert pm.check_masks(bad2, labels)


def test_invalid_rate(labels):
    with pytest.raises(ValueError):
        pm.make_pu_masks(labels, rates=(0.0,))
