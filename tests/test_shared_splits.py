"""Test sinh split dung chung (random_seed0/1/2 va temporal cutoffs) khong ro ri group_id."""
import numpy as np
import pandas as pd
import pytest

from scripts.benchmark.build_fixed_eval_splits import make_fixed_eval_split
from scripts.benchmark.build_shared_splits import make_random_group_split, make_temporal_split


def _fake_samples():
    rows = []
    months = ["2023-03", "2023-06", "2023-10", "2024-01", "2024-04", "2024-07"]
    for gid in range(12):
        m = months[gid % len(months)]
        sp = "train" if m < "2024-01" else ("val" if m < "2024-04" else "test")
        for j in range(3):  # 1 P + 2 BE cung group_id
            rows.append({
                "sample_id": f"S_{gid}_{j}",
                "group_id": gid,
                "t_star_month": m,
                "split": sp,
                "y_true": 1 if j == 0 else 0,
            })
    return pd.DataFrame(rows)


def test_random_group_split_preserves_groups_and_isolates():
    s = _fake_samples()
    r0 = make_random_group_split(s, seed=0)
    r1 = make_random_group_split(s, seed=1)
    r0_again = make_random_group_split(s, seed=0)

    assert r0["split"].equals(r0_again["split"])
    assert not r0["split"].equals(r1["split"])
    assert (r0.groupby("group_id")["split"].nunique() == 1).all()
    assert r0["split"].value_counts().to_dict() == s["split"].value_counts().to_dict()


def test_temporal_split_boundaries():
    s = _fake_samples()
    t = make_temporal_split(s, "2023-10", "2024-04", "custom")
    assert (t.loc[t["t_star_month"] < "2023-10", "split"] == "train").all()
    assert (t.loc[(t["t_star_month"] >= "2023-10") & (t["t_star_month"] < "2024-04"), "split"] == "val").all()
    assert (t.loc[t["t_star_month"] >= "2024-04", "split"] == "test").all()
    with pytest.raises(ValueError):
        make_temporal_split(s, "2024-04", "2024-01", "bad")


def test_fixed_eval_split_keeps_drop_and_isolates_groups():
    s = _fake_samples()
    f = make_fixed_eval_split(s, "2023-06", "2023-10", "fixed_test", val_start="2024-01", test_start="2024-04")
    assert len(f) == len(s)
    assert set(f["sample_id"]) == set(s["sample_id"])
    assert (f.loc[f["t_star_month"] == "2023-03", "split"] == "drop").all()
    assert (f.loc[f["t_star_month"].isin(["2023-06", "2023-10"]), "split"] == "train").all()
    assert (f.loc[f["t_star_month"] == "2024-01", "split"] == "val").all()
    assert (f.loc[f["t_star_month"].isin(["2024-04", "2024-07"]), "split"] == "test").all()
    assert (f.groupby("group_id")["split"].nunique() == 1).all()
