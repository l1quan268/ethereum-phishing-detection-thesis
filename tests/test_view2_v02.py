"""Test V02 tren du lieu gia: chay duoc, khong loi, hoc duoc tin hieu ro rang. Can torch."""
import json
import sys
import types

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
from scripts.view2 import v01_build_sequences as v1   # noqa: E402
from scripts.view2 import v02_train_gru as v2         # noqa: E402
from tests.test_view2_v01 import ev_row, FakeBD      # noqa: E402


def make_world(n=240, seed=0):
    rng = np.random.default_rng(seed)
    data, lab = {"train": [], "val": [], "test": []}, []
    for i in range(n):
        y = int(i % 3 == 0)
        split = ["train", "train", "val", "test"][i % 4]
        a = f"0xa{i}"
        evs = []
        for t in range(int(rng.integers(3, 12))):
            if y:   # P: nhan token tu nhieu nguon
                evs.append(ev_row("erc20", f"0xs{rng.integers(1000)}", a, 1000 + t * 50, 10**18, tok="0xt"))
            else:   # BE: gui ETH cho it doi tac, cach xa
                evs.append(ev_row("normal", a, f"0xc{rng.integers(3)}", 1000 + t * 5 * 86400, 10**17))
        sid = f"S{i}"
        data[split].append(({"sample_id": sid, "address": a, "t_star_ts": 10**9}, pd.DataFrame(evs)))
        lab.append({"sample_id": sid, "group_id": i, "split": split, "y_true": y, "age_bucket": "<1d"})
    return FakeBD(data), pd.DataFrame(lab)


def test_v02_end_to_end(tmp_path, monkeypatch):
    bd, lab = make_world()
    arrays, index, spec = v1.build_set(bd, max_len=16, min_method_count=1)
    d = tmp_path / "view2" / "extended_dup1" / "set_A"
    d.mkdir(parents=True)
    np.savez_compressed(d / "view2_sequences.npz", **arrays)
    index.to_csv(d / "view2_index.csv", index=False)
    (d / "view2_spec.json").write_text(json.dumps(spec))

    def load_pu_view(s, label_rate, seed):
        rng = np.random.default_rng(seed)
        m = lab[["sample_id", "split", "y_true"]].copy()
        keep = rng.random(len(m)) < label_rate
        m["s_observed"] = ((m.split == "train") & (m.y_true == 1) & keep).astype(int)
        return m

    pkg = types.ModuleType("src.benchmark"); mod = types.ModuleType("src.benchmark.pu_masks")
    mod.load_pu_view = load_pu_view; mod.load_eval_labels = lambda s: lab
    monkeypatch.setitem(sys.modules, "src.benchmark", pkg)
    monkeypatch.setitem(sys.modules, "src.benchmark.pu_masks", mod)

    rep = tmp_path / "rep"
    v2.main(["--set", "A", "--label-rates", "1.0,0.5", "--seeds", "0", "--max-epochs", "15",
             "--data-dir", str(tmp_path / "view2"), "--report-dir", str(rep)])
    R = pd.read_csv(rep / "v02_extended_dup1_A.csv")
    assert set(zip(R.c, R.loss)) == {(1.0, "pn"), (0.5, "pn"), (0.5, "nnpu")}   # c = 1 khong chay nnPU
    assert (R[R.c == 1.0].prior == 0).all() and (R[R.c == 0.5].prior > 0).all()
    assert R.roc_auc.min() > 0.9                                                 # tin hieu ro -> hoc duoc
    assert (rep / "v02_extended_dup1_A_summary.csv").exists()
    G = pd.read_csv(rep / "v02_extended_dup1_A_groups.csv")
    assert {"age_bucket", "len_bin"} <= set(G.group_type)
    P = pd.read_csv(d / "preds" / "predictions.csv")
    assert len(P) == len(index) * 3 and P.score.notna().all()


def test_nnpu_loss_nonnegative_branch():
    z = torch.tensor([5.0, -5.0, -5.0, -5.0], requires_grad=True)
    s = torch.tensor([1, 0, 0, 0])
    l, back = v2.pu_loss(z, s, "nnpu", prior=0.9)        # P diem cao, U diem thap -> phan am < 0 -> buoc nguoc
    assert back and l.item() > 0
    l2, back2 = v2.pu_loss(z, s, "pn", prior=0.9)
    assert not back2
