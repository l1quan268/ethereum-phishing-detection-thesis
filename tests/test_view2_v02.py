"""Test V02 tren du lieu gia: chay duoc, khong loi, hoc duoc tin hieu ro rang. Can torch."""
import json
import sys
import types

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
from src.view2_sequence import v01_build_sequences as v1   # noqa: E402
from src.view2_sequence import v02_train_gru as v2         # noqa: E402
from tests.test_view2_v01 import ev_row, FakeBD      # noqa: E402
import src.fusion.dataset  # noqa: E402,F401  nap that truoc khi test thay src.benchmark bang module gia
import src.fusion.trainer  # noqa: E402,F401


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
    assert (R[R.c == 1.0].prior == 0).all() and (R[R.loss == "nnpu"].prior > 0).all()
    assert (R[R.loss == "pn"].pn_weight == "count").all() and (R[R.loss == "nnpu"].pn_weight == "-").all()
    assert (R[R.loss == "nnpu"].prior_mode == "formula").all() and (R[R.loss == "pn"].prior_mode == "none_pn").all()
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


def test_pn_loss_count_and_balanced():
    import torch.nn.functional as F
    z = torch.tensor([2.0, -1.0, 0.5, -3.0])
    s = torch.tensor([1, 0, 0, 0])
    l_cnt, _ = v2.pu_loss(z, s, "pn", prior=0.0)                       # mac dinh count = BCE theo mau
    assert torch.isclose(l_cnt, F.binary_cross_entropy_with_logits(z, s.float()))
    l_bal, _ = v2.pu_loss(z, s, "pn", prior=0.0, pn_weight="balanced", pos_weight=3.0)
    assert torch.isclose(l_bal, F.binary_cross_entropy_with_logits(z, s.float(), pos_weight=torch.tensor([3.0])))
    with pytest.raises(ValueError):
        v2.pu_loss(z, s, "pn", prior=0.0, pn_weight="x")


def test_random_split_reads_shared_file(tmp_path, monkeypatch):
    from src.benchmark import pu_masks as real_pu
    bd, lab = make_world()
    arrays, index, spec = v1.build_set(bd, max_len=16, min_method_count=1)
    d = tmp_path / "view2" / "extended_dup1" / "set_A"
    d.mkdir(parents=True)
    np.savez_compressed(d / "view2_sequences.npz", **arrays)
    index.to_csv(d / "view2_index.csv", index=False)
    sp_dir = tmp_path / "splits" / "set_A"
    sp_dir.mkdir(parents=True)
    rng = np.random.default_rng(5)
    shared = {}
    for k in (0, 1):
        g = lab.group_id.unique()
        lab_g = dict(zip(g, rng.choice(["train", "train", "val", "test"], len(g))))
        shared[k] = lab.assign(split=lab.group_id.map(lab_g))[["sample_id", "split"]]
        shared[k].to_csv(sp_dir / f"random_seed{k}.csv", index=False)
    pkg = types.ModuleType("src.benchmark"); mod = types.ModuleType("src.benchmark.pu_masks")
    mod.load_pu_view = lambda *x, **k: None; mod.load_eval_labels = lambda s: lab
    mod.make_pu_masks = real_pu.make_pu_masks
    monkeypatch.setitem(sys.modules, "src.benchmark", pkg)
    monkeypatch.setitem(sys.modules, "src.benchmark.pu_masks", mod)
    rep = tmp_path / "rep"
    v2.main(["--set", "A", "--label-rates", "0.5", "--seeds", "0,1", "--max-epochs", "3", "--split", "random",
             "--data-dir", str(tmp_path / "view2"), "--report-dir", str(rep), "--splits-dir", str(tmp_path / "splits"),
             "--samples-dir", str(tmp_path)])
    R = pd.read_csv(rep / "v02_extended_dup1_A_random.csv")
    assert set(R.split_source) == {"random_seed0.csv", "random_seed1.csv"}
    assert set(R.cutoff) == {"random_seed0", "random_seed1"}
    assert (R[R.loss == "nnpu"].nnpu_batching == "stratified").all()
    P = pd.read_csv(d / "preds_random" / "predictions.csv")
    for k in (0, 1):
        got = P[(P.seed == k) & (P.loss == "pn")].set_index("sample_id").split
        exp = shared[k].set_index("sample_id").split
        assert (got.sort_index() == exp.loc[got.index].sort_index()).all()   # dung split cua file chung


def test_random_group_split_keeps_groups_and_sizes():
    idx = pd.DataFrame({"sample_id": [f"S{i}" for i in range(300)],
                        "group_id": [i // 3 for i in range(300)],
                        "split": ["train"] * 150 + ["val"] * 60 + ["test"] * 90})
    sp = v2.random_group_split(idx, seed=0)
    d = idx.assign(new=sp)
    assert (d.groupby("group_id").new.nunique() == 1).all()            # khong tach nhom
    cnt = d.new.value_counts()
    assert abs(cnt["train"] - 150) <= 3 and abs(cnt["val"] - 60) <= 3
    assert not (sp == idx.split.values).all()                          # thuc su xao tron
    y = np.array([1, 0, 0] * 100)
    s = v2.resample_labels(y, sp, 0.5, seed=0)
    assert s[sp != "train"].sum() == 0 and s.sum() == round(0.5 * ((sp == "train") & (y == 1)).sum())


def test_v02_random_split_and_rq_tables(tmp_path, monkeypatch):
    bd, lab = make_world()
    arrays, index, spec = v1.build_set(bd, max_len=16, min_method_count=1)
    d = tmp_path / "view2" / "extended_dup1" / "set_A"
    d.mkdir(parents=True)
    np.savez_compressed(d / "view2_sequences.npz", **arrays)
    index.to_csv(d / "view2_index.csv", index=False)
    pkg = types.ModuleType("src.benchmark"); mod = types.ModuleType("src.benchmark.pu_masks")

    def load_pu_view(s, label_rate, seed):
        m = lab[["sample_id", "split", "y_true"]].copy()
        m["s_observed"] = ((m.split == "train") & (m.y_true == 1)).astype(int)
        return m
    mod.load_pu_view = load_pu_view; mod.load_eval_labels = lambda s: lab
    monkeypatch.setitem(sys.modules, "src.benchmark", pkg)
    monkeypatch.setitem(sys.modules, "src.benchmark.pu_masks", mod)
    pd.DataFrame({"sample_id": lab.sample_id, "t_star_ts": 1712000000 + (lab.group_id % 3) * 2700000}).to_csv(
        tmp_path / "samples_A.csv", index=False)
    rep = tmp_path / "rep"
    common = ["--set", "A", "--label-rates", "1.0,0.5", "--seeds", "0,1", "--max-epochs", "5",
              "--data-dir", str(tmp_path / "view2"), "--report-dir", str(rep), "--samples-dir", str(tmp_path)]
    v2.main(common)
    v2.main(common + ["--split", "random", "--splits-dir", str(tmp_path / "no_splits")])   # khong co file -> lui ve chia noi bo
    assert (rep / "v02_extended_dup1_A_months.csv").exists()
    assert (rep / "v02_extended_dup1_A_random.csv").exists() and (d / "preds_random" / "predictions.csv").exists()
    from src.view2_sequence import v04_rq_tables as v4
    v4.main(["--report-dir", str(rep)])
    rq = rep / "rq"
    t1 = pd.read_csv(rq / "rq1" / "rq1_temporal_vs_random_extended_dup1.csv")
    t2 = pd.read_csv(rq / "rq2" / "rq2_pn_vs_nnpu_extended_dup1.csv")
    assert (rq / "README.md").exists() and (rq / "rq1" / "months_extended_dup1_A.csv").exists()
    assert (rq / "rq2" / "summary_extended_dup1_A_random.csv").exists()
    assert set(t1.c) == {1.0, 0.5} and (t1.n_seeds == 2).all()
    assert set(t2.split_mode) == {"temporal", "random"} and (t2.c == 0.5).all()


def test_best_threshold_rules():
    import numpy as np
    from src.view2_sequence.v02_train_gru import best_threshold, f1_bin
    rng = np.random.default_rng(0)
    y = (rng.random(400) < 0.3).astype(int)
    p = np.clip(0.35 * y + rng.random(400) * 0.65, 0, 1)
    t_m, t_p = best_threshold(y, p, "macro_f1"), best_threshold(y, p, "f1_p")
    mf1 = lambda t: (f1_bin(y, (p >= t).astype(int)) + f1_bin(1 - y, (p < t).astype(int))) / 2
    assert mf1(t_m) >= mf1(t_p) - 1e-12
    assert f1_bin(y, (p >= t_p).astype(int)) >= f1_bin(y, (p >= t_m).astype(int)) - 1e-12


def test_view2_sequence_encoder_shape_grad_and_empty():
    from torch.utils.data import DataLoader
    from src.view2_sequence.encoder import TOKENS, View2Dataset, View2SequenceEncoder, collate_fn

    n, max_len = 4, 8
    vocab = {k: 6 for k in TOKENS}
    rng = np.random.default_rng(7)
    data = {k: np.zeros((n, max_len), dtype=np.int32) for k in TOKENS}
    mask = np.zeros((n, max_len), dtype=np.uint8)
    # Mau 0, 1, 2 co du lieu; mau 3 rong hoan toan (seq_len == 0)
    for i, slen in enumerate([3, 5, 2, 0]):
        if slen > 0:
            for k in TOKENS:
                data[k][i, :slen] = rng.integers(1, 6, size=slen)
            mask[i, :slen] = 1
    data["mask"] = mask
    index = pd.DataFrame({"sample_id": ["S0", "S1", "S2", "S3"]})

    # Can chinh theo thu tu sample_id dao nguoc (dua mau rong S3 len dau)
    ds = View2Dataset(data, index, sample_ids=["S3", "S1", "S0"], labels=[0, 1, 0])
    batch = next(iter(DataLoader(ds, batch_size=3, shuffle=False, collate_fn=collate_fn)))
    assert batch["sample_id"] == ["S3", "S1", "S0"]
    assert batch["mask"].shape == (3, 5)
    assert batch["has_v2"].tolist() == [False, True, True]

    enc = View2SequenceEncoder(vocab, emb=16, hidden=64, dropout=0.0)
    h2 = enc(batch["x"], batch["mask"])
    assert h2.shape == (3, 64)
    assert torch.isfinite(h2).all()

    loss = h2[batch["has_v2"]].pow(2).mean()
    loss.backward()
    assert enc.gru.weight_ih_l0.grad is not None
    assert enc.gru.weight_ih_l0.grad.abs().sum().item() > 0
