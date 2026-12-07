<!-- File: PROGRESS.md -->
# Thesis Project Progress

> **Thesis:** Learning Unified Graph Representations for Ethereum Phishing Detection under Incomplete Labels and Temporal Shifts  
> **Updated:** 2026-12-07  
> **Overall status:** Completed **Benchmark & PU Masks** (Sets A/B/C), **View 1** (`src/view1_account/`), **17-month EDA & Shared Splits** (`data/processed/splits/`), **View 2** (`src/view2_sequence/` with `View2SequenceEncoder` & `--split-file`), and the **end-to-end Fusion framework** (`src/fusion/` supporting all 7 ablation combos + PN/nnPU). All **23/23 unit tests pass**, and Set A smoke test (`combos 1, 2, 12`) succeeded. Next: integrate **View 3** and run the full **RQ1–RQ3** experiment matrix.

Setup and step-by-step reproduction: [`README.md`](README.md), Sections 4–5.

---

## 1. Milestones

### 1.1. Contract-level phase (closed)

| # | Item | Status | Result |
|:---:|---|:---:|---|
| 1 | SIGMETRICS 2025 data audit | ✅ | 37,654 contracts, 211,319 transactions, 35 keywords; `reports/audit/dataset_audit.md` |
| 2 | Label schema and 3-view specification | ✅ | `configs/label_schema.csv`, `docs/three_views_spec.md` |
| 3 | On-chain collection plan | ✅ | `docs/data_collection_plan.md` |
| 4–9 | Etherscan pipeline, pilot 10 P + 10 U, point-in-time filtering | ✅ | 2,965 clean transactions before cutoff; `reports/pilot/` |
| 10 | View 1 pilot 20 (32 features) | ✅ | `src/build_view1.py`, `tests/test_view1.py` |
| 11 | Scale up to 400 contracts | ⏸️ Replaced | Replaced by the 6,141 DaaS P accounts |
| 12 | View 2 pilot 20 | ✅, stopped by criterion | P sequences have median 1, max 2 transactions → stop criterion triggered (median ≤ 3) |

### 1.2. Account-level phase (in progress)

| # | Item | Status | Result |
|:---:|---|:---:|---|
| 13 | Choose account-level label source | ✅ | DaaS: 56 operators + 6,087 affiliates; authors manually checked 44.8% of transactions, no false positives found. SIGMETRICS used only for cross-checking (1,209/1,910 profit-sharing contracts overlap; 6/6 flow-derived addresses match DaaS roles) |
| 14 | Run-evidence infrastructure | ✅ | `scripts/run.py` saves `stdout.txt` + `meta.json` to `reports/runs/`; conventions in `reports/README.md`; `tests/test_evidence_scripts.py` |
| 15 | **S00–S03**: download DaaS, filter EOAs, collect histories, `evidence_time` | ✅ (2026-10-28/29) | 6,141 P accounts (210 with EIP-7702 code, 2 contracts removed); 6,141/6,141 have `evidence_time` |
| 16 | **S04–S07**: statistics and data checks | ✅ (2026-10-29) | See Section 2 |
| 17 | Benchmark design (t\*, Δ, sets A/B/C, T1/T2, U sampling) | ✅ Agreed | See Section 3 |
| 18 | **Benchmark & PU Masks**: `dataset_loader.py`, `pu_masks.py`, SHA-256 audit | ✅ | Completed for Sets A, B, C (`samples_{A,B,C}.csv` SHA-256 frozen; shared `pu_masks.csv`) |
| 19 | **View 1** (`src/view1_account/`) | ✅ | 62 features (`spec.py`: `full` & `no_age_rec`), `Preprocessor`, LR & XGBoost baselines |
| 20 | **17-month EDA & Shared Splits** (RQ1) | ✅ (2026-12-07) | `scripts/benchmark/eda_17months.py` + `build_shared_splits.py` generated 4 temporal cutoffs (`cut_2023_10_2024_01`, `cut_2023_11_2024_02`, `temporal_default`, `cut_2024_03_2024_05`) and 3 group-isolated `random_seed0/1/2.csv` files in `data/processed/splits/set_<X>/` |
| 21 | **View 2** (`src/view2_sequence/`) | ✅ (2026-12-07) | `v01_build_sequences.py` supports `--split-file`/`--split-col` (fits vocab/quantiles on `train` only), extracted `View2SequenceEncoder` & `View2Dataset` to `src/view2_sequence/encoder.py`, updated `v02_train_gru.py` |
| 22 | **Fusion Framework** (`src/fusion/`) | ✅ (2026-12-07) | `encoders.py` (`View1MLPEncoder` `no_age_rec`, `View2SequenceEncoder`, `View3GraphEncoder` slot), `model.py` (`AttentionFusion` with `view_mask` for all 7 combos `1, 2, 3, 12, 13, 23, 123`, enforcing `alpha_2=0` when `has_v2=False`), `trainer.py` (PN & nnPU with $\pi_U = \frac{(1-c)\pi}{1-c\pi}$), `evaluator.py` (PR-AUC, ROC-AUC, raw 10-bin ECE, Brier at `t_val` & `0.5`), `train_fusion.py` (dynamic `make_pu_masks` for `--split-file`, saves `alpha_v1/v2/v3`) |
| 23 | **Tests & Smoke test** | ✅ (2026-12-07) | **23/23 tests pass** (`test_fusion.py`, `test_view2_v01.py`, `test_view2_v02.py`, `test_shared_splits.py`); Set A smoke test (`combos 1, 2, 12`, `temporal_default`) passed |
| 24 | Integrate **View 3** & run full **RQ1–RQ3** | ⬜ | Pending View 3 encoder/embeddings and full experiment matrix execution |

---

## 2. Results of S00–S07

Source: `reports/daas/*.csv`, `reports/runs/`.

**S00:** DaaS dataset at commit `fcbd9db2…`, with 56 / 6,087 / 1,910 / 87,077 lines. File sizes on Windows are larger than the original because git converts line endings to CRLF; line counts are unchanged.

**S01:** 1,910/1,910 profit-sharing contracts created between Feb 2023 and Apr 2025. Two peaks: Dec 2023–Jan 2024 and Dec 2024–Mar 2025.

**S02:** 6,143 addresses → 5,931 EOAs + 210 EOAs with EIP-7702 code + 2 contracts (removed).

**S03:** 6,141/6,141 accounts have `evidence_time`. Source of the evidence transaction: internal 3,146, ERC-20 2,985, normal 10. Median 55 events per account. The final run was almost entirely served from cache (1,513 network calls, 17,580 cache hits).

**S04:**

| # transactions before `evidence_time` | 0 | 1–2 | 3–9 | 10–99 | 100+ |
|---|---|---|---|---|---|
| # accounts | 3,225 | 1,006 | 838 | 901 | 171 |

Cumulative `evidence_time`: 51.6% by end of Mar 2024 and 80.7% by end of Sep 2024.

**S05 (2,916 accounts with history):** the first transaction is always incoming (token 55.2%, ETH 44.8%). 31.4% of accounts show all activity types; 27.6% only receive tokens. Frequent functions: `approve`, `transfer`, `execute`, `swap`, `setApprovalForAll`. **Unverified** hypothesis: the "token-only" group may be proceeds of earlier phishing not covered by the DaaS list.

**S06:**

| Δ | % profit-sharing tx still after t\* | Median per account | % accounts already "finished" |
|---|---|---|---|
| 1 hour | 95.1 | 75 | 26.2 |
| **1 day** | **89.8** | **60** | **33.2** |
| 7 days | 70.7 | 20 | 47.1 |
| 30 days | 38.8 | 0 | 67.7 |

→ Keep Δ = 1 day as the main setting. Operators stay active much longer (median 33 days, 964 profit-sharing transactions) than affiliates (9 days, 4 transactions).

**S07:** 1,499 accounts (all single-use, 46.5% of that group) have no transactions left before t\* after removing profit-sharing transactions → **set B has 4,642 P accounts**.

**Note on evidence:** every run recorded `git_dirty: true` because of a bug in `scripts/run.py` (the newly created `reports/runs/` folder counts as a change). All runs share commit `b012964c`, so the code is still traceable. The fix is part of item 18. Failed runs (interrupted, missing pandas) are kept as process evidence.

---

## 3. Agreed design

| Set | Δ | P accounts | Purpose |
|---|---|---|---|
| A | 1 day | 6,141 | Main |
| B | 1 day, all profit-sharing tx before t\* removed for P and U, in all 3 views | 4,642 | Label-circularity check |
| C | 0 | 2,916 (≥ 1 transaction before `evidence_time`) | Detection before the first phishing event |

- **Split** by month of t\*: T1 = 2024-04-01, T2 = 2024-10-01, shared by A, B, C.

  | Split | Period | # P (set A) |
  |---|---|---:|
  | Train | up to end of Mar 2024 | 3,169 |
  | Validation | Apr 2024 – Sep 2024 | 1,784 |
  | Test | Oct 2024 – Apr 2025 | 1,188 |

  (Counted by month of `evidence_time`; S08 will recompute exact counts.)
- **U set:** random user accounts not in DaaS, sampled backwards from each P account's t\* (24-hour window before t\*), given the same t\* and split. For now, one collection method (Etherscan API). Start with k = 2; later k = 10 (keeping the first 2).
- **Common rules:** keep accounts with ≥ 1 transaction before t\*; identical processing for P and U; no label-derived or current-state features.
- **Research questions** (details: [`docs/RESEARCH_DESIGN_VI.md`](docs/RESEARCH_DESIGN_VI.md)):
  - **RQ1 – Temporal generalization:** random vs chronological split, same features and model.
  - **RQ2 – Incomplete labels:** PN vs nnPU, same encoder and dataset, several missing-label levels, especially out-of-time.
  - **RQ3 – Unified multi-view representation:** View 1, View 2, View 3 vs fusion under the same protocol.

---

## 4. Collaboration Workflow & Merge Notes for View 1 Partner

* **Preserve raw benchmark files:** Never modify `samples_{A,B,C}.csv` (`dataset_loader.py` enforces SHA-256 verification). All new split scenarios must be read from `data/processed/splits/set_<X>/` (`random_seed0/1/2.csv` and the 4 temporal cutoff files).
* **Align LR/XGB Baselines (RQ1):** When re-running `src/view1_account/train_baselines.py` for RQ1 comparison, read the shared splits from `random_seed0/1/2.csv` and the 4 temporal files in `data/processed/splits/set_<X>/` instead of generating internal random splits.
* **View 1 Interface in Fusion:** `src/fusion/` uses `Preprocessor(no_age_rec, mode="linear")` fitted strictly on `train` + `View1MLPEncoder` returning `[B, 64]` via `LayerNorm(64)`. If View 1 features or MLP are updated, preserve the `[B, 64]` output contract.

### Next steps

1. Partner confirms the **7 protocol items** in Section 8 of `De_xuat_thong_nhat_RQ1_RQ2_RQ3_Fusion123.md`.
2. Run `src/fusion/train_fusion.py` smoke test on **Set A** (`combos 1, 2, 12` on `temporal_default` and `random_seed0`).
3. Integrate **View 3** (via `--v3-npz` or by replacing `View3GraphEncoder` with GCN/GAT).
4. Run the full **RQ1 $\rightarrow$ RQ2 $\rightarrow$ RQ3** experiment matrix and generate summary tables/figures.

---

## 5. Known risks

| Risk | Mitigation |
|---|---|
| Label circularity (inputs contain the transactions used for labeling) | Set B |
| "Young account" shortcut (68% of P accounts have `gap_days` < 1 day) | Compare P/U account age; add an age-matched U variant |
| P accounts have shorter histories than U | Report by history-length subgroup |
| Accounts from the same phishing group in both train and test | Additional group-based split (grouped by operator) |
| Single phishing type (DaaS; over 80% of affiliates belong to Angel and Inferno) | State the scope of conclusions clearly |
| DaaS labels propagate from a seed set; the SCAR assumption does not hold | Acknowledge as a limitation |
| `evidence_time` is a behavior time, not a detection time | Describe it as the latest possible start |