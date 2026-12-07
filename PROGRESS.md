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
| 23 | **Tests & Smoke test** | ✅ (2026-12-07) | **23/23 tests pass** (`test_fusion.py`, `test_view2_v01.py`, `test_view2_v02.py`, `test_shared_splits.py`); Set A smoke tests (`temporal_default` & `random_seed0`) passed |
| 24 | Integrate **View 3** & run full **RQ1–RQ3** | ⬜ | Pending View 3 encoder/embeddings and full experiment matrix execution |

---

## 2. Latest Results: Task 1–3 (2026-12-07)

### Task 1 – 17-Month EDA & Shared Splits (`RQ1`)
* **17-month EDA (`2023-03` – `2024-07`):** Ran `scripts/benchmark/eda_17months.py` on Sets A, B, C ([eda_17months.md](reports/benchmark_daas/eda_17months.md)).
  * `2023-12`: `method_id` overlap drops from `91–96%` to **`77.7%`** (22.3% unseen methods).
  * `2024-01`: sample volume peaks (`581` accounts) and `KS(share_erc20)` jumps to **`0.1497`**.
* **Shared Splits (preserving `samples_*.csv`):** Ran `scripts/benchmark/build_shared_splits.py`, generating 7 files/set in `data/processed/splits/set_{A,B,C}/` ([shared_splits_summary.csv](reports/benchmark_daas/shared_splits_summary.csv)): `random_seed0/1/2.csv` (0 group overlap) + 4 temporal cutoffs (`cut_2023_10_2024_01`, `cut_2023_11_2024_02`, `temporal_default`, `cut_2024_03_2024_05`).
* **View 2 Sequences (`v01_build_sequences.py`):** Built Set A for `temporal_default` (`3,299 / 1,561 / 1,723`), `cut_2023_10_2024_01` (`2,073 / 1,226 / 3,284`), and `random_seed0` (`3,287 / 1,574 / 1,722`), `0.0%` empty sequences.

### Task 2 – View 2 Encoder Refactor & View 1 Build
* Extracted `View2SequenceEncoder` (`[B, 64]` via `LayerNorm(64)`), `View2Dataset`, and `collate_fn` (returning `has_v2`) into `src/view2_sequence/encoder.py`; updated `v02_train_gru.py`.
* Built View 1 Set A (`src.view1_account.build_features --sets A`): **6,583 samples × 62 features** (`data/processed/view1/set_A/features.parquet`, `[OK]`).

### Task 3 – `src/fusion/` Framework & Set A Smoke Tests (`fixed_epochs=2`, `seed=0`)
* Fixed `train_fusion.py` to compute dynamic `make_pu_masks()` when `--split-file` is provided, and saved attention weights `alpha_v1/v2/v3`.
* Unit tests: **23/23 passed** (`tests/test_fusion.py`, `test_view2_v01.py`, `test_view2_v02.py`, `test_shared_splits.py`).
* **Set A smoke test results:**
  * `temporal_default` (`combos 1, 2, 12`, `c=1.0, 0.5`, `pn/nnpu`): `combo=12 c=1.0 pn` achieved PR-AUC **`0.954`**, Macro-F1(`t_val`) **`0.911`** ([fusion_A_temporal_default.csv](reports/fusion/fusion_A_temporal_default.csv)).
  * `random_seed0` (`combo=12`, `c=1.0`, `pn`): achieved PR-AUC **`0.959`**, Macro-F1(`t_val`) **`0.926`** ([fusion_A_random_seed0.csv](reports/fusion/fusion_A_random_seed0.csv)).

---

## 3. 17-Month Dataset EDA Methodology, Results & Analysis

> **Script, Figures & Reports:** `scripts/benchmark/eda_17months.py` · `plot_eda_17months.py` · [`eda_17months.md`](reports/benchmark_daas/eda_17months.md) · [`eda_17months_overview.png`](reports/benchmark_daas/figures/eda_17months_overview.png) · [`eda_17months_cutoffs.png`](reports/benchmark_daas/figures/eda_17months_cutoffs.png)

### 3.1. Methodology
Across all 17 months (`2023-03` – `2024-07`) of Sets A (6,583 samples), B (5,011), and C (2,366) loaded via `load_benchmark()`, we measure three metric groups per `t*` month and per candidate `(Train, Test)` split:
1. **Monthly sample distribution:** `P` and `BE` counts, `p_rate`, and cumulative percentage (`cum_pct`).
2. **Vocabulary overlap & unseen rate (`method_id`, `token_address`):** fraction of methods/tokens in month $m$ already observed in `[2023-03 .. m-1]`, measured both by unique vocabulary (`vocab`) and by event volume (`ev`).
3. **Behavioral distribution shift (`PSI`, `KS`):** Population Stability Index (`PSI`) on `n_events` and Kolmogorov–Smirnov (`KS`) on `share_erc20`, `share_internal`, and `n_events` against the early baseline (`2023-03` – `2023-05`), as well as between `Train` and `Test` for each candidate cutoff.

### 3.2. Results & Quantitative Analysis

![17-Month EDA Overview on Set A](reports/benchmark_daas/figures/eda_17months_overview.png)

* **Panel A – Monthly Sample Distribution (`n_p`, `n_be`):** Counts `P` and `BE` accounts by `t*` month. `2023-03..05` covers only 8.7% of the dataset (42–352 samples/month), then grows steadily to a peak of **`581` samples** in **`2024-01`** (with P/BE ratio staying near ~34.8% by construction).
* **Panel B – Prior-Month Feature Overlap (`method_overlap`, `token_overlap`):** For each month $m$, measures the fraction of `method_id` calls and ERC-20 `token_address`es already seen in `[2023-03 .. m-1]`. Event-weighted `method_id` overlap stays at `91–96%` from `2023-06` to `2023-11`, then drops sharply to **`77.7%`** in **`2023-12`** (22.3% unseen contract functions, signaling a shift in drainer/contract tooling).
* **Panel C – Behavioral Distribution Shift (`KS(share_erc20)`, `PSI(n_events)`):** Compares each month's behavioral distribution against the early baseline (`2023-03..05`):
  * **`KS(share_erc20)`** (max distance between empirical CDFs of ERC-20 share) jumps from `0.066` (`2023-12`) to **`0.150`** (`2024-01`) and stays elevated through Q1/2024 (`0.115–0.131`), indicating a clear shift toward ERC-20 activity in early 2024.
  * **`PSI(n_events)`** (Population Stability Index on per-account event counts) rises from `0.01–0.08` to **`0.10–0.15`** in `2024-04..07` on Set A (and up to `0.164–0.293` between Train and Test on Set C), confirming activity-volume drift in late 2024.

### 3.3. Proposed Temporal Cutoffs for RQ1 (replacing fixed 50/30/20)

![Selected Temporal Cutoff Scenarios on Set A](reports/benchmark_daas/figures/eda_17months_cutoffs.png)

| Scenario | `T1` (Val) | `T2` (Test) | Set A Split (Tr / Va / Te) | `token` Overlap (Te $\cap$ Tr) | `PSI(n_events)` A / C | Analytical Purpose |
|---|---|---|---:|---:|---:|---|
| `cut_2023_10_2024_01` | `2023-10` | `2024-01` | 31.5% / 18.6% / 49.9% | 67.4% | 0.034 / **0.293** | **Long-horizon** generalization (7m train, test across all of 2024) |
| `cut_2023_11_2024_02` | `2023-11` | `2024-02` | 37.2% / 21.7% / 41.1% | 69.3% | 0.029 / **0.293** | Cut right before the `2023-12` `method_id` shift |
| `temporal_default` | `2024-01` | `2024-04` | 50.1% / 23.7% / 26.2% | 74.2% | 0.016 / 0.164 | Benchmark v1 **default** (full 2023 train, Q1/2024 val, Q2–Q3/2024 test) |
| `cut_2024_03_2024_05` | `2024-03` | `2024-05` | 65.8% / 15.0% / 19.2% | 79.8% | 0.030 / 0.179 | **Expanded-history** setting (12m train, final 3m test) |

**Why these 4 scenarios?**  
The 17-month timeline exhibits two clear regime breakpoints: **`2023-12`** (`method_id` overlap drops to `77.7%`, 22.3% unseen methods) and **`2024-01`** (peak 581 samples, `KS(share_erc20)` jumps to `0.150`). Positioning `T1`/`T2` around these breakpoints tests four distinct difficulty levels:
* **`cut_2023_10_2024_01` (Hardest long-horizon test):** Trains only on the first 7 months of 2023 (prior to both shifts) and tests across all of 2024 (~50% of data, ~33% unseen token volume).
* **`cut_2023_11_2024_02` (Captures `2023-12` in Val):** Places the `2023-12` method shift inside `Val` (`2023-11..2024-01`) and tests from `2024-02` onward to check whether calibrating/stopping across the breakpoint helps.
* **`temporal_default` (`2024-01` / `2024-04` — Balanced primary split):** Trains on full 2023 (~50%), validates on Q1/2024 (ERC-20 shift), and tests on Q2–Q3/2024; serves as the main split for RQ2 & RQ3.
* **`cut_2024_03_2024_05` (Expanded-history setting):** Trains on 12 months (~80% token overlap) and tests on the final 3 months (`2024-05..07`) to measure performance recovery when retraining with recent data.

---

## 4. Collaboration Workflow & Merge Notes for View 1 Partner

* **Preserve raw benchmark files:** Never modify `samples_{A,B,C}.csv` (`dataset_loader.py` enforces SHA-256 verification). All new split scenarios must be read from `data/processed/splits/set_<X>/` (`random_seed0/1/2.csv` and the 4 temporal cutoff files).
* **Align LR/XGB Baselines (RQ1):** When re-running `src/view1_account/train_baselines.py` for RQ1 comparison, read the shared splits from `random_seed0/1/2.csv` and the 4 temporal files in `data/processed/splits/set_<X>/` instead of generating internal random splits.
* **View 1 Interface in Fusion:** `src/fusion/` uses `Preprocessor(no_age_rec, mode="linear")` fitted strictly on `train` + `View1MLPEncoder` returning `[B, 64]` via `LayerNorm(64)`. If View 1 features or MLP are updated, preserve the `[B, 64]` output contract.

### Next steps

1. Partner confirms the **7 protocol items** in Section 8 of `De_xuat_thong_nhat_RQ1_RQ2_RQ3_Fusion123.md`.
2. ~~Run `src/fusion/train_fusion.py` smoke test on **Set A** (`combos 1, 2, 12` on `temporal_default` and `random_seed0`).~~ ✅ **Done (2026-12-07)**.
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