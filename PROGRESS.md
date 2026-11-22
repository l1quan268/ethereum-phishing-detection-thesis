<!-- File: PROGRESS.md -->
# Thesis Project Progress

> **Thesis:** Learning Unified Graph Representations for Ethereum Phishing Detection under Incomplete Labels and Temporal Shifts  
> **Updated:** 2026-11-22  
> **Overall status:** Moved to the **account level** with DaaS labels (IMC 2025). Data pipeline **S00–S07** is done: 6,141 P accounts, full transaction histories, `evidence_time`, and data checks. **Currently preparing the U set** (S08 and S09 are written but not yet in the repo). The three account-level views and baselines are not built yet.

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
| 18 | **S08** (split counts) and **S09** (U sampling) | 🟡 Written and tested offline, **not yet in the repo, not yet run** | Includes fixes to `src/view2/etherscan_client.py` and `scripts/run.py` |
| 19 | S10–S13: U histories, merge and cut, View 1, View 2 | ⬜ | |
| 20 | View 1 / View 2 baselines | ⬜ | |
| 21 | View 3, fusion, nnPU vs PN, calibration, evaluation | ⬜ | |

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

## 4. Next steps (in order)

1. **Add S08 and S09 to the repo**, together with the fixes to `scripts/run.py` and `src/view2/etherscan_client.py`; run tests; commit.
2. **Run S08** to get per-split counts for sets A and C (no API calls).
3. **Pilot S09** with 20 P accounts (`--limit-p 20 --k 2`), check the output, then run all of set A with k = 2 (about 25,000 API calls).
4. **Write S10**: collect U histories exactly like P, with a heavy-account exclusion rule applied to both P and U.
5. **Write S11**: `samples.csv` + transactions cut at t\* for sets A, B, C.
6. **Write S12, S13**: account-level View 1 features; View 2 sequences (drop `is_pre_deploy`, add `is_new_counterparty`, `log_cum_net_eth`).
7. **Baselines**: LR / XGBoost on View 1, GRU on View 2; random vs temporal split.
8. View 3, 3-view fusion, nnPU vs PN, probability calibration, evaluation per set A/B/C and per subgroup (role, history length).

**Repo cleanup:** add `.venv-*/`, `source_dump.txt`, `daas_results.zip` to `.gitignore` (they currently sit in the repo root and are not ignored).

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