<!-- File: README.md -->
# Ethereum Phishing Detection under Incomplete Labels & Temporal Shifts

> **Thesis:** Learning Unified Graph Representations for Ethereum Phishing Detection under Incomplete Labels and Temporal Shifts  
> **Team:** Two undergraduate students  
> **Repository:** [https://github.com/l1quan268/ethereum-phishing-detection-thesis.git](https://github.com/l1quan268/ethereum-phishing-detection-thesis.git)  
> **Label sources:** DaaS dataset, ACM IMC 2025 ([DOI: 10.1145/3730567.3764476](https://doi.org/10.1145/3730567.3764476)), the main **account-level** labels; SIGMETRICS 2025 ([DOI: 10.1145/3727138](https://doi.org/10.1145/3727138)), contract-level labels, used only for cross-checking  

> ℹ️ **Status (2026-11-22):** Steps **S00–S07** of the DaaS data pipeline are done: 6,141 positive (P) accounts filtered, full transaction histories collected, `evidence_time` computed, and data checks completed. **The unlabeled set (U), the three account-level views, and model training are not done yet.** Next steps are in [Section 7](#7-next-steps). Detailed progress: [`PROGRESS.md`](PROGRESS.md).

---

## Table of Contents

1. [Problem](#1-problem)
2. [Account-level data design](#2-account-level-data-design)
3. [Repository layout](#3-repository-layout)
4. [Environment setup (Windows)](#4-environment-setup-windows)
5. [Downloading DaaS and reproducing S00–S07](#5-downloading-daas-and-reproducing-s00s07)
6. [Current results](#6-current-results)
7. [Next steps](#7-next-steps)
8. [Tests](#8-tests)
9. [Appendix: contract-level pilot (archived)](#9-appendix-contract-level-pilot-archived)
10. [Citation](#10-citation)

---

## 1. Problem

**Account-level** binary classification: given an Ethereum account at an evaluation time **t\***, use only transactions that happened before t\* to predict whether the account is a phishing account. Two conditions apply:

- **Incomplete labels (PU learning):** we only have confirmed phishing accounts (**P**) and unlabeled accounts (**U**). U may contain undetected phishing accounts, so U is not treated as "benign". We compare **nnPU** against training that treats U as negative (**PN**).
- **Temporal shift:** train on past data, evaluate on future data (out-of-time).

The model uses three views built from **the same set of transactions before t\***, fused with attention:

| View | Input | Encoder |
|---|---|---|
| 1. Account statistics | All transactions before t\*, summarized into a feature vector | MLP |
| 2. Transaction sequence | The 256 transactions closest to t\* | GRU / temporal attention |
| 3. Ego-graph | Direct (1-hop) counterparties, without labels | GCN / GAT |

Metrics: Macro-F1, PR-AUC, phishing-class Recall, ECE, Brier score.

> Why we dropped the contract level: a 20-sample pilot on SIGMETRICS showed that phishing contracts have a median of **1 transaction**, which triggered our pre-registered stop criterion (median ≤ 3). Details in [Section 9](#9-appendix-contract-level-pilot-archived).

---

## 2. Account-level data design

### 2.1. P labels: the DaaS dataset

DaaS (*Drainer-as-a-Service*) is a model in which wallet-drainer toolkits are rented out. Stolen funds are split automatically at a fixed ratio between the **operator** (smaller share) and the **affiliate** (larger share). The dataset identifies **profit-sharing transactions** with three criteria: two transfers, from the same source, with the operator share in {10, 12.5, 15, 17.5, 20, 25, 30, 33, 40}% (§4.3 and §5 of the paper). The authors manually checked 44.8% of transactions and found no false positives.

| File | Count |
|---|---|
| `operator_accounts.log` | 56 |
| `affiliate_accounts.log` | 6,087 |
| `profit_sharing_contracts.log` | 1,910 |
| `profit_sharing_transactions.log` | 87,077 |

Key consequence: **every P account has at least one profit-sharing transaction**, because that is the labeling evidence. This is the source of the "label circularity" risk (Section 2.3).

### 2.2. Time fields

| Field | Definition | Used for | Model input? |
|---|---|---|---|
| `first_seen` | The account's earliest transaction (searched from block 0) | Account age, analysis | Indirectly (age at t\*) |
| `evidence_time` | The account's earliest transaction whose `tx_hash` is in `profit_sharing_transactions.log` | Anchor for t\* | **No** (derived from the label) |
| `gap_days` | `evidence_time − first_seen` (days) | Analysis | No |
| **t\*** | `evidence_time + Δ` for P; each U account inherits the t\* of its matched P | Cut-off for all 3 views; split assignment | No |
| T1, T2 | 2024-04-01, 2024-10-01 | Train / val / test boundaries by month of t\* | No |

`evidence_time` is the first phishing activity **the data can prove**, i.e. the latest possible start of phishing activity, not the time of detection.

### 2.3. Three datasets

| Set | Δ | P accounts | Purpose |
|---|---|---|---|
| **A** | 1 day | 6,141 | Main setting; all experiments |
| **B** | 1 day, **all profit-sharing transactions before t\* removed** for both P and U, in all 3 views | 4,642 (1,499 accounts empty after removal are dropped) | Checks whether the model just "relearns the labeling rule" |
| **C** | 0 | 2,916 (accounts with ≥ 1 transaction before `evidence_time`) | Detection before the first phishing event |

Common rule: keep an account if it has ≥ 1 transaction before t\* (after removal, for set B).

Temporal split by month of t\* (set A, P accounts only):

| Split | Period | # P |
|---|---|---:|
| Train | up to end of Mar 2024 | 3,169 |
| Validation | Apr 2024 – Sep 2024 | 1,784 |
| Test | Oct 2024 – Apr 2025 | 1,188 |
| **Total** | | **6,141** |

### 2.4. Unlabeled set U (not done yet)

- U consists of random Ethereum user accounts **not in DaaS** and not taken from SIGMETRICS.
- U has no `evidence_time`, so it is sampled **backwards from each P account's t\***: draw random transactions in the window [t\*_P − 24 h, t\*_P), take a participating address, set t\*_U = t\*_P and assign it to the same split.
- Size: k U accounts per P account. Start with k = 2; k_test should reflect a realistic ratio and is not tuned; k_train is chosen on the validation set.
- For now, one collection method is used: Etherscan API.

### 2.5. Leakage rules

- Never use data after t\*.
- Never use label-derived features: `evidence_time`, `is_profit_sharing_tx`, `in_sigmetrics_tx_log`, operator/affiliate role, neighbor labels, counterparty address identifiers.
- Never use current-state API information (contract code, current balance, counterparty type) as features.
- Every processing step is applied **identically to P and U**; normalization parameters are fitted on the training set only.

Rationale in detail: [`docs/ACCOUNT_LEVEL_DAAS_VI.md`](docs/ACCOUNT_LEVEL_DAAS_VI.md) (Vietnamese).

---

## 3. Repository layout

Only the account-level parts are listed. For the contract-level pilot folders, see Section 9.

```text
ethereum-phishing-detection-thesis/
├── .env                      # ETHERSCAN_API_KEY (DO NOT commit)
├── .env.example              # Environment variable template
├── README.md / PROGRESS.md
├── requirements.txt
├── data/                     # All data; raw / cache / interim are NOT committed
│   ├── raw/daas/             # git clone of blocksecteam/DaaS_dataset (original repo has no LICENSE)
│   ├── cache/view2/          # Cached Etherscan responses (keyed by parameter hash)
│   └── interim/              # Large intermediate outputs
│       ├── daas_contract_creation.csv        # S01
│       ├── daas_account_types.csv            # S02
│       └── daas_accounts/
│           ├── events.parquet                # S03: all transactions of the 6,141 P accounts
│           ├── accounts.csv                  # S03: first_seen, evidence_time, gap_days
│           └── accounts_enriched.csv         # S04: + n_tx_before, n_tx_first_day, ev_month
├── docs/
│   ├── ACCOUNT_LEVEL_DAAS_VI.md              # Why account level, design, risks (Vietnamese)
│   ├── RESEARCH_DESIGN_VI.md                 # RQs, formalization, experiments, architecture (Vietnamese)
│   └── figures/system_architecture_rq_en.png
├── reports/
│   ├── README.md                             # Conventions for code and run evidence
│   ├── daas/                                 # Summary tables s00_…csv to s07_…csv (COMMITTED)
│   └── runs/<timestamp>_<name>/              # stdout.txt + meta.json of each run (COMMITTED)
├── scripts/
│   ├── run.py                                # Runner that records evidence
│   └── daas/
│       ├── s00_daas_source.py                # Records commit + SHA-256 of the downloaded DaaS data
│       ├── s01_contract_creation.py          # Creation time of the 1,910 profit-sharing contracts
│       ├── s02_account_types.py              # Account type filter (EOA / EIP-7702 / contract)
│       ├── s04_enrich_accounts.py            # Transactions before evidence_time, by month
│       ├── s05_pre_evidence_profile.py       # Types of transactions before evidence_time
│       ├── s06_ps_timing.py                  # Is Δ early enough?
│       └── s07_first_day_content.py          # First 24 hours; empty accounts in set B
├── src/
│   ├── daas/collect_account_events.py        # S03: collect account history, compute evidence_time
│   └── view2/                                # Etherscan client + sequence pipeline (reused for View 2)
│       ├── etherscan_client.py
│       ├── collect_events.py
│       └── build_sequences.py
└── tests/
    ├── test_evidence_scripts.py              # Runner, cache rules, S02, S04
    └── test_view2_pipeline.py                # View 2 sequence pipeline
```

**Code and output conventions** ([`reports/README.md`](reports/README.md)):

| Type | Location | Committed? |
|---|---|---|
| Numbered processing steps | `scripts/<area>/sNN_*.py` | Yes |
| Run evidence | `reports/runs/<timestamp>_<name>/stdout.txt`, `meta.json` | Yes |
| Summary tables | `reports/<area>/sNN_*.csv` | Yes |
| Large data | `data/interim/`, `data/processed/` | No |
| Raw data, cache, keys | `data/raw/`, `data/cache/`, `.env` | **Never** |

---

## 4. Environment setup (Windows)

Run all commands in **PowerShell, from the repository root**.

### 4.1. Clone the repository

```powershell
git clone https://github.com/l1quan268/ethereum-phishing-detection-thesis.git
cd ethereum-phishing-detection-thesis
```

### 4.2. Python and virtual environment

Use **Python 3.11** (check with `py -0p`).

```powershell
py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope Process RemoteSigned
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -c "import sys, pandas, pyarrow, requests, dotenv; print(sys.executable)"
```

The last command must print a path inside `.venv`. Always install packages with `python -m pip`, not bare `pip`, to avoid installing into a different Python.

> ⚠️ **`DLL load failed ... An Application Control policy has blocked this file`** on `import pandas`: Windows 11 Smart App Control is blocking unsigned DLLs of packages newly installed into `.venv`. The workaround we used: install packages into the **base Python 3.11**, then create a `.venv` that shares those packages, **without reinstalling into `.venv`**:
> ```powershell
> & "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m pip install -r requirements.txt
> Remove-Item -Recurse -Force .venv
> py -3.11 -m venv .venv --system-site-packages
> .\.venv\Scripts\Activate.ps1
> ```
> According to Microsoft, you currently cannot allow a single app to bypass Smart App Control; the only other option is to turn the feature off, which is your call.

### 4.3. Etherscan API key

Only needed for steps that call the API (S01, S02, S03, and U sampling later).

```powershell
Copy-Item .env.example .env
notepad .env      # set ETHERSCAN_API_KEY=<your key>
```

Get a free key at [etherscan.io/myapikey](https://etherscan.io/myapikey). **Never commit `.env`, and never paste the key into chats or logs.**

---

## 5. Downloading DaaS and reproducing S00–S07

### 5.1. Download the dataset

```powershell
git clone https://github.com/blocksecteam/DaaS_dataset data/raw/daas
```

`data/raw/` is already in `.gitignore`. The DaaS repository has no LICENSE, so **do not commit or redistribute** these files.

> Git on Windows may convert line endings to CRLF, so file sizes and SHA-256 hashes differ from the original (line counts stay the same). To keep the original bytes: `git -c core.autocrlf=false clone https://github.com/blocksecteam/DaaS_dataset data/raw/daas`.

### 5.2. How to run a step

Every step runs through the `scripts.run` runner. It saves `stdout.txt` and `meta.json` (git commit, package versions, SHA-256 of inputs/outputs, status) to `reports/runs/`.

```text
python -m scripts.run --name <name> --inputs <files...> --outputs <files...> -- <module> [args]
```

The `--` before the module name is **mandatory**. **Commit your code first** before an official run so that `meta.json` points to the right commit.

### 5.3. Steps

Each command is **one line**. Steps that call the API reuse the cache from earlier runs; if a run is interrupted, rerun the same command.

| Step | What it does | API calls | Time (first run) |
|---|---|---|---|
| S00 | Record DaaS source | None | Seconds |
| S01 | Creation time of profit-sharing contracts | ~382 | Minutes |
| S02 | EOA / contract classification | ~7,400 | ~1 hour |
| S03 | Transaction history, `evidence_time` | ~19,000 | Several hours |
| S04–S07 | Statistics and checks | None | Seconds |

**S00 – Record DaaS source**
```powershell
python -m scripts.run --name daas_source --outputs reports/daas/s00_daas_source.csv -- scripts.daas.s00_daas_source
```
Expected: 56 / 6,087 / 1,910 / 87,077 lines and the DaaS repo commit (`fcbd9db2…`).

**S01 – Creation time of profit-sharing contracts**
```powershell
python -m scripts.run --name daas_contract_creation --inputs data/raw/daas/profit_sharing_contracts.log --outputs data/interim/daas_contract_creation.csv reports/daas/s01_contract_creation_by_month.csv -- scripts.daas.s01_contract_creation
```
Expected: 1,910/1,910 contracts, from Feb 2023 to Apr 2025.

**S02 – Account type filter**
```powershell
python -m scripts.run --name daas_account_types --inputs data/raw/daas/operator_accounts.log data/raw/daas/affiliate_accounts.log --outputs data/interim/daas_account_types.csv reports/daas/s02_account_types_summary.csv reports/daas/s02_non_eoa.csv -- scripts.daas.s02_account_types
```
Expected: contracts 2 · EOA 5,931 · EOA with EIP-7702 code 210 → **6,141 P accounts**.

**S03 – Transaction history and `evidence_time`**
```powershell
python -m scripts.run --name daas_collect_account_events --inputs data/interim/daas_account_types.csv data/raw/daas/profit_sharing_transactions.log --outputs data/interim/daas_accounts/accounts.csv data/interim/daas_accounts/events.parquet -- src.daas.collect_account_events --sample 0
```
Expected: `thanh cong: 6141/6141 | co evidence_time: 6141/6141` (success 6141/6141, has evidence_time 6141/6141).

**S04 – Transactions before `evidence_time` and monthly distribution**
```powershell
python -m scripts.run --name daas_enrich_accounts --inputs data/interim/daas_accounts/accounts.csv data/interim/daas_accounts/events.parquet --outputs reports/daas/s04_tx_before_evidence.csv reports/daas/s04_evidence_by_month.csv -- scripts.daas.s04_enrich_accounts
```
Expected: 3,225 accounts with 0 transactions before `evidence_time`.

**S05, S06, S07 – Data checks**
```powershell
python -m scripts.run --name daas_pre_evidence_profile --inputs data/interim/daas_accounts/accounts.csv data/interim/daas_accounts/events.parquet --outputs reports/daas/s05_pre_category_by_role.csv reports/daas/s05_pre_wallet_pattern.csv reports/daas/s05_pre_top_functions.csv reports/daas/s05_pre_first_event.csv -- scripts.daas.s05_pre_evidence_profile
python -m scripts.run --name daas_ps_timing --inputs data/interim/daas_accounts/accounts.csv data/interim/daas_accounts/events.parquet --outputs reports/daas/s06_ps_span_by_role.csv reports/daas/s06_ps_share_by_delta.csv -- scripts.daas.s06_ps_timing
python -m scripts.run --name daas_first_day_content --inputs data/interim/daas_accounts/accounts.csv data/interim/daas_accounts/events.parquet --outputs reports/daas/s07_first_day_summary.csv reports/daas/s07_first_day_non_ps_dist.csv -- scripts.daas.s07_first_day_content
```

### 5.4. After running

```powershell
git status
git add reports/daas reports/runs
git commit -m "data(daas): S00-S07 results"
```

`git status` **must not** show `data/raw`, `data/cache`, `data/interim`, or `.env`. Compare the numbers in `reports/daas/` with [Section 6](#6-current-results).

---

## 6. Current results

Source: `reports/daas/` and `reports/runs/` (runs on 2026-10-28 and 2026-10-29).

### 6.1. P accounts and time fields (S02–S04)

| Metric | Value |
|---|---|
| P accounts (EOA) | 6,141 = 6,085 affiliates + 56 operators |
| With `evidence_time` | 6,141 (100%) |
| Source of the evidence transaction | internal (ETH split) 3,146 · ERC-20 2,985 · normal 10 |
| Events per account | median 55 · P90 419 · max 39,833 |
| `gap_days` | median 0 · P75 3.5 · P90 41.9 · max 1,745.5 days |
| `evidence_time` | Mar 2023 – Apr 2025; cumulative 51.6% by Mar 2024 and 80.7% by Sep 2024 |

| # transactions before `evidence_time` | 0 | 1–2 | 3–9 | 10–99 | 100+ |
|---|---|---|---|---|---|
| # accounts | 3,225 | 1,006 | 838 | 901 | 171 |

**52.5% of accounts are "single-use":** the first transaction in the account's life is the profit-sharing payout itself.

### 6.2. What accounts with history did before their first phishing event (S05, 2,916 accounts)

- The first transaction is always incoming: token received 55.2%, ETH received 44.8%.
- 31.4% of accounts show all activity types (function calls, sending/receiving ETH and tokens); 27.6% only receive tokens.
- Most frequent functions: `approve`, `transfer`, `execute`, `swap`, `setApprovalForAll`.

### 6.3. Is Δ = 1 day early enough? (S06)

| Δ | % profit-sharing tx still after t\* | Median per account | % accounts already "finished" |
|---|---|---|---|
| 1 hour | 95.1 | 75 | 26.2 |
| **1 day** | **89.8** | **60** | **33.2** |
| 7 days | 70.7 | 20 | 47.1 |
| 30 days | 38.8 | 0 | 67.7 |

At Δ = 1 day, almost 90% of profit-sharing activity has not happened yet. Operators stay active much longer: median 33 days and 964 profit-sharing transactions, versus 9 days and 4 transactions for affiliates.

### 6.4. First 24 hours and set B (S07)

| Group | # accounts | Empty after removing profit-sharing tx |
|---|---|---|
| With history | 2,916 | 0 |
| Single-use | 3,225 | 1,499 (46.5%) |
| Total | 6,141 | 1,499 (24.4%) → **set B has 4,642 P accounts** |

Almost half of the single-use accounts do nothing on their first day except receive profit-sharing payouts.

---

## 7. Next steps

| # | Task | Notes |
|---|---|---|
| 1 | **S08**: count accounts per train/val/test split for sets A and C | Script written, not yet in the repo |
| 2 | **S09**: sample U (pilot with 20 P accounts, then k = 2 for all) | Script and tests written, not yet in the repo; includes a fix to `etherscan_client.py` |
| 3 | Fix `scripts/run.py`: the `git_dirty` flag is currently always `true` | Fix ready |
| 4 | **S10**: collect U histories the same way as P; the heavy-account exclusion rule applies to both P and U | |
| 5 | **S11**: merge P + U, cut transactions at t\*, build `samples.csv` for sets A, B, C | |
| 6 | **S12 / S13**: View 1 features; View 2 sequences (account mode of `build_sequences.py`) | |
| 7 | **Baselines**: LR / XGBoost on View 1, GRU on View 2; random vs temporal split | Scenario 1 of the proposal |
| 8 | View 3 (1-hop ego-graph), 3-view fusion, nnPU vs PN, probability calibration | |
| 9 | Pattern-based profit-sharing detector, so that the set-B removal rule does not depend on the label list | The first version of set B uses the DaaS list |

Research questions (full design, formalization and architecture: [`docs/RESEARCH_DESIGN_VI.md`](docs/RESEARCH_DESIGN_VI.md), Vietnamese):

- **RQ1 – Temporal generalization:** random split vs chronological split, same features and model.
- **RQ2 – Incomplete labels:** PN vs nnPU, same encoder and dataset, several missing-label levels, especially out-of-time.
- **RQ3 – Unified multi-view representation:** View 1, View 2, View 3 vs fusion under the same protocol.

Risks to report in the thesis: label circularity (set B); the "young account" shortcut (68% of P accounts have `gap_days` < 1 day); accounts from the same phishing group in both train and test; a single phishing type (DaaS, over 80% from Angel and Inferno); DaaS labels propagate from a seed set, so the SCAR assumption does not hold.

---

## 8. Tests

```powershell
python -m pytest -q tests/test_evidence_scripts.py tests/test_view2_pipeline.py
```

These two test files need no data and no API key. The older contract-level pilot tests (`test_view1.py`, `test_data_integrity.py`, `test_cache_resume.py`) need the pilot data and the SIGMETRICS data (Section 9). `test_data_integrity.py::test_migration_manifest` was already failing because of a file size mismatch (likely CRLF/LF, not verified).

---

## 9. Appendix: contract-level pilot (archived)

The project initially worked at the **contract level** with SIGMETRICS 2025 (37,654 phishing contracts, 211,319 transactions). This section is kept to reproduce the pilot and to document why we changed direction.

- **View 1 pilot 20** (10 P + 10 U, 32 features, 7-day window after deployment): `python src/build_view1.py`, offline. Docs: [`docs/VIEW1_PIPELINE_VI.md`](docs/VIEW1_PIPELINE_VI.md), [`docs/view1_feature_spec.md`](docs/view1_feature_spec.md).
- **View 2 pilot 20**: run offline with `python -m src.view2.adapt_pilot`, then `python -m src.view2.build_sequences --in-dir data/interim/view2_pilot --labels data/pilot/combined/pilot_20_addresses.csv --out-dir data/processed/view2_pilot`.
- **Result that led to the change:**

  | label_status | n | min | median | max |
  |---|---|---|---|---|
  | positive | 10 | 1 | 1.0 | 2 |
  | unlabeled | 10 | 1 | 2.0 | 2,135 |

- **Downloading SIGMETRICS data** (do not commit; the original repo has no LICENSE):
  ```powershell
  New-Item -ItemType Directory -Path "data\raw" -Force
  Invoke-WebRequest -Uri "https://raw.githubusercontent.com/blocksecteam/phishing_contract_sigmetrics25/main/phishing_contracts.log" -OutFile "data\raw\phishing_contracts.log"
  Invoke-WebRequest -Uri "https://raw.githubusercontent.com/blocksecteam/phishing_contract_sigmetrics25/main/phishing_transactions.log" -OutFile "data\raw\phishing_transactions.log"
  Invoke-WebRequest -Uri "https://raw.githubusercontent.com/blocksecteam/phishing_contract_sigmetrics25/main/suspicious_keywords.log" -OutFile "data\raw\suspicious_keywords.log"
  ```

---

## 10. Citation

DaaS dataset (account labels):

```bibtex
@inproceedings{he2025unmasking,
  title={Unmasking the Shadow Economy: A Deep Dive into Drainer-as-a-Service Phishing on Ethereum},
  author={He, Bowen and Hu, Yufeng and Chen, Zhuo and Chen, Yuan and Yu, Ting and Chang, Rui and Wu, Lei and Zhou, Yajin},
  booktitle={Proceedings of the 2025 ACM Internet Measurement Conference},
  pages={430--444},
  year={2025}
}
```

SIGMETRICS 2025 (contract labels):

```bibtex
@article{phishing_contracts,
  title={Phishing Tactics Are Evolving: An Empirical Study of Phishing Contracts on Ethereum},
  author={He, Bowen and Hu, Xiaohui and Hu, Yufeng and Yu, Ting and Chang, Rui and Wu, Lei and Zhou, Yajin},
  journal={Proceedings of the ACM on Measurement and Analysis of Computing Systems},
  volume={9},
  number={2},
  pages={1--24},
  year={2025},
  publisher={ACM New York, NY, USA}
}
```