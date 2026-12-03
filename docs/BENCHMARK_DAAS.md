# Shared DaaS benchmark — v1 candidate

**Branch:** `feat/view1-daas-account`  
**Status (28/11/2026):** Dataset construction completed; local validation passed. Final methodological audit, shared loader, PU masks and model training are pending.

## 1. Data preparation

- **P:** DaaS phishing accounts. 6,143 original accounts → 6,141 EOA/EOA-7702 after S02 → 4,450 P in the reported time window.
- **BE:** Real-CATS benign-reference accounts (not verified ground-truth benign). 16,019 rows → 15,595 valid timestamps → 15,590 after excluding 5 known scam addresses.
- `scripts/benchmark/build_samples.py`: preliminary age/time matching, 2,478 P + 4,956 BE = 7,434 candidates.
- `scripts/benchmark/collect_be_events.py`: account type checks and normal/internal/ERC-20 histories. Among 4,956 BE: 4,828 EOA/EOA-7702, 128 contracts; excluding 8 heavy accounts leaves 4,820 BE in the recovered pool (`--keep-all-events`).
- `scripts/benchmark/build_benchmark_sets.py`: offline rematching of eligible original P against the BE pool by observed first activity, cutoff coverage and age bucket; no BE reuse. Default `--min-be 1` allows 1 or 2 BE per P. Set A has 2,003 groups with two BE and 287 with one.

## 2. Benchmark results

| Set | P | BE | Total | Train | Val | Test |
|---|---:|---:|---:|---:|---:|---:|
| A | 2,290 | 4,293 | 6,583 | 3,299 | 1,561 | 1,723 |
| B | 1,731 | 3,280 | 5,011 | 2,561 | 1,219 | 1,231 |
| C | 809 | 1,557 | 2,366 | 1,191 | 580 | 595 |

Temporal split (UTC, by each set's `t_star_ts`): intended Train Mar–Dec 2023, Val Jan–Mar 2024, Test Apr–Jul 2024. Boundaries: 2024-01-01, 2024-04-01, end-exclusive 2024-08-01. The current script does not explicitly enforce the lower bound 2023-03-01; audit before final freeze. Set C recomputes split after shifting cutoff.

- **A:** `t* = evidence_ts + 86400` seconds; main experiment.
- **B:** same cutoff, remove profit-sharing (PS) events from P and BE; discard empty accounts/groups as specified by the benchmark.
- **C:** `t* = evidence_ts`; use only history before first documented PS evidence, not necessarily before all phishing activity.

## 3. Get the data (no API needed)

Git tracks scripts and summary reports, not raw data, cache, credentials or large interim files. Obtain `benchmark_daas_v1.zip` separately from the team member, subject to source licensing/permissions. Do not publish or redistribute restricted source data. If you already have the exact P files, they can be reused after checking hashes against `sets_report.csv`.

Extract the archive into the repository root (preserve paths; avoid overwriting different local versions without checking):

```text
data/interim/
  daas_accounts/
    accounts.csv
    events.parquet
  benign_pool/
    accounts.csv
    events.parquet
  benchmark_daas/
    samples_A.csv
    samples_B.csv
    samples_C.csv
reports/benchmark_daas/sets_report.csv
```

Windows PowerShell, from the repo root:

```powershell
(Import-Csv data/interim/benchmark_daas/samples_A.csv).Count
(Import-Csv data/interim/benchmark_daas/samples_B.csv).Count
(Import-Csv data/interim/benchmark_daas/samples_C.csv).Count
```

Expected: `6583`, `5011`, `2366`. `sets_report.csv` contains input SHA-256 hashes and `validation_errors = none` from the local benchmark run. Verify file hashes against the report before reusing. No need to rerun the collection or matching scripts if using the supplied snapshot.

## 4. Shared protocol for View 1 / 2 / 3

Use the same `samples_A/B/C.csv` for all views. Each row provides `sample_id`, `group_id`, `address`, `events_dir`, `label_ref`, `y_true`, `split` and `t_star_ts` (among other metadata). Use `(set, sample_id)` as the alignment key. Load the appropriate `events.parquet` under `events_dir` and select `target_address == address` with `timestamp < t_star_ts`. For B also remove every event with `is_profit_sharing_tx == True` **before** building any view. The CSV alone does not remove those events.

| View | Planned input / encoder |
|---|---|
| 1 | Account statistics → MLP |
| 2 | Up to 256 most recent pre-cutoff transactions → GRU / temporal attention |
| 3 | Pre-cutoff 1-hop ego-graph → GCN/GAT |

Do not reshuffle splits for the temporal experiment. Fit preprocessing on Train only. Never expose labels, evidence timestamps, source, split, PS indicators, address identifiers, or current-state API data as features. Report missing views rather than independently dropping samples. Use common PU masks (planned: retain 100%, 50%, 25% of P labels in Train only; U = BE + hidden P). Validation and Test keep reference labels. This is controlled PU, distinct from the natural-U sampling proposed in the original README.

## 5. Before final freeze

Confirm lower time bound, age bucket boundaries, consistent heavy-account rules for P/BE, Set C split changes and cross-setting comparison protocol. Report selection bias of exchange-derived BE and the fact that P labels identify DaaS behavior, not every phishing type. Current counts are verified local outputs, not a completed independent methodological audit. The original partner README remains unchanged.
