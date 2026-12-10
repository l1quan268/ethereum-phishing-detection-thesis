### T2-FE: RQ1 fixed_eval PR-AUC (Set A)

| Model | fixed_eval_train_12m_full | fixed_eval_train_6m_recent | fixed_eval_train_4m_recent | fixed_eval_train_4m_early | n |
| --- | --- | --- | --- | --- | --- |
| LR | — | — | — | — | 0 |
| XGB | — | — | — | — | 0 |
| MLP_V1 | 0.974 ± 0.002 | 0.976 ± 0.000 | 0.971 ± 0.002 | 0.883 ± 0.003 | 3 |
| GRU_V2 | 0.963 ± 0.001 | 0.961 ± 0.005 | 0.955 ± 0.008 | 0.886 ± 0.005 | 3 |
| GAT_V3 | — | — | — | — | 0 |
| Fusion 123 | — | — | — | — | 0 |
| Fusion 12 (no V3) | 0.973 ± 0.008 | 0.973 ± 0.000 | 0.967 ± 0.003 | 0.891 ± 0.001 | 3 |

*n = 3 seed (voi LR/XGB temporal: n = 1), chua kiem dinh thong ke*
