### T3: Val vs Test PR-AUC Fusion (Set A)

| Model | Scenario | n | Val PR-AUC | Test PR-AUC | Gap (Val - Test) |
| --- | --- | --- | --- | --- | --- |
| Fusion 12 | temporal_default | 3 | 0.970 ± 0.003 | 0.965 ± 0.005 | 0.005 ± 0.003 |
| Fusion 12 | Random (3 splits) | 3 | 0.977 ± 0.002 | 0.978 ± 0.002 | -0.001 ± 0.004 |
| Fusion 12 | fixed_eval_train_12m_full | 3 | 0.971 ± 0.005 | 0.973 ± 0.008 | -0.002 ± 0.004 |
| Fusion 12 | fixed_eval_train_6m_recent | 3 | 0.971 ± 0.001 | 0.973 ± 0.000 | -0.002 ± 0.001 |
| Fusion 12 | fixed_eval_train_4m_recent | 3 | 0.969 ± 0.002 | 0.967 ± 0.003 | 0.002 ± 0.002 |
| Fusion 12 | fixed_eval_train_4m_early | 3 | 0.878 ± 0.009 | 0.891 ± 0.001 | -0.013 ± 0.008 |

*n = 3 seed (voi LR/XGB temporal: n = 1), chua kiem dinh thong ke*
