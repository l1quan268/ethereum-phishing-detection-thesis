### T0: Thong ke tap du lieu A/B/C

| set | scenario | group | n_train | n_val | n_test | p_train | p_val | p_test | n_drop |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | random_seed0 | random | 3287 | 1574 | 1722 | 1146 | 545 | 599 | 0 |
| A | random_seed1 | random | 3291 | 1578 | 1714 | 1146 | 545 | 599 | 0 |
| A | random_seed2 | random | 3274 | 1576 | 1733 | 1146 | 545 | 599 | 0 |
| A | temporal_default | temporal | 3299 | 1561 | 1723 | 1146 | 545 | 599 | 0 |
| A | cut_2023_10_2024_01 | temporal | 2073 | 1226 | 3284 | 717 | 429 | 1144 | 0 |
| A | cut_2023_11_2024_02 | temporal | 2451 | 1429 | 2703 | 848 | 500 | 942 | 0 |
| A | cut_2024_03_2024_05 | temporal | 4333 | 986 | 1264 | 1507 | 343 | 440 | 0 |
| B | random_seed0 | random | 2558 | 1225 | 1228 | 883 | 424 | 424 | 0 |
| B | random_seed1 | random | 2558 | 1227 | 1226 | 883 | 424 | 424 | 0 |
| B | random_seed2 | random | 2552 | 1229 | 1230 | 883 | 424 | 424 | 0 |
| B | temporal_default | temporal | 2561 | 1219 | 1231 | 883 | 424 | 424 | 0 |
| B | cut_2023_10_2024_01 | temporal | 1681 | 880 | 2450 | 577 | 306 | 848 | 0 |
| B | cut_2023_11_2024_02 | temporal | 1962 | 1082 | 1967 | 673 | 376 | 682 | 0 |
| B | cut_2024_03_2024_05 | temporal | 3389 | 722 | 900 | 1170 | 251 | 310 | 0 |
| C | random_seed0 | random | 1200 | 577 | 589 | 410 | 198 | 201 | 0 |
| C | random_seed1 | random | 1199 | 579 | 588 | 410 | 198 | 201 | 0 |
| C | random_seed2 | random | 1201 | 582 | 583 | 410 | 198 | 201 | 0 |
| C | temporal_default | temporal | 1191 | 580 | 595 | 410 | 198 | 201 | 0 |
| C | cut_2023_10_2024_01 | temporal | 810 | 381 | 1175 | 281 | 129 | 399 | 0 |
| C | cut_2023_11_2024_02 | temporal | 906 | 508 | 952 | 313 | 173 | 323 | 0 |
| C | cut_2024_03_2024_05 | temporal | 1588 | 321 | 457 | 545 | 110 | 154 | 0 |
| A | fixed_eval_train_12m_full | fixed_eval | 4333 | 986 | 1264 | 1507 | 343 | 440 | 0 |
| A | fixed_eval_train_6m_recent | fixed_eval | 2614 | 986 | 1264 | 916 | 343 | 440 | 1719 |
| A | fixed_eval_train_4m_recent | fixed_eval | 1882 | 986 | 1264 | 659 | 343 | 440 | 2451 |
| A | fixed_eval_train_4m_early | fixed_eval | 970 | 986 | 1264 | 329 | 343 | 440 | 3363 |
| B | fixed_eval_train_12m_full | fixed_eval | 3389 | 722 | 900 | 1170 | 251 | 310 | 0 |
| B | fixed_eval_train_6m_recent | fixed_eval | 1960 | 722 | 900 | 681 | 251 | 310 | 1429 |
| B | fixed_eval_train_4m_recent | fixed_eval | 1427 | 722 | 900 | 497 | 251 | 310 | 1962 |
| B | fixed_eval_train_4m_early | fixed_eval | 835 | 722 | 900 | 282 | 251 | 310 | 2554 |
| C | fixed_eval_train_12m_full | fixed_eval | 1588 | 321 | 457 | 545 | 110 | 154 | 0 |
| C | fixed_eval_train_6m_recent | fixed_eval | 891 | 321 | 457 | 302 | 110 | 154 | 697 |
| C | fixed_eval_train_4m_recent | fixed_eval | 682 | 321 | 457 | 232 | 110 | 154 | 906 |
| C | fixed_eval_train_4m_early | fixed_eval | 467 | 321 | 457 | 163 | 110 | 154 | 1121 |

*Nguon: shared_splits_summary.csv*
