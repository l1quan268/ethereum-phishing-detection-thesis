### Bảng 1 — PR-AUC theo cách chia và cửa sổ huấn luyện (Bộ A, c = 1.0, PN-count)

| Mô hình | Random | 10m_full | 6m_recent | 4m_recent | 4m_early | Δ_random | Δ_decay |
| --- | --- | --- | --- | --- | --- | --- | --- |
| View 1 (1) | — | 0.949 | — | — | — | — | — |
| View 2 (2) | — | 0.902 | — | — | — | — | — |
| View 3 (3) | — | 0.987 | — | — | — | — | — |
| Fusion 123 | — | 0.984 | — | — | — | — | — |

*Δ_random = 10m_full − Random; Δ_decay = 4m_recent − 4m_early (ghép cặp theo seed; Random = trung bình 3 lần chia cùng seed).*
