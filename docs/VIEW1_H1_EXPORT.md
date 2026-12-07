# View 1 – Xuất h1 (embedding 64 chiều)

> **Phiên bản:** view1-h1-v1 (2026-12-05) · **Code:** `src/view1_account/export_h1.py` · **Test:** `tests/test_view1_nnpu_pipeline.py` (xuất h1, OOF, probe; cần PyTorch)
> **Trạng thái hợp đồng với partner:** **CHƯA XÁC NHẬN.** File h1 được xuất đúng định dạng dưới đây, nhưng chưa được tuyên bố là sẵn sàng cho Fusion (tiêu chí 21 = WARN). `VIEW_HANDOFF_VI.md` §5 yêu cầu thống nhất kích thước embedding trước Fusion.

## 1. h1 là gì

h1 là đầu ra của `Linear(128, 64)` trong encoder, **lấy trước ReLU**, ở chế độ eval (không dropout), kiểu float32. Mỗi run temporal có một checkpoint, nên có một hệ toạ độ h1 riêng. Không được ghép h1 của hai run khác nhau như thể chúng cùng một không gian.

## 2. Phạm vi xuất (`--scope handoff`)

Mỗi set (A, B, C) xuất 13 run, tổng 39 run, tất cả là `no_age_rec`, temporal:

- PN-oracle, seed 0 (c = 1): 1 run;
- PN-naive, c ∈ {0.5, 0.25} × seed {0, 1, 2}: 6 run (lấy từ 117 run MLP-PN, chỉ đọc checkpoint);
- nnPU-B với prior oracle, c ∈ {0.5, 0.25} × seed {0, 1, 2}: 6 run.

Có thể xuất run lẻ bằng `--runs <run_id> ...`. Run random bị từ chối, vì h1 chỉ dành cho protocol temporal.

## 3. Định dạng

```
data/processed/view1/h1/<family>/set_X/<run_slug>/{train,val,test}.parquet
data/processed/view1/h1/<family>/set_X/<run_slug>/manifest.json
data/processed/view1/h1/h1_index.csv     (một dòng/run: đường dẫn, emb_dim, sai lệch căn chỉnh, sha256 checkpoint, số dòng mỗi split)
data/processed/view1/h1/export_log.csv
```

Trong đó `<family>` là `mlp_pn` hoặc `mlp_nnpu`.

**Cột** theo thứ tự:

- `set`, `sample_id`, `split`, `run_id`, `family`, `model`, `regime`, `label_rate`, `seed`, `mask_seed`, `config`, `protocol`;
- `prior_mode`, `prior_source`, `prior_value`;
- `emb_source` (= `in_sample`), `embedding_version` (= `view1-h1-v1`);
- `h1_000` … `h1_063` (float32);
- `v1_logit`, `v1_prob`.

**Không có** `y_true`, `s_observed`, `address`, `group_id`, `t_star_ts`, `label_ref`, `pu_role`. Code kiểm tra điều này trước khi ghi. Các dòng được sắp theo `sample_id` tăng dần, và sha256 của thứ tự được ghi trong manifest.

**manifest.json** gồm:

- `run_id`, checkpoint và `checkpoint_sha256`, `done_json_sha256`;
- hash đầu vào, `layer`, `emb_dim`;
- `input_columns` (55 cột), `preprocessor` (tham số fit trên Train), `threshold` (t_val);
- `counts`, `order_sha256`, `alignment_max_abs_diff`;
- `checks`, phiên bản torch, `created_utc`.

## 4. Kiểm tra trước khi ghi

Nếu một kiểm tra FAIL thì không ghi gì cả:

- số chiều = `emb_dim` của checkpoint = 64;
- tập `sample_id` đúng bằng tập mẫu của set, không trùng;
- số dòng mỗi split khớp metadata;
- mọi giá trị là float32 hữu hạn;
- `v1_prob` trên Val/Test khớp predictions đã lưu (≤ 1e-5).

Đã xuất mà checkpoint không đổi thì bỏ qua (idempotent). Nếu checkpoint đổi, chương trình từ chối ghi đè.

## 5. In-sample và OOF

h1 của mẫu **Train** là in-sample: encoder đã thấy chính các mẫu đó (với nhãn quan sát s), nên h1/v1_prob trên Train lạc quan hơn trên Val/Test.

`--oof --run <run_id>` chạy 5 fold theo `group_id` trên Train. Mỗi fold fit lại `Preprocessor` và encoder (cùng siêu tham số, cùng nhãn quan sát, dừng sớm trên Val) rồi ghi `oof_v1_prob.parquet` (`sample_id`, `fold`, `v1_logit`, `v1_prob`) vào thư mục của run. Bảng `h1/analysis/insample_vs_oof.csv` so PR-AUC/ROC-AUC theo s và xác suất trung bình giữa in-sample và OOF, để định lượng mức lạc quan.

**Không bao giờ xuất h1 OOF**: mỗi encoder của một fold có hệ toạ độ latent riêng, nên ghép h1 của 5 fold lại không tạo thành một biểu diễn chung. OOF chỉ dùng cho `v1_prob`.

## 6. Đề xuất hợp đồng (cần partner xác nhận)

1. Khoá ghép là `(set, sample_id, split, label_rate, seed)`. Không dùng `sample_id` làm feature.
2. Mỗi (set, c, seed) dùng đúng một run View 1 (đề xuất nnPU-B oracle; PN-naive dùng để đối chiếu).
3. Fusion chỉ học trên Train; Val dùng để chọn; Test đánh giá một lần.
4. Nếu Fusion học trên Train bằng `v1_prob` thì cần dùng OOF để tránh lạc quan in-sample. Còn dùng h1 thì phải chấp nhận h1 Train là in-sample, hoặc huấn luyện Fusion trên Val (cần thống nhất).
5. Kích thước embedding: View 1 = 64. View 2/3 cần xác nhận.

## 7. Lệnh

```powershell
python -m src.view1_account.export_h1 --scope handoff --plan-only
python -m src.view1_account.export_h1 --scope handoff --device cuda
python -m src.view1_account.export_h1 --oof --run "temporal|B|no_age_rec|mlp_nnpu|nnpu_B_oracle|c0.5|s0" --device cuda
```
