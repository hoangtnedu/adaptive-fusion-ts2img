# Notebooks

Các notebook trong repository giữ vai trò **command-only**. Logic mô hình, xử lý
dữ liệu, checkpoint và kiểm kê resume nằm trong `src/`; tham số thí nghiệm nằm
trong các file YAML dưới `config/`.

## Notebook hiện có

- `01_colab_pipeline_commands_only.ipynb`: chạy trên Google Colab.
- `02_local_pipeline_commands_only.ipynb`: chạy trên máy cá nhân.
- `03_kaggle_stage2_commands_only.ipynb`: chạy/kiểm tra Stage 2 trên Kaggle.

## Kaggle Stage 2 với `adaptive-fusion-stage2-resume-v11`

Notebook Stage 2 hỗ trợ cả hai dạng Kaggle Input:

1. cây thư mục đã giải nén:

   ```text
   /kaggle/input/.../adaptive-fusion-stage2-resume-v11/
   └── adaptive_fusion_stage2/
       ├── outputs/
       └── cache/
   ```

2. gói nén:

   ```text
   stage2_resume_bundle.tar.gz
   ```

Notebook khóa nguồn bằng:

```python
INPUT_HINT = "adaptive-fusion-stage2-resume-v11"
```

Do đó dữ liệu Stage 0 ở đường dẫn như dưới đây không được dùng:

```text
/kaggle/working/adaptive-fusion-ts2img/results/stage0_smoke_test/
```

### Chế độ an toàn mặc định

```python
ACTION = "verify"
```

Chế độ này chỉ:

1. clone source mới;
2. khôi phục mọi run hợp lệ hiện có trong v11 vào
   `/kaggle/working/adaptive_fusion_stage2`, kể cả khi v11 mới có một phần của
   252 run;
3. kiểm kê đủ `12 × 7 × 3 = 252` tổ hợp;
4. gom kết quả và tạo paper package nếu hợp lệ;
5. không huấn luyện.

Mốc `252` là mục tiêu của báo cáo kiểm kê, không phải điều kiện để khôi phục
nguồn resume. Ví dụ, nguồn v11 có `168` summary hợp lệ vẫn phải được khôi phục;
sau đó báo cáo sẽ chỉ ra `84` run còn thiếu.

### Chế độ tiếp tục run còn thiếu

Chỉ khi báo cáo kiểm kê cho biết còn thiếu, đổi:

```python
ACTION = "resume_missing"
```

Sau đó chạy lại notebook. Batch runner sẽ:

- `summary.json` hợp lệ: `SKIP completed`;
- có `last_checkpoint.pt`: tiếp tục từ checkpoint;
- không có kết quả/checkpoint: bắt đầu đúng run còn thiếu.

Không thêm `--no-resume` hoặc `--force-rerun`.

## Nạp notebook mới vào Kaggle

Sau khi thay đổi đã có trên nhánh GitHub cần sử dụng:

1. mở file `notebooks/03_kaggle_stage2_commands_only.ipynb` trên GitHub;
2. chọn **Download raw file** để tải file `.ipynb`;
3. trong Kaggle chọn **File → Import Notebook**;
4. chọn **Upload** và tải file `.ipynb` vừa lưu;
5. bật **Internet**; chỉ cần GPU khi dùng `ACTION="resume_missing"`;
6. Add Data: `adaptive-fusion-stage2-resume-v11`;
7. chờ **Adding data** đạt 100%;
8. giữ `ACTION="verify"` và chạy notebook từ trên xuống.

Nếu báo cáo là `168/252`, đổi sang `ACTION="resume_missing"` rồi chạy lại
notebook từ đầu. Các run hợp lệ đã có sẽ được bỏ qua.

## File kiểm kê sinh ra

```text
/kaggle/working/adaptive_fusion_stage2/reports/
├── progress_report.json
├── summary_all_runs.csv
├── missing_runs.csv
├── unexpected_runs.csv
├── duplicate_runs.csv
└── invalid_summaries.csv
```

Chỉ coi Stage 2 hoàn thành khi báo cáo có:

```text
expected_unique_runs = 252
observed_unique_runs = 252
missing_unique_runs = 0
duplicate_keys = 0
invalid_summaries = 0
complete = true
```
