# Demo Gradio: phân loại bình luận ViHSD

Demo minh họa cho khóa luận, chạy trên máy cá nhân; không phải hệ thống triển khai.

## Checkpoint cần có

Đặt vào `runs/` ở thư mục gốc repo (đã nằm trong `.gitignore`):

```
runs/run-595/          # MoE, exp-161, seed 56 (bắt buộc)
  resolved_config.yaml
  hf_config.json
  labels.json
  summary.json
  checkpoints/best.safetensors
runs/run-430/          # đầu gốc, exp-053, seed 48 (tùy chọn, để đối chiếu)
  (cùng 5 file như trên)
```

Hai run được chọn theo macro-F1 validation cao nhất trong các seed của mỗi cấu hình
(MoE 69,54; đầu gốc 70,31), không chọn theo test.

## Chạy

Cần Java 8 trở lên trong PATH (cho VnCoreNLP) và mạng ở lần đầu để tải tokenizer PhoBERT.
Chạy từ thư mục gốc repo:

```
pip install -r demo/requirements.txt

# 1. Kiểm tra checkpoint nạp đúng (cần data/processed/vihsd_segmented; CPU mất vài phút)
python demo/app.py --run-dir runs/run-595 --check

# 2. Mở giao diện tại http://127.0.0.1:7860
python demo/app.py --run-dir runs/run-595 --baseline-run-dir runs/run-430
```

Trên Colab thêm `--share` để có link tạm (link này công khai, ai có link đều dùng được).
