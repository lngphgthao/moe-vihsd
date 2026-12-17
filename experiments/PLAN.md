# Kế hoạch thực nghiệm hiện hành

## D049 — phân tách nguồn gốc khác biệt cho RQ2 (ưu tiên hiện tại, 2026-12-17)

Trạng thái 2026-12-17: đã tạo config exp-180..186 và lane (run-1300..1539); chưa chạy GPU, chưa đối chiếu run ID với W&B.

### Điều kiện

| Ký hiệu | Head | Pooling | ViANLI | ViHSD | SST-2 | ViHSD frozen |
|---|---|---|---|---|---|---|
| O | Head gốc, LR head như MoE | CLS | exp-050 + LR head 1e-4 (mới) | exp-053 + LR head 1e-4 (mới) | exp-064 (có sẵn) | exp-077 (có sẵn) |
| D | MLP: E=1, top-1, H=2051, projection, coef 0 | CLS; frozen dùng mean | từ exp-166 (mới) | từ exp-165 (mới) | từ exp-176, CLS (mới) | từ exp-158 (mới) |
| M-cls | MoE E=4 top-2 + projection | CLS | exp-166 | exp-165 | từ exp-176, CLS (mới) | exp-167 |
| M-mean | MoE E=4 top-2 + projection | mean | exp-164 (có sẵn) | exp-161 (có sẵn) | exp-176 (có sẵn) | exp-158 (có sẵn) |

Cần 7 config mới. D và MoE có cùng 3.746.823 tham số head (3 nhãn); router của D được đăng ký nhưng không học.

### Phép so sánh, ghép cặp theo seed

| Câu hỏi | Full FT | ViHSD frozen |
|---|---|---|
| **Routing nhiều expert so với một MLP cùng tham số (phép so chính)** | M-cls − D | M-mean − D |
| Cả khối MoE so với head gốc, cùng pooling và LR head | M-cls − O | M-cls − O |
| Pooling | M-mean − M-cls | M-mean − M-cls |
| LR head của head gốc (ViHSD, ViANLI) | O − exp-053/050 | không có |

Phép so chính thay cả khối nhiều expert có routing bằng một MLP; nó không tách riêng routing học được với việc
trung bình hai expert.

### Lượt chạy và chi phí

| Thứ tự | Ô | Điều kiện cần chạy | Seed | Run | Giờ GPU ước tính |
|---|---|---|---|---|---|
| 1 | ViANLI full FT | O, D, M-cls | 42–71 | 90 | 9 |
| 2 | ViHSD full FT | O, D, M-cls | 42–71 | 90 | 21 |
| 3 | ViHSD frozen | D, M-cls | 42–56 | 30 | 13 |
| 4 | SST-2 full FT | D, M-cls | 42–56 | 30 | 7 |

Tổng 240 run, khoảng 50 giờ GPU, tức khoảng 25 giờ quota khi một phiên dùng hai GPU. Ước tính theo thời gian
mỗi run đã đo: ViANLI 6 phút, ViHSD 14 phút, SST-2 13 phút, ViHSD frozen 25 phút. Thiếu quota thì bỏ từ
thứ tự 4 ngược lên; không cắt bớt seed của một điều kiện trong cùng ô. Seed 42 của exp-165/166/167 chạy lại để
các điều kiện mới cùng commit. Các điều kiện có sẵn chạy ở commit cũ; nêu trong phần hạn chế.

### Phân tích, cố định trước khi chạy

- Metric chính: macro F1 trên test, vì validation đã dùng chọn checkpoint; báo cáo validation cạnh bên. Test đã
  được xem ở các đợt trước nên đây không phải tập test giữ kín.
- Mỗi phép so: hiệu số trung bình, sample SD, CI 95% paired t, TOST ±1 điểm. Phép so chính có bốn ô, hiệu chỉnh
  Holm; các phép so còn lại là mô tả.
- Diễn giải phép so chính: CI 95% (chưa hiệu chỉnh) nằm trên 0 và p sau Holm < 0.05 → nhiều expert có đóng góp trong ô đó; TOST
  đạt → không có lợi ích quá 1 điểm so với MLP cùng tham số; còn lại → chưa kết luận.

### Phân tích không cần train

1. Tải lại artifact Kaggle (không có trên máy hiện tại), đối chiếu file Excel với `summary.json` và
   `evaluation/test.json`; gộp D040–D048 vào tracker và cập nhật RESULTS.
2. ViHSD: 746/6680 mẫu test trùng văn bản với train sau khi chuẩn hóa NFC, chữ thường, `_` thành khoảng trắng và
   gộp khoảng trắng. Tính thêm F1 trên phần không trùng từ `predictions.json`.
3. ViANLI và ViHSD: bootstrap theo mẫu test kết hợp seed, vì CI theo seed chưa tính dao động do chọn mẫu test.
4. RQ3: tổng hợp tải, entropy, NMI và F1 theo lớp từ diagnostics đã có.

### Trước khi chạy

GVHD góp ý RQ và danh sách ô → kiểm tra run-1300..1539 chưa có trên W&B → bench lane `check` → chạy theo lịch.

### Lịch chạy tuần 17–20/12/2026

Config mới: exp-180/181 (O, ViANLI/ViHSD), exp-182/183/186 (D, ViANLI/ViHSD/SST-2, CLS), exp-184 (D, ViHSD frozen,
mean), exp-185 (M-cls, SST-2). Mỗi phiên Kaggle chạy hai lane, mỗi lane một GPU; hai lane được cân để kết thúc gần nhau.

| Khi nào | Tài khoản | `GROUP_SET` | Nội dung | Run ID | Giờ phiên ước tính | `BUDGET_HOURS` |
|---|---|---|---|---|---|---|
| Trước, trên Colab Pro | — | `d049`, lane `check` | Bench 10 điều kiện | tự cấp | khoảng 0.5 | — |
| Trước 7:00 thứ Bảy 19/12 | A (5 giờ) | `d049` | ViANLI full FT, seed 50–71 | 1300–1365 | 3.8 | 4.7 |
| Trước 7:00 thứ Bảy 19/12 | B (5 giờ) | `d049` | ViHSD full FT, seed 42–51 | 1366–1395 | 4.0 | 4.7 |
| Trước 7:00 thứ Bảy 19/12 | C (2 giờ) | `d049` | ViANLI full FT, seed 42–49 | 1396–1419 | 1.5 | 1.75 |
| Thứ Sáu 18/12 | 5 máy Colab Free | `d049_colab`, f01–f05 | ViHSD full FT, seed 52–61 (2 seed mỗi máy) | 1420–1449 | 1.7 | 2.5 |
| Thứ Bảy 19/12, sau khi Colab reset | 5 máy Colab Free | `d049_colab`, f06–f10 | ViHSD full FT, seed 62–71 (2 seed mỗi máy) | 1450–1461, 1492–1500, 1517–1525 | 1.7 | 2.5 |
| Sau 7:00 thứ Bảy 19/12 | A | `d049_sat` | SST-2 full FT, seed 42–56 | 1501–1516, 1526–1539 | 3.9 | 11.5 |
| Sau 7:00 thứ Bảy 19/12 | B | `d049_sat` | ViHSD frozen, seed 42–56 | 1462–1491 | 6.9 | 11.5 |
| Từ thứ Bảy 19/12 | C | — | Dự phòng: lane Colab bị ngắt, run lỗi | ID mới | — | — |

Giờ phiên gồm khoảng 0.2 giờ cài đặt, tính từ 6.5 / 15 / 25 / 14 phút mỗi run ViANLI / ViHSD / ViHSD frozen / SST-2.
Run dừng giữa chừng vì chạm `BUDGET_HOURS` vẫn có trạng thái completed và có test; loại các run có
`time_budget.stopped_early=true` trong manifest khỏi phân tích và chạy lại bằng ID mới. Mọi phiên dùng cùng một commit.
Colab Free chạy bằng `notebooks/colab_free_lane.ipynb`, tài khoản và `HF_TOKEN` của từng người chạy; W&B offline, artifact
(không có checkpoint) chép sang Drive mỗi phút. Ba head của một seed luôn cùng một máy; khi báo cáo nêu rõ ViHSD chạy trên
hai nền tảng. Gộp bằng `scripts/collect_runs.py`.

## D028 — so sánh head gốc và MoE theo use case, hạn 2026-12-17

| Dataset | Backbone | Head gốc full FT | MoE full FT | MoE frozen | MoE 2 giai đoạn | Lane |
|---|---|---|---|---|---|---|
| MNLI (lớn) | RoBERTa-base | exp-041 run-100 | exp-042 run-110 | exp-043 run-120 | — | a0, a1, b0 |
| ANLI (lớn, khó) | RoBERTa-base | exp-044 run-140 | exp-045 run-150 | exp-046 run-160 | — | c0, c1, d0 |
| SST-2 (dễ) | RoBERTa-base | exp-047 run-130 | — | — | exp-048 → exp-049 (run-131/132) | b1 |
| ViANLI (nhỏ) | PhoBERT-base | exp-050 run-170 | — | — | exp-051 → exp-052 (run-171/172) | d1 |
| ViHSD (nhỏ) | PhoBERT-base | exp-053 run-173 | — | — | exp-054 → exp-055 (run-174/175) | d1 |

Trạng thái 2026-12-03: MNLI (run-100/110/120) và SST-2 (run-130..132) seed 42 đã chạy xong,
đã collect; còn ANLI (c0, c1, d0) và ViANLI/ViHSD (d1).

## D029 — sweep LR head trên MNLI và SST-2 (chọn bằng validation)

| Dataset | Cấu hình | LR head / router | Experiment | Run | Lane |
|---|---|---|---|---|---|
| MNLI | Head gốc full FT | 1e-4 / — | exp-058 | run-180 | d029/a0 |
| MNLI | MoE full FT | 2e-5 / 2e-5 | exp-059 | run-190 | d029/a1 |
| MNLI | MoE frozen | 3e-4 / 9e-5; 1e-3 / 3e-4 | exp-056, exp-057 | run-200, 201 | d029/b0 |
| SST-2 | MoE frozen → stage 2 | 3e-4 / 9e-5 | exp-060 → exp-061 | run-210 → 211 | d029/b1 |
| SST-2 | MoE frozen → stage 2 | 1e-3 / 3e-4 | exp-062 → exp-063 | run-212 → 213 | d029/b1 |
| SST-2 | Head gốc full FT | 1e-4 / — | exp-064 | run-214 | d029/b1 |

Chạy bằng notebook với `GROUP_SET="d029"` trên hai tài khoản (A: a0+a1, B: b0+b1), khoảng 2 giờ
mỗi tài khoản. Trước khi chạy, kiểm tra run-180..214 chưa có trên W&B. Sau khi collect, chọn
LR theo validation macro F1 cho từng regime; chênh lệch dưới khoảng 0.003 với 1 seed xem là hòa và
giữ config D028. Config được chọn mới nhận seed bổ sung.

Thứ tự trên mỗi tài khoản Kaggle (T4 x2, `notebooks/d028_kaggle_lanes.ipynb`):
1. Push code; mỗi tài khoản đặt `ACCOUNT`, chạy `RUN_MODE="smoke"`; cả hai lane phải `ok`.
2. `RUN_MODE="full"`, Save & Run All (Commit). Test chạy tự động sau mỗi full run.
3. Tải output, gộp bằng `python scripts/collect_runs.py --source <dir> ... --dest runs`,
   rồi `python scripts/aggregate_results.py --runs-dir runs --output-dir runs/analysis`.
4. Retry hoặc seed mới dùng ID còn trống trong dải của lane (run-1X6..1X9) và đối chiếu W&B.

## D030 — frozen kéo dài epoch và ablation balance loss (sau D029)

Kết quả D029 (seed 42): full FT không nhạy LR head (±0.003); frozen tốt nhất ở LR head 1e-3 /
router 3e-4 nhưng best epoch = epoch cuối (MNLI 5/5, SST-2 20/20); stage 1 tốt hơn không cho
stage 2 tốt hơn; mọi run MoE dồn khoảng 0.45–0.50 tải vào expert 0 và 3.

| Dataset | Cấu hình | Thay đổi | Experiment | Run | Lane |
|---|---|---|---|---|---|
| MNLI | MoE frozen | exp-057, 12 epoch | exp-065 | run-220 | d030/a0 |
| ANLI | MoE frozen | exp-046, LR 1e-3 / 3e-4, 15 epoch | exp-066 | run-230 | d030/a1 |
| SST-2 | MoE frozen | exp-062, 50 epoch | exp-067 | run-231 | d030/a1 |
| SST-2 | Two-stage, coef 0.1 | từ exp-060 → recipe exp-061 | exp-068 → exp-069 | run-240 → 241 | d030/b0 |
| SST-2 | Two-stage, coef 0.5 | từ exp-060 → recipe exp-061 | exp-070 → exp-071 | run-242 → 243 | d030/b0 |
| ViHSD | Two-stage, coef 0.1 | từ exp-054 → recipe exp-055 | exp-072 → exp-073 | run-250 → 251 | d030/b1 |
| ViHSD | Two-stage, coef 0.5 | từ exp-054 → recipe exp-055 | exp-074 → exp-075 | run-252 → 253 | d030/b1 |

Đối chứng coef 0: SST-2 run-210 → 211, ViHSD run-174 → 175. Báo cáo val/test macro F1, tải
expert, entropy và routing theo lớp; cân bằng không đồng nghĩa chuyên biệt hóa. Frozen kéo dài
trả lời "frozen bị giới hạn bởi ngân sách epoch đến mức nào", không thay kết luận full FT.
Chạy `GROUP_SET="d030"` trên hai tài khoản (A: a0+a1 khoảng 3 giờ; B: b0+b1 khoảng 1.5 giờ).
Kiểm tra run-220..253 chưa có trên W&B trước khi chạy.

**Đề xuất chờ GVHD duyệt (2026-12-03): early stopping cho stage frozen.** Chưa triển khai.
- Stage 1 (warm-up head) của SST-2/ViANLI/ViHSD (exp-048/051/054): giảm từ 50 xuống tối đa
  20 epoch, early stopping patience 5 lượt validation, min_delta 0.001, giữ LR head 1e-4,
  router 3e-5. Kết quả báo cáo là stage 2; stage 1 ghi epoch dừng.
- MNLI/ANLI frozen (exp-043/046): patience 5 lượt đánh giá giữa epoch, giữ trần epoch.
- Không áp dụng cho full FT (3–7 epoch, scheduler tính theo tổng epoch).
- Bằng chứng: mô phỏng trên ViHSD frozen exp-032/034/035/036 (LR thấp, 50 epoch), patience 5
  dừng ở epoch 9–18, val F1 thấp hơn best 0.05–0.08; patience 10 gần như không tiết kiệm.
  Head frozen cải thiện chậm tới epoch 40–47. Chưa biết head stage 1 yếu hơn có làm stage 2
  kém đi không; nếu còn GPU, ablation ViHSD stage 1 early stop vs 50 epoch.
- Nếu được duyệt: thêm `training.early_stopping`, ghi D031; nếu chưa, lane chạy như config hiện tại.

Lịch dự kiến: 3–4/12 smoke GPU; 5–6/12 full seed 42 trên 4 tài khoản; 7–10/12 thêm seed
cho SST-2/ViANLI/ViHSD và chạy lại run lỗi; dừng GPU 11/12; 12–16/12 viết báo cáo, làm slide.
Mọi số là validation để phát triển; test chỉ báo cáo kèm gap theo D028.

## D031 — bổ sung ô đối chứng P1 (sau D030)

| Nhóm | Dataset | Cấu hình | Experiment | Run | Lane |
|---|---|---|---|---|---|
| P1.1 head gốc frozen | ViHSD | LR head 1e-4; 1e-3 | exp-076, exp-077 | run-260, 261 | d031/a0 |
| P1.1 head gốc frozen | ViANLI | LR head 1e-4; 1e-3 | exp-079, exp-080 | run-270, 271 | d031/a1 |
| P1.1 MoE frozen coef 0.1 | ViHSD | LR 1e-3 / 3e-4 (đối xứng với exp-072) | exp-078 | run-272 | d031/a1 |
| P1.1 control C1 frozen (E=1, mean) | ViHSD | LR head 1e-4; 1e-3 | exp-090, exp-091 | run-262, 263 | d031/a0 |
| P1.1 control C1 frozen (E=1, mean) | ViANLI | LR head 1e-4; 1e-3 | exp-092, exp-093 | run-273, 274 | d031/a1 |
| P1.2 MoE full FT coef 0.1 | ViHSD | LR head/router 2e-5 chung; 1e-4 / 3e-5 | exp-081, exp-082 | run-280, 281 | d031/b0 |
| P1.2 MoE full FT coef 0.1 | ViANLI | LR head/router 2e-5 chung; 1e-4 / 3e-5 | exp-083, exp-084 | run-290, 291 | d031/b1 |
| P1.3 two-stage coef 0.1 | ViANLI | stage 1 LR 1e-4 → stage 2 recipe exp-052; LR 1e-5 | exp-085 → exp-086, exp-087 | run-300 → 301, 302 | d031/c0 |
| P1.3 two-stage coef 0.1 | ViANLI | stage 1 LR 1e-3 → stage 2 recipe exp-052 | exp-088 → exp-089 | run-310 → 311 | d031/c1 |

Chạy `GROUP_SET="d031"` trên ba tài khoản (A: a0+a1 khoảng 2 giờ; B: b0+b1 khoảng 35 phút;
C: c0+c1 khoảng 25 phút). Kiểm tra run-260..311 chưa có trên W&B trước khi chạy; retry dùng ID
còn trống trong dải lane. Test chạy sau mỗi run chỉ để báo cáo. Sau khi collect: so mỗi ô với đối chứng —
head gốc frozen → C1 frozen (pooling + MLP) → MoE frozen (routing) (ViHSD run-174/250/252/272;
ViANLI run-171/300/310), MoE full FT vs
head gốc full FT (run-173, run-170), ViANLI two-stage coef 0.1 vs run-172. Kiến trúc có cấu hình
tốt nhất theo validation đi tiếp vào seed 43, 44 trên một commit sạch.

## D032 — MoE full FT có balance loss trên tập tiếng Anh (sau D031)

| Dataset | Cấu hình | Thay đổi | Experiment | Run | Lane |
|---|---|---|---|---|---|
| MNLI | MoE full FT | exp-059 (run-190), coef 0 → 0.1 | exp-094 | run-320 | d032/a0 |
| ANLI | MoE full FT | exp-045 (run-150), coef 0 → 0.1 | exp-095 | run-330 | d032/a1 |
| SST-2 | MoE full FT một giai đoạn | head exp-048, recipe exp-047, LR head/router 1e-4 / 3e-5, coef 0.1 | exp-096 | run-331 | d032/a1 |

Chạy `GROUP_SET="d032"`, `ACCOUNT="A"` (a0 khoảng 2 giờ, a1 khoảng 1.5 giờ). Kiểm tra run-320..331
chưa có trên W&B. So với run-190/150 (coef 0) và Dense run-100/140/130; báo cáo thêm tải expert và
routing theo lớp để xác nhận router không còn dồn về 2 expert.

## D033 — quét cấu hình full FT trước đợt nhiều seed (sau D032)

| Dataset | Head | Cấu hình mới (mức 2e-5 / 7 epoch đã có) | Experiment | Run | Lane |
|---|---|---|---|---|---|
| ViHSD | head gốc | LR 1e-5; LR 3e-5; 10 epoch | exp-097, 098, 099 | run-340, 341, 342 | d033/a0 |
| ViANLI | head gốc | LR 1e-5; LR 3e-5 | exp-103, 104 | run-343, 344 | d033/a0 |
| ViHSD | MoE | LR encoder 1e-5; 3e-5; 10 epoch | exp-100, 101, 102 | run-350, 351, 352 | d033/a1 |
| ViANLI | MoE | LR encoder 1e-5; 3e-5 | exp-105, 106 | run-353, 354 | d033/a1 |

Chạy `GROUP_SET="d033"`, `ACCOUNT="A"` (mỗi lane khoảng 1 giờ). Kiểm tra run-340..354 chưa có trên
W&B. Sau khi collect, chọn theo quy tắc D033 rồi ghi D034 (cấu hình + commit khóa) trước đợt seed.

## D034 — đợt seed trên cấu hình full FT đã khóa (sau D033)

| Lane | Tài khoản | ViHSD (seed, mỗi seed 2 run) | ViANLI (seed, mỗi seed 2 run) | Run | Thời gian |
|---|---|---|---|---|---|
| a0 | A | 42, 43 | 42 | run-400..405 | khoảng 68 phút |
| a1 | A | 44, 45 | 43 | run-410..415 | khoảng 68 phút |
| b0 | B | 46, 47 | 44 | run-420..425 | khoảng 68 phút |
| b1 | B | 48, 49 | 45 | run-430..435 | khoảng 68 phút |
| c0 | C | 50 | 46, 47, 48 | run-440..447 | khoảng 64 phút |
| c1 | C | 51 | 49, 50, 51 | run-450..457 | khoảng 64 phút |

Trong mỗi seed, run head gốc đứng trước run MoE. Ba tài khoản phải checkout cùng một commit. Kiểm tra
run-400..457 chưa có trên W&B. Sau khi collect: kiểm tra `git_commit` giống nhau ở mọi manifest, rồi
phân tích theo D034.

Trạng thái 2026-12-07: hoàn tất 40/40 run, cùng commit `3b2c92b`; kết quả ở DECISIONS (D034 — kết quả)
và RESULTS mục 9.

## D037 — projection trước router; router ReLU trên MNLI (2026-12-08)

1. Commit code + config D037. Smoke trên Kaggle: `python scripts/run_lanes.py --group-set d037 --account A --mode smoke`
   (tương tự B, C) trước khi chạy full.
2. Kiểm tra run-520..523, run-530..536 và run-540..546 chưa có trên W&B. Chạy full `--group-set d037`, tài khoản A
   (lane a0, a1: MNLI ReLU, khoảng 3 giờ 40 phút mỗi lane) và B (lane b0, b1: projection hai phạm vi, đủ ba cách
   huấn luyện trên ViHSD và ViANLI, seed 42, khoảng 1 giờ 45 phút mỗi lane).
3. Projection: bảng theo ô (dataset × cách huấn luyện) như RESULTS 10.2, so với top-2 tham chiếu cùng ô, kèm routing. ReLU MNLI: bảng như RESULTS mục 10.1,
   đối chiếu top-2 exp-059 và top-1 exp-137. Chưa chạy nhiều seed; đợt seed chỉ sau khi chốt cấu hình.
4. Ghi kết quả vào RESULTS và D037; hướng tiếp theo chờ GVHD.

## D035 — router top-1 Switch và router ReLU (sau D034)

Thứ tự công việc:
1. Cài đặt theo D035: `normalize_weights`, router ReLU + L1 có cân bằng tải, controller λ trong engine,
   `gates`/`active_mask` trong `aux`, cập nhật diagnostics và `scripts/analyze_routing.py`; test hồi quy cho
   config D034 và test mới. Commit sạch.
1b. Đã xong 2026-12-08: code, test (91 test qua) và config screening.
2. Screening seed 42 theo D035 (12 run: hai mức độ thưa × ba biến thể a/b/c × hai dataset, fallback argmax):
   `GROUP_SET="d035"`, `ACCOUNT="A"`, lane a0 (run-460..465) và a1 (run-470..475), khoảng 60 phút mỗi lane.
   Kiểm tra run-460..475 chưa có trên W&B. Chọn biến thể theo quy tắc ghi trong D035.
2b. Song song với screening: top-1 Switch seed 42 trên mọi dataset và cách huấn luyện, `GROUP_SET="d035_top1"`,
   tài khoản B (lane b0, b1) và C (c0, c1), 15 run, khoảng 2 giờ 35 phút đến 2 giờ 50 phút mỗi lane. Cùng commit với
   screening. Kiểm tra run-480..514 chưa có trên W&B.
3. Khóa commit, tạo config và lane cho đợt seed 42–51 của router ReLU (hai biến thể đã chọn × hai dataset,
   40 run). Top-1 nhiều seed quyết định sau khi có kết quả một seed. Mọi run cùng `git_commit`.
4. Phân tích ghép cặp với top-2 của D034, kèm routing (tải, số expert active thực đo, entropy).
5. Sau đó D036: đợt seed mở rộng theo thứ tự ViHSD, SST-2, MNLI, ANLI, ViANLI, chờ GVHD xác nhận số seed
   và MoE dùng cho đợt này.

## Follow-up exp-040 — 2026-12-02

Kế thừa exp-039 và giảm riêng encoder LR 1e-5→3e-6; giữ head/router LR=3e-5,
checkpoint exp-035, seed, dữ liệu, budget và checkpoint rule. Chỉ diễn giải như
phép so LR encoder nếu exp-039 đã chạy với cùng checkpoint/protocol. So curves,
best validation macro F1 và generalization gap; không dùng test để chọn. Chưa cấp
run ID.

## Follow-up exp-039 — 2026-12-02

Chạy `configs/experiments/vihsd/exp-039.yaml` từ cùng best checkpoint exp-035 như
exp-038, chỉ giảm head LR 1e-4→3e-5. Giữ encoder/router LR, seed, dữ liệu, budget
và checkpoint rule. So đường cong train/validation và best validation macro F1 với
exp-038; không dùng test để chọn. Đây là một run screening, chưa đăng ký run ID.

## Fine-tuning toàn mô hình tiếp từ exp-035 — 2026-12-01, D025

Theo góp ý thầy, exp-038 kế thừa cấu hình ViHSD exp-035 và khởi tạo từ best
checkpoint exp-035. Mở encoder và train toàn bộ tham số; dùng encoder LR=1e-5,
head LR=1e-4, router LR=3e-5, thêm 7 epoch và chọn best validation macro F1.
Checkpoint truyền vào `training.initial_checkpoint` khi chạy. Đây là pha tiếp nối
trọng số mới với optimizer mới, không resume trạng thái optimizer. Không dùng test;
giữ nguyên artifact/checkpoint exp-035 và đăng ký run ID mới sau đối chiếu storage/W&B.

## Roadmap thiết kế MoE trên ViHSD với CE — 2026-11-30, D020

Đây là thứ tự ưu tiên mới cho đợt phát triển ít tài nguyên, thay thứ tự screening
rộng ở các mục lịch sử bên dưới. Chạy một yếu tố mỗi lần, không tích Descartes.
Nhánh weighted CE exp-030/031 được phân tích riêng. Theo D022, exp-032/033 đã
chuyển sang CE + masked mean, kế thừa exp-034 để so riêng router LR.

### Câu hỏi và điều kiện so sánh

1. Cấu hình MoE frozen có thể cải thiện chất lượng so với original frozen dưới CE
   trên ViHSD không? Bằng chứng cần: validation để phát triển, shared-seed confirmation
   và test sau khóa. Không khẳng định trước MoE thắng hoặc khái quát qua dataset.
2. Nếu có lợi ích, routing đóng góp gì ngoài representation và capacity? Bằng chứng
   cần: single-expert controls cùng pooling/expert style, capacity control và ablation
   trên cấu hình cuối; routing theo class chỉ là mô tả, không chứng minh specialization.

Mốc có sẵn: MoE exp-021 (CE, CLS, E=4,k=2,H=512, head/router LR=1e-4,
coef=0.01) và original exp-029 (CE, native head, classifier LR=1e-3).
Đối chiếu manifest/config/data trước khi tái dùng; full fine-tuning C1/C2 cũ không
thay thế controls frozen. Không chạy lại mốc chỉ để có tên experiment mới.

Thiết lập cố định: pretrained PhoBERT-base/revision đã pin, frozen encoder nhưng
dropout theo train/eval hiện hành, cùng segmented train/validation/max_length=128,
CE với class_weights=null, batch16, seed42 để screening, tối đa50 epoch, không
early stopping, validation mỗi epoch và chọn best macro F1. Giữ head LR=1e-4
trong các phép thử MoE này; đây là LR kế thừa, chưa bảo đảm tối ưu cho mọi thiết kế.
Không dùng test. Mỗi full run có experiment/run ID mới và smoke riêng trước launch.

### Năm khối thực nghiệm theo thứ tự

B1 đã có config `configs/experiments/vihsd/exp-034.yaml` (D021), kế thừa exp-021
và chỉ đổi `model.head.pooling: mean`; chưa chạy GPU hoặc đăng ký run ID.

| Khối | Thử nghiệm và số full run mới | Giữ cố định / mốc | Câu hỏi và quyết định |
|---|---|---|---|
| B1 — representation | CLS hiện có so masked mean: 1 run | So exp-021, mọi thông số khác giữ nguyên | Representation frozen đầu vào có hạn chế chất lượng? Mean chỉ là giả thuyết; nếu không cải thiện, giữ CLS. Masked mean hiện bao gồm special tokens có mask=1. |
| B2 — tối ưu router | Router LR=3e-5,3e-4 đã screen; coef=0,0.1 là exp-035/036 tiếp theo | Pooling=mean; router LR=3e-5 từ exp-032 là anchor screening, coef reference=0.01. Khi thử coef, giữ LR router đã chọn. | Router cần tốc độ cập nhật khác head không? Auxiliary có giúp F1 không? Chênh macro F1 LR còn cần nhiều seed; không chọn coef chỉ vì histogram đẹp hơn. |
| B3 — conditional computation | exp-037: k=4 so k=2 tại E=4 | Kế thừa exp-035 (mean, CE, router LR=3e-5, coef=0) và chỉ đổi k | Sparse selection có lợi chất lượng/chi phí so all-expert learned mixture? k=4 vẫn có learned weights, không phải uniform averaging. |
| B4 — controls và ablation | C1:E=1,k=1,H=512 và C2:E=1,k=1,H=2051: 2 run; ablation bổ sung theo claim | Cùng frozen encoder, CE, pooling, activation/dropout và budget của MoE được giữ; controls coef=0 | Lợi ích có vượt một MLP nhỏ và MLP khớp tổng capacity? H2051 chỉ khớp tổng tham số với E4/H512 không shared expert ở d768/C3; không khớp active compute. Nếu thay cấu trúc, tính lại. |
| B5 — xác nhận | Thêm seed123/2026 cho selected MoE, original và C1/C2: 8 run nếu seed42 của bốn hệ thống tái dùng được | Khóa cấu hình development trước khi chạy; dùng cùng danh sách seed | Báo mean/sample SD,n và paired differences mô tả; ba seed chưa phải xác nhận cuối. Nếu lợi ích chỉ nằm ở seed42, không tiếp tục tuyên bố thiết kế tốt hơn. |

Trong mỗi bước, so từng ứng viên với cùng anchor đã chọn trước launch. Sau khi
đánh giá toàn bộ ứng viên của bước đó mới chọn anchor bước sau; lưu cả các kết quả
âm. Đây là search tuần tự có điều kiện, không tìm mọi tương tác hoặc tối ưu toàn cục.
Nếu ghép các thay đổi chưa từng cùng xuất hiện trong một run, phải chạy cấu hình ghép
riêng; không cộng các delta F1 để dự báo. Nếu khẳng định một thành phần của cấu hình
cuối hữu ích, bỏ riêng thành phần đó trên cấu hình cuối để ablate, tái dùng run cũ
chỉ khi các yếu tố còn lại khớp. Số ablation phụ thuộc thành phần được giữ.

Không kết luận routing hữu ích chỉ vì MoE thắng original: native head khác pooling,
dropout và capacity. So với C1/C2 mới giúp loại trừ các giải thích này. Controls dùng
LR kế thừa để giới hạn ngân sách; nếu bất ổn, cần kiểm tra LR phù hợp trước kết luận.
Không bắt MoE phải thắng original mới được khảo sát, nhưng nếu controls ngang/tốt hơn,
ưu tiên giải pháp đơn giản và ghi nhận giới hạn của routing.

### Gate, số liệu cần lưu và ngân sách

- Metric quyết định là best validation macro F1; xem thêm per-class precision/recall/F1,
  confusion, predicted counts, curve và các epoch lân cận best. Không tự đặt ngưỡng
  significance từ một seed; chênh lệch nhỏ/đỉnh đơn lẻ là chưa rõ, có thể xác nhận thêm
  một seed trước khi mở rộng search. Validation đã dùng nhiều lần có selection bias.
- Routing tại best: assignment share, coverage, mean probabilities và entropy theo class.
  Chỉ kết luận tải ở split/checkpoint quan sát được; cân bằng không đồng nghĩa F1 tốt.
- Lưu full run hoặc tối thiểu manifest, resolved config, labels, summary, metrics JSONL,
  console và diagnostics/validation.json; giữ best weights/HF config/source nếu có.
  Đối chiếu confusion tính lại với summary để tránh dùng nhầm diagnostics run khác.
- Đo elapsed time/VRAM cùng scope, total/trainable/head parameters và ghi ngân sách
  tuning của mỗi head. Một seed chỉ dùng screening, không suy ra significance.
- Gói đầu tiên: 3 full run mới (mean pooling, router LR thấp, router LR cao trên
  pooling đã chọn); không cần đợi exp-031 để bắt đầu nhánh CE. Nếu cả ba không cho
  tín hiệu đáng giữ, xem lại lỗi/representation trước khi tự động mở rộng grid.
- Core B1–B4: tối đa8 full run mới trước ablation/ghép; B5 thêm8, tổng16 nếu đủ điều
  kiện tái dùng mốc. Đây là trần planning, không phải quota phải chạy hết; smoke và
  retry dùng ID riêng. Ablation, retune hoặc config ghép chưa được tính trong16.
- Exp-021/030 từng ghi khoảng3.84 giờ T4 từ data preparation tới diagnostics mỗi run.
  Dự toán thô: 3 run khoảng11.5 giờ; 8 run khoảng30.7 giờ; 16 run khoảng61.4 giờ phiên
  GPU. Không phải kernel GPU time hoặc cam kết runtime: controls/k=4/khác máy có thể
  lệch. Nếu không đủ ngân sách, giảm số nhánh optional, không hạ epoch riêng cho ứng viên.

### Chỉ mở các nhánh sau khi core có tín hiệu hoặc một giả thuyết lỗi cụ thể

| Ưu tiên sau core | Thành phần | Phép thử tối thiểu và giới hạn |
|---|---|---|
| 1 | Residual | false→true: 1 run, giữ mọi yếu tố khác; kiểm tra giá trị của đường giữ representation gốc. |
| 2 | Số expert E | 4→2 hoặc8, từng run giữ H512,k2; thay capacity. E2/k2 dùng tất cả expert, không còn sparse selection. Cập nhật capacity control nếu giữ thiết kế mới. |
| 3 | Capacity/regularization expert | H512→256 hoặc1024 khi có lý do về capacity; dropout0.1→0.2 nếu curve gợi ý overfit. Chỉ chọn một nhánh, không chạy mọi tổ hợp. |
| 4 | Shared expert | Thêm một MLP luôn hoạt động; tăng total/active compute, cần control tương ứng. Không thêm cùng lúc với residual. |
| Hoãn | Activation hoặc router mới | GELU/ReLU/SiLU đã hỗ trợ nhưng ưu tiên thấp. Scoring hiện chỉ linear, selection chỉ top-k; router MLP/cosine/noise cần thiết kế và implementation/test/decision mới trước config. |

Không ưu tiên top-1 trong đợt này: normalized selected weight bằng1 khiến task loss
không có gradient hữu ích tới router qua weight; hard indices không khả vi. So top1
với top2 dưới implementation hiện tại không chỉ thay sparsity. Không tự đổi estimator.

Sau development, chỉ mở weighted CE cho shortlist nếu nhánh loss cung cấp lý do rõ.
Chuyển sang ViANLI là kiểm tra phạm vi sau khi chốt hướng ViHSD, chưa suy ra tính tổng
quát. Finalist/baseline/seed cuối và statistical protocol phải khóa trước test theo
THESIS_SPECIFICATION; kế hoạch10–15 shared seeds cuối chưa được thay bằng B5 ba seed.
Đã tạo config B2 exp-035/036 theo D023 và exp-037 cho B3 theo D024; chưa đặt chỗ
run ID, chạy GPU hoặc nhập metric CSV cho exp-037.

## Config router LR đã chuẩn bị — 2026-11-30, D022 thay D019

ViHSD exp-032/033 kế thừa CE + masked mean exp-034, router LR 3e-5/3e-4, head LR
giữ 1e-4. Sau screening, exp-032 (3e-5) là anchor B2 tạm thời; exp-035/036 lần
lượt kiểm tra balance coefficient 0/0.1, giữ mọi yếu tố khác. Chưa suy ra ưu thế
nhiều seed. Không đổi objective/pooling giữa mốc và biến thể; không sửa config đã
chạy. Smoke trước full, cấp ID mới đã đối chiếu W&B/storage.

## Đối chứng weighted CE trên ViHSD — 2026-11-30, D018

Chạy configs/experiments/vihsd/exp-031.yaml: original frozen kế thừa exp-029,
classifier LR 1e-3, cùng weights TRAIN với exp-030, seed 42, 50 epoch và chọn best
validation macro F1. Đối chiếu exp-029/031 và exp-030/031 bằng metric, confusion
và chi phí; không so validation loss khác objective. Chưa chạy GPU/đặt chỗ run ID.
Sau đó chốt objective cho đợt router screening, không đổi loss đồng thời với router.
Ưu tiên một thay đổi router mỗi lần thay vì sweep rộng; giữ mốc MoE tương ứng và
original cùng objective. LR hiện chọn bằng CE chưa bảo đảm tối ưu cho weighted CE.
Smoke trước full; dùng ID mới đã đối chiếu W&B/storage, giữ artifact và diagnostics.

## Bước tiếp theo trên ViHSD — 2026-11-29, D017

Ưu tiên một run screening weighted CE: configs/experiments/vihsd/exp-030.yaml,
kế thừa exp-021, seed 42, weights từ TRAIN local theo D017. Chỉ đổi task loss/weights;
giữ 50 epoch, LR head/router 1e-4 và best validation macro F1, chưa early stopping.
So macro F1, per-class precision/recall/F1 và confusion tại best checkpoint với exp-021.
Nếu giữ ứng viên, kiểm tra original cùng objective và xác nhận seed sau screening;
chưa ưu tiên sweep router LR. Smoke trước full, dùng run ID mới đã đối chiếu W&B/storage;
không dùng allocator CSV chưa gộp từ các session độc lập để tránh trùng tên run cũ.
Config mới chưa được chạy GPU hoặc đăng ký run ID.

## Ưu tiên hiện tại — 2026-11-26, D015: frozen encoder, tối ưu MoE head

Người dùng xác nhận stage 0–1 đã chạy. CSV ghi stage 1 completed nhưng verification
còn unverified; cần đối chiếu W&B/resolved config/artifact trước khi dùng làm bằng
chứng. Các ghi chú "chưa chạy" bên dưới là hồ sơ setup, không phải trạng thái mới.

Đợt tiếp theo dùng pretrained PhoBERT-base đã pin, freeze toàn bộ encoder weights,
train router + experts + classifier. Không dùng encoder đã fine-tune ở stage 0.
Freeze weights giữ dropout encoder hoạt động khi train theo implementation hiện hành;
không coi representation là cố định giữa các forward train. Thay thế ưu tiên full
fine-tuning stage 2–3 cũ; giữ các câu hỏi routing nhưng dưới freeze policy mới.

### Đợt A — LR screening, 50 epoch

| Dataset | LR head/router | Experiment |
|---|---|---|
| ViANLI | 1e-4 / 3e-4 / 1e-3 | exp-018 / exp-019 / exp-020 |
| ViHSD | 1e-4 / 3e-4 / 1e-3 | exp-021 / exp-022 / exp-023 |

Baseline original frozen theo D016: ViANLI exp-024/025/026, ViHSD exp-027/028/029,
classifier LR 1e-4/3e-4/1e-3 theo thứ tự. Mỗi config 50 epoch, seed 42, batch 16,
CE, pretrained encoder frozen cùng revision/data/split/max_length với MoE. Original
giữ native head (pooling/dropout/capacity riêng), không có router hay auxiliary loss.
Mỗi loại head chọn LR riêng bằng validation macro F1, ngân sách tìm kiếm 3 run/dataset.
MoE ở bảng trên dùng head LR = router LR trong từng run: đây là tìm một LR chung,
chưa phải search độc lập router/head. Các phép thử router LR riêng ở đợt sau.

Mỗi config seed 42, batch 16, 50 epoch, đánh giá validation mỗi epoch, checkpoint
theo macro F1 cao nhất (không lấy mặc định epoch cuối). Kế thừa M0 E=4,k=2,H=512,
CLS, CE, coef=0.01; head/router cùng LR để giới hạn screening ở 3 run/dataset.
Không đổi dữ liệu, segmentation, max_length hoặc test. Chưa có early stopping;
50 epoch là budget thử nghiệm, chưa được chứng minh đủ hội tụ hoặc tối ưu.
Smoke giữ 1 epoch/64 train/32 validation; không diễn giải F1 smoke.

Group: configs/groups/{dataset}_phobert_frozen_head_lr.yaml. ID run-046..051 đã
đăng ký planned local, chưa đối chiếu W&B/storage. Tracker cũ 27 dòng được archive
nguyên trạng tại experiments/archive/experiment_tracker_2026-11-26.csv; tracker
hiện hành giữ 12 full run planned: MoE run-046..051 và original run-052..057.
Group baseline: configs/groups/{dataset}_phobert_frozen_original_lr.yaml.
Smoke dùng --auto-run-ids trên filesystem/tracker chung (run-058 trở lên);
full dùng ID planned trong group, không thêm cờ auto.
Retry nhận ID mới. Allocator không đọc archive; phải đối chiếu archive khi cấp ID
tường minh. Nhiều session độc lập cần cấp ID đã đối chiếu chung W&B/storage.
Không có run GPU mới từ tác vụ chuẩn bị.

### Các đợt sau — chỉ quyết định sau khi có learning curves

1. Chọn LR anchor theo best validation macro F1, kiểm tra per-class F1, gap
   train/validation, gradient và routing tại best checkpoint. Nếu best còn ở epoch
   cuối và curve còn cải thiện, cân nhắc budget dài hơn bằng experiment ID mới;
   nếu train tăng nhưng validation giảm, ưu tiên regularization, không tăng epoch mù.
2. Giữ head LR anchor, khảo sát riêng router LR (0.3x và 3x anchor); sau đó coef
   0/0.001/0.1 và k=4 so với k=2. Mỗi lần đổi một yếu tố, ID mới; chưa có YAML
   cho các đợt này. Top-1 có giới hạn gradient như mô tả stage 2 bên dưới.
3. Xác nhận ứng viên và reference frozen bằng [42,123,2026], kèm C1/C2 frozen
   cùng budget để phân biệt routing với capacity. Không dùng chênh lệch so stage
   0–1 khác freeze/budget để khẳng định lợi ích riêng của router.
4. Chỉ sau đó xét pooling/residual/expert, ablation và khóa finalist + seed/protocol
   trước test. Mục tiêu tối ưu là validation macro F1; chưa có bảo đảm F1 cao nhất.

## Kế hoạch PhoBERT-base classifier — 2026-11-24, D013

Người dùng chốt `vinai/phobert-base` cho cả ViANLI/ViHSD. Các mục 2026-11-23 phía
dưới được giữ làm hồ sơ, đã được kế hoạch này thay thế về thứ tự ưu tiên. Không tiếp
tục tìm backbone tốt nhất. Không có run GPU mới, finalist hoặc seed xác nhận đã khóa.

### Câu hỏi và bằng chứng cần thu

| Câu hỏi | Bằng chứng cần có | Điều chưa được suy ra |
|---|---|---|
| C1: MoE classifier có cải thiện chất lượng/độ ổn định so với original và MLP control trên PhoBERT-base? | Validation để phát triển; sau khóa có test nhiều seed chung, mean/sample SD, paired differences/CI theo protocol | Không mặc định MoE thắng; không tổng quát qua backbone/ngôn ngữ |
| C2: Thành phần nào tạo ra thay đổi và đánh đổi chi phí? | Phép so sánh từng thành phần, ablation trên cấu hình kết hợp, routing theo class và checkpoint, thời gian/VRAM | Routing khác nhau chưa chứng minh expert học chuyên môn; thêm tham số chưa chứng minh routing hữu ích |

Phải loại trừ giải thích thay thế: tăng capacity, đổi pooling/dropout, khác ngân sách
tuning, hoặc chọn cấu hình thuận lợi từ một seed. Kết quả âm vẫn có giá trị.

### Thiết lập chung và baseline chạy đầu tiên

| Experiment | Dataset/input | Backbone/head | Dữ liệu | max_length | Trạng thái |
|---|---|---|---|---:|---|
| exp-010 | ViANLI/cặp câu | PhoBERT-base/original HF | data/processed/vianli_segmented | 256 tổng cặp | Config sẵn; chưa chạy |
| exp-011 | ViHSD/một văn bản | PhoBERT-base/original HF | data/processed/vihsd_segmented | 128 | Config sẵn; chưa chạy |

- Model/tokenizer revision: `01daacda68afe13d83023d16ec647239e344a1e6`.
- Budget khởi đầu: full fine-tuning encoder, 7 epoch, batch 16, lr chung 1e-5,
  weight decay 0, CE không class weights; head/router LR null dùng LR chung.
  Đây là budget phát triển, chưa chứng minh tối ưu. Giữ nguyên trong mỗi phép so sánh.
- Không freeze weights encoder trong thí nghiệm chính. "Cố định backbone" nghĩa là
  giữ model/revision/chính sách fine-tune, không phải đặt freeze_backbone=true.
- Screening seed 42; development confirmation đề xuất [42, 123, 2026]. Xác nhận cuối
  dự kiến 10–15 seed chung, danh sách/số lượng/statistical protocol chưa khóa.
- Original giữ native HF head; khác pooling/nonlinearity/capacity với MoE phải được
  báo cáo. Pin model không khôi phục recipe segmentation lịch sử; xem manifests.
- Config mới không tự đăng ký một run từ xa. Khi launch, đối chiếu CSV/W&B/storage,
  cấp ID mới và giữ resolved config/artifact. Không dùng lại exp-005/006 để gán kết quả.
- Kiểm tra local 2026-11-24: bản ViHSD segmented có 2 text train rỗng và không có
  null; loader giữ chúng (24048 train), khác raw Hub lọc null còn 24046. Giữ nguyên
  chính sách trong các phép so sánh; nếu đổi chính sách phải cấp config/ID và provenance mới.
- Giai đoạn 1 đã có config/ID cụ thể theo bảng bên dưới (2026-11-25). Các biến thể
  giai đoạn 2–4 vẫn là nhãn thiết kế; tạo ID mới trước launch. Không chạy override MoE
  dưới exp-010/011 hoặc tạo config chứa cơ chế chưa được implementation hỗ trợ.

### Giai đoạn 0 — kiểm chứng dữ liệu và original (bắt buộc)

1. Kiểm tra schema, label mapping/split sizes và nguồn segmented; không segment hai lần.
   Đo độ dài token và tỷ lệ truncation trên train/validation, kiểm tra ví dụ cặp câu bị cắt.
   Không dùng nội dung/metric test để chọn max_length, preprocessing hoặc thiết kế.
2. Smoke mỗi dataset: 64 train/32 validation, 1 epoch, W&B tắt, ID riêng. Smoke chỉ
   kiểm tra pipeline/loss/checkpoint; nếu lớp hiếm vắng trong subset, không diễn giải F1.
3. Chạy exp-010/011 full seed 42. Nếu pipeline hợp lệ, kiểm tra baseline bằng hai seed
   123/2026 (ID run mới), trước khi mở rộng tìm kiếm MoE tốn kém.
4. Kiểm tra loss/gradient hữu hạn, checkpoint load lại được, validation per-class F1,
   confusion matrix, majority prediction và biến động giữa seed. Không đặt ngưỡng F1
   theo cảm tính; nếu collapse thì điều tra data/head/LR trước khi tăng độ phức tạp.

Đầu ra: baseline table, báo cáo truncation, artifact và chi phí. Mục tiêu 2 smoke +
6 full baseline cho hai dataset. Chưa có bằng chứng đã hoàn thành bất kỳ lượt nào.

### Giai đoạn 1 — reference MoE và đối chứng capacity (bắt buộc)

Reference M0: CLS → MoE(E=4,k=2,H=512,GELU,dropout=0.1) → shared final Linear,
không shared expert/residual, classifier_dropout=0, linear scoring, normalized top-k,
balance_loss_coef=0.01. Routing theo example sau pooling; encoder vẫn dense.

| Nhãn | Thiết kế | Mục đích | Hỗ trợ hiện tại |
|---|---|---|---|
| O | Original HF, exp-010/011 | Mốc hệ thống chuẩn | Có, config mới sẵn |
| C1 | Cùng pooling/expert/classifier của M0, E=1,k=1,H=512, coef=0 | Single MLP không routing có lựa chọn; không thêm baseline Linear lịch sử | Config exp-012/015 |
| C2 | Như C1, H=2051 | Đối chứng khớp tổng capacity M0 ở d=768, 3 nhãn | Config exp-013/016 |
| M0 | Reference MoE ở trên | Cặp so sánh đầu tiên với original/C1/C2 | Config exp-014/017 |

Khởi đầu seed 42 trên cả hai dataset; O đã có ở giai đoạn 0 thì không chạy lại.
C1 so với M0 gần số tham số của một expert; C2 gần tổng capacity. Không có một control
đồng thời khớp total parameters, active parameters và runtime; phải báo cả ba khi đo được.
Đếm head/router tách encoder. Với E=1, coef=0 loại auxiliary hằng số khỏi loss tổng.

Khởi tạo 2026-11-25: C1 có 790788 tham số head, C2 và M0 cùng 3156231 tham số
(tính cả router và final classifier, không tính encoder). Công thức đếm với hidden
encoder d, expert hidden H, E expert, C nhãn:
`E*(2*d*H + H + d) + (d+1)*E + (d+1)*C`.
H=2051 cho C2 khớp tổng này thay vì H=2048 lệch 4611 tham số. Router E=1 còn
được đăng ký nhưng không học từ classification loss; vì vậy khớp tổng đăng ký không
có nghĩa khớp số tham số có gradient, active compute hoặc runtime.

### Config thực thi giai đoạn 0–1 — 2026-11-25

| Thiết kế | ViANLI config | ViHSD config | Seed full ban đầu |
|---|---|---|---|
| O | configs/experiments/vianli/exp-010.yaml | configs/experiments/vihsd/exp-011.yaml | 42,123,2026 |
| C1 | configs/experiments/vianli/exp-012.yaml | configs/experiments/vihsd/exp-015.yaml | 42 |
| C2 | configs/experiments/vianli/exp-013.yaml | configs/experiments/vihsd/exp-016.yaml | 42 |
| M0 | configs/experiments/vianli/exp-014.yaml | configs/experiments/vihsd/exp-017.yaml | 42 |

Mỗi dataset có hai group tại `configs/groups/<dataset>_phobert_<tên>.yaml`:

| Tên group | ViANLI run ID dự kiến | ViHSD run ID dự kiến | Profile |
|---|---|---|---|
| stage0_baseline | run-023..024 | run-026..027 | Original full, seed 123/2026 |
| stage1_screening | run-034..036 | run-037..039 | C1/C2/M0 full, seed 42 |

Hai notebook main Kaggle/Colab chạy O tuần tự trên một GPU; notebook parallel chạy
hai config đồng thời trên hai GPU riêng. Group chính `phobert_original_pair_baseline.yaml`
dùng seed 42, run-022/025 cho full. Cell chuẩn bị notebook tạo group runtime từ group
chính, cấp run-020/021 và tắt W&B cho smoke. Parallel tách thành hai group một entry
để gọi hai runner đồng thời; runner gốc vẫn tuần tự. Direct `train.py` dùng cùng ID.
Không chạy lại baseline seed 42 qua option còn lại hoặc dùng lại cùng ID.

Smoke/full dùng cùng config nghiên cứu, lần lượt `--smoke-test`/`--no-smoke-test`.
Không gọi smoke trực tiếp bằng group có ID dành cho full; chọn option smoke notebook.
Kế thừa project người dùng đã đặt:
`cmoe_vianli`/`cmoe_vihsd`; không di chuyển run cũ, không thay budget khoa học.
ID trên mới đối chiếu checkout local, chưa đặt chỗ CSV hoặc kiểm tra W&B/storage
từ xa. Phải đối chiếu trước launch; nếu ID đã dùng thì sửa group sang ID mới.
Retry cấp ID mới. Chưa chạy GPU và không ghi metric hoặc claim completed.
Nếu đã có baseline full đúng fingerprint/seed/provenance, chỉ chạy các entry còn thiếu.

Lần lượt chạy cặp O rồi các seed xác nhận bổ sung (ví dụ):

```bash
# Smoke: chọn đúng một option trong notebook (ID riêng, W&B tắt).
python scripts/run_group.py --group-config configs/groups/phobert_original_pair_baseline.yaml --no-smoke-test
python scripts/run_group.py --group-config configs/groups/vianli_phobert_stage0_baseline.yaml --no-smoke-test
python scripts/run_group.py --group-config configs/groups/vianli_phobert_stage1_screening.yaml --smoke-test
python scripts/run_group.py --group-config configs/groups/vianli_phobert_stage1_screening.yaml --no-smoke-test
```

Mỗi lệnh chỉ chạy sau khi gate bước trước đạt; không Run All để bỏ qua kiểm tra dữ liệu,
truncation hoặc smoke. Thêm smoke giai đoạn 1 để kiểm chứng từng control/M0 trước full;
không tính các metric smoke vào bảng nghiên cứu. Seed ở group là development, chưa phải
tập seed xác nhận cuối được khóa.

Chỉ chuyển bước khi M0 có forward/backward/checkpoint/routing hợp lệ. Nếu không cải
thiện, vẫn ghi nhận và chỉ làm các phép thử có giả thuyết; không mặc định mở rộng grid.

### Giai đoạn 2 — số expert, selection và balance loss (bắt buộc, có giới hạn)

Mỗi hàng đổi đúng một yếu tố so với M0; O/C1/C2 vẫn là mốc đối chứng. Không chạy
tích Descartes. Các giá trị dưới đây là đề xuất screening, không phải lựa chọn tốt nhất.

| Thành phần | Giá trị reference → biến thể | Câu hỏi | Hỗ trợ |
|---|---|---|---|
| Số expert E | 4 → 2, 8; giữ k=2,H=512 | Thêm expert hữu ích hay chỉ tăng capacity? | Có |
| Selection k | 2 → 1, 4; giữ E=4 | Sparse so với dense learned mixture; k=4 kích hoạt toàn bộ expert | Có |
| Balance coefficient | 0.01 → 0, 0.001, 0.1 | Cân bằng assignment có giúp F1 hay gây ràng buộc quá mạnh? | Có |

Tối đa 7 cấu hình mới/dataset/seed. So E với H cố định làm thay đổi total capacity;
không kết luận số expert độc lập capacity nếu chưa có control khớp tham số ở giai đoạn 5.
Đo histogram assignment, probability mass và entropy theo class tại best validation checkpoint.
Diagnostic tổng hợp chưa đủ chứng minh ổn định routing theo từng epoch; nếu cần phải
bổ sung logging có scope/checkpoint rõ trước khi chạy.

**Giới hạn top-1 hiện tại:** weight được chuẩn hóa trong tập expert được chọn. Khi k=1,
weight=1 nên classification loss không truyền gradient hữu ích tới router qua weight;
hard index không khả vi. Router chỉ được gradient trực tiếp từ auxiliary nếu coef>0.
Không gọi kết quả top-1 là so sánh thuần mức sparsity; khi coef=0 không dùng nó làm
reference router học từ task loss. Đổi gating/gradient estimator cần quyết định và ID mới.

Gate: chọn ứng viên bằng validation F1, chi phí và routing; xem cả hai dataset, không
chỉ hàng tốt nhất. Nếu chênh lệch nhỏ hoặc bất nhất, giữ thiết kế đơn giản hơn để xác nhận
ba seed. Mất cân bằng tải không tự động đồng nghĩa mô hình sai.

### Giai đoạn 3 — representation, expert và đường kết hợp (bắt buộc có chọn lọc)

Chọn một anchor routing từ giai đoạn 2, ghi config/ID và lý do trước launch. Các hàng
được so riêng với cùng anchor; không đổi đồng thời pooling, expert và router.

| Thành phần | Reference → ứng viên | Giả thuyết cần kiểm tra | Hỗ trợ |
|---|---|---|---|
| Pooling | CLS → masked mean | Representation đầu vào có ảnh hưởng hơn routing? | Có |
| Residual | false → true | Đường giữ representation gốc có cải thiện train/F1? | Có |
| Shared expert | false → true | Nhánh chung có bổ sung thông tin hay chỉ tăng capacity? | Có; cộng output, không có gate riêng |
| Expert hidden H | 512 → 256, 1024 | Capacity nhỏ/lớn thay đổi chất lượng và chi phí thế nào? | Có |
| Activation | GELU → ReLU, SiLU | Nonlinearity có ảnh hưởng nhất quán? | Có |
| Expert dropout | 0.1 → 0, 0.2 | Regularization có hạn chế overfit? | Có |

Tối đa 9 cấu hình mới/dataset/seed; pooling/residual/H ưu tiên trước activation/dropout.
Shared expert thêm một MLP luôn hoạt động; phải tính vào total/active capacity và runtime.
Masked mean hiện bao gồm special tokens còn attention_mask=1; không âm thầm đổi công thức.
Screening từng yếu tố không xác định tương tác: cấu hình ghép các lựa chọn tốt phải
được chạy riêng, không cộng các mức tăng F1 để dự báo kết quả.

### Giai đoạn 4 — cơ chế mới, tùy chọn sau bằng chứng ban đầu

Chỉ chọn một hướng có vấn đề được quan sát và ngân sách rõ; không triển khai tất cả.
Các cơ chế dưới đây chưa có config hợp lệ trong pipeline hiện hành.

| Thành phần | Hướng thiết kế | Đối chứng/gate trước khi chạy | Trạng thái |
|---|---|---|---|
| Scoring network | Linear → MLP một hidden layer | Chỉ đổi scoring; giữ expert, selection và budget; kiểm tra gradient | Cần triển khai |
| Selection/weighting | Learned dense (k=E hiện có) → uniform mixture cùng expert | Tách tác dụng routing có học với phép trung bình; giữ capacity | Uniform cần triển khai |
| Expert output | Trộn representation + shared Linear → trộn logits từng expert | Định nghĩa trộn logits hay xác suất, kiểm soát capacity; không đổi cả hai cùng lúc | Cần triển khai |
| Regularization router | Temperature hoặc router noise | Chỉ xét khi có dấu hiệu routing bão hòa; chốt công thức/train-eval trước | Cần triển khai |
| Representation trước MoE | LSTM/BiLSTM trên chuỗi hidden trước pooling | So cùng LSTM/BiLSTM + một MLP để tách lợi ích sequence module với routing; mask padding đúng | Hoãn, cần triển khai |

LSTM/BiLSTM nếu xét vẫn nằm phía classifier sau dense encoder. Không thêm MoE trong
Transformer, không phục hồi code/checkpoint lịch sử. Quyết định toán học phải có ngày,
config/ID mới và test forward/backward/padding/checkpoint trước smoke GPU.

### Giai đoạn 5 — xác nhận, ablation và test cuối (bắt buộc)

1. Trên validation, xác nhận original + reference M0 + tối đa một cấu hình ghép tốt
   bằng [42,123,2026] trên cả hai dataset; tái dùng seed 42 chỉ khi fingerprint/provenance
   khớp. Đối chứng C1/C2 của cấu hình được chọn phải được xác nhận tương ứng trước claim
   routing/capacity. Không chỉ xác nhận biến thể có delta dương ở một seed.
2. Ablation cấu hình ghép: bỏ từng thành phần đã thêm (residual/shared/scoring mới...);
   thêm capacity-matched control khi claim liên quan E/shared. H dùng để khớp tham số
   phải được tính và chốt trước run, không dò theo F1. Khi ngân sách thiếu, thu hẹp claim.
3. Trước test, khóa cấu hình finalist và baseline đối chứng, danh sách 10–15 seed chung,
   metric chính, paired CI/kiểm định, correction nếu nhiều so sánh và xử lý run failed.
   Không tăng seed theo p-value. Backbones đã chốt không đồng nghĩa finalist đã khóa.
4. Train full các config khóa, evaluate test qua CLI có finalization. Báo mean,
   sample SD, n thực tế, paired differences/CI theo protocol, per-class F1, routing và
   chi phí cùng đơn vị/phạm vi. Nếu hiệu quả không nhất quán giữa dataset/seed, nêu rõ.

### Ngân sách và bảng kết quả dự kiến

- Giai đoạn 0: 2 smoke + 6 full baseline. Giai đoạn 1–3 screening seed 42 có trần
  20 thiết kế/dataset tính cả O/C1/C2/M0 (4 + 7 + 9), tối đa 40 full trên hai dataset;
  O seed 42 đã chạy thì tái dùng, không cộng lại. Đây là trần để cắt giảm, không phải
  danh sách bắt buộc chạy hết. Giai đoạn 4 không nằm trong trần.
- Development ba seed và ablation bổ sung tùy số ứng viên thật; chốt danh sách trước
  launch. Xác nhận cuối original + một MoE trên hai dataset với 10–15 seed cần 40–60
  lượt train; thêm một control thành 60–90. Chưa tính retry hoặc ablation.
- Chưa có GPU-hour dự toán có bằng chứng. Dùng thời gian/VRAM giai đoạn 0–1 để dự toán
  từng loại head: tổng chi phí = tổng (số run còn thiếu × thời gian thực đo tương ứng),
  cộng download/preprocessing/evaluation và dự phòng được ghi riêng. Không dùng thời gian
  smoke ít mẫu để tuyên bố full run rẻ; hai T4 không tự gộp VRAM.
- Engine hiện ghi elapsed_seconds bao gồm setup/train/validation theo scope trong summary,
  cuda_peak_allocated_bytes và parameter counts; không gọi đó là latency inference/FLOPs.
  Benchmark throughput/latency độc lập là việc bổ sung nếu cần claim hiệu quả.
- Bảng chính: dataset × {original, capacity control, MoE reference, MoE chọn}, F1
  mean/sample SD/n/delta, chi phí. Bảng ablation: component/reference/variant/config ID/
  seeds/validation F1/cost. Routing figure: expert load/probability theo class tại best
  checkpoint, không gán expert=class từ một histogram.

Mọi kết quả cần liên kết run ID, W&B, resolved config và artifact; CSV giữ metric thiếu
là trống. Chưa nhập score từ tracker hiện có nếu chưa đối chiếu W&B/artifact. Không tạo
notes chỉ để chứa kế hoạch; chỉ tạo notes khi có điều tra thực tế.

## Hồ sơ trước D013 — theo dõi run và kiểm tra parallel, 2026-11-23

Theo D012, người dùng yêu cầu bật lại CSV và dùng notebook xác nhận hai run đồng thời.
W&B, tracker và local artifact cùng liên kết run_id. Base config mặc định
logging.use_tracker=true; CSV dùng lock OS có chờ trên cùng filesystem.

Run-014/015 failed với AttributeError: Tee.isatty theo log Kaggle người dùng gửi
ngày 2026-11-23; chưa đối chiếu artifact đầy đủ, không có metric được nhập.
Đã sửa giao diện console stream và thêm regression/preflight test.
Notebook notebooks/parallel_kaggle_smoke.ipynb retry bằng run-016 (exp-003/XLM-R) và run-017
(exp-007/mDeBERTa), original head trên ViANLI, 2 epoch, 256 train/64 validation,
batch 8, seed 42. Đây là diagnostic chưa chạy trên GPU; không nhập score vào bảng
screening full. Cell cuối phải xác nhận GPU mask 0/1, hai training window chồng nhau,
CSV/manifest/summary nhất quán và W&B đồng bộ nếu bật. Không gọi evaluate test.

## Hồ sơ trước D013 — screening multilingual backbone, 2026-11-23

Mục tiêu dài hạn là kiểm tra cải thiện của MoE head trên nhiều ngôn ngữ và backbone.
Bước này chỉ khảo sát original head trên hai dataset tiếng Việt, chưa chứng minh MoE
cải thiện hoặc tổng quát đa ngôn ngữ. Tham chiếu quyết định D010.

| Experiment | Dataset | Backbone | Head | Full run | Smoke run |
|---|---|---|---|---|---|
| exp-003 (tái dùng) | ViANLI | XLM-R-base | original | run-003 | run-010 |
| exp-007 | ViANLI | mDeBERTa-v3-base | original | run-007 | run-011 |
| exp-008 | ViHSD | XLM-R-base | original | run-008 | run-012 |
| exp-009 | ViHSD | mDeBERTa-v3-base | original | run-009 | run-013 |

- Tất cả seed 42, fine-tune toàn bộ, 7 epoch, batch 16, learning rate 1e-5,
  cross entropy, checkpoint theo validation macro F1. ViANLI max_length=256;
  ViHSD max_length=128. Budget giống nhau giữa hai backbone trong từng dataset.
- XLM-R model/tokenizer revision: e73636d4f797dec63c3081bb6ed5c7b0bb3f2089.
  mDeBERTa model/tokenizer revision: a0484667b22365f84929a935b5e50a51f71f159d.
- Cả hai dùng text gốc. ViHSD đọc uitnlp/vihsd revision
  88e81b36ca376867640dad9df295e0f7d499ab80, không kế thừa segmentation PhoBERT.
  Cần quyền truy cập dataset và HF_TOKEN từ đúng tài khoản trên Kaggle.
- Cặp model/head native có pooling/dropout khác nhau; đây là screening hệ thống
  backbone + native head, không phải ablation cô lập riêng encoder.
- Smoke giới hạn 64 mẫu train/32 validation, 1 epoch, tắt W&B; ID riêng bảo đảm
  không tiêu thụ ID full run. Hai session phải dùng group khác nhau và kiểm tra ID
  trên W&B/storage và tracker. Group chạy tuần tự trên một GPU mỗi session.
- Khởi chạy group smoke trước rồi group screening cùng dataset. Lệnh ở README.
  Nếu run-003 đã hoàn thành với cùng resolved config/provenance, đối chiếu artifact
  để tái dùng; chạy riêng exp-007 thay vì chạy lại toàn group ViANLI.
- Group từ chối ghi đè run đã dùng. Retry phải đăng ký ID mới. Không tự đổi batch
  chỉ cho một backbone khi OOM; cần thống nhất lại budget của cặp so sánh và ID liên quan.
- Lưu runs, console và W&B URL của từng session trước khi kết thúc Kaggle.
  Với hai session độc lập, giữ từng bản CSV và đối chiếu theo run_id khi nhập về, không ghi đè cả file.

Chọn hướng tiếp theo bằng validation và chi phí thực đo. Một seed là screening;
giữ cả hai backbone để xác nhận MoE nếu ngân sách cho phép. Chưa khóa finalist,
chưa thêm ngôn ngữ/dataset mới và không chạy evaluate test trong đợt này.

## Các cấu hình original/MoE đã đăng ký trước đợt screening

Pipeline hướng tới original head chuẩn backbone và MoE top-k trên encoder dense.
Các cấu hình sau chỉ được đăng ký planned, chưa có full run được xác nhận:

| Experiment | Dataset | Backbone | Head | Seed screening |
|---|---|---|---|---:|
| exp-003 | ViANLI | XLM-R-base | original | 42 |
| exp-004 | ViANLI | XLM-R-base | moe | 42 |
| exp-005 | ViHSD | PhoBERT-base | original | 42 |
| exp-006 | ViHSD | PhoBERT-base | moe | 42 |

Run-003 đến run-006 được giữ chỗ cho group screening tương ứng. Diagnostic dùng run ID
riêng do CLI cấp; artifact diagnostic không dùng để kết luận chất lượng full run.

## Trình tự trước D013 (giữ để đối chiếu lịch sử)

1. Kiểm chứng offline train/checkpoint/evaluate, label mapping và artifact.
   Đợt hiện hành ưu tiên ma trận backbone original ở trên trước khi mở rộng MoE.
2. Smoke GPU trên môi trường miễn phí thực tế; lưu source/library/data provenance.
3. Screening original/MoE cùng backbone, preprocessing và budget theo mỗi dataset;
   chọn bằng validation macro F1. Đo thời gian/bộ nhớ để dự toán ngân sách.
4. Cân nhắc LSTM/BiLSTM và khảo sát scoring/selection riêng, mỗi thay đổi có câu hỏi và ID.
5. Khóa finalist, baseline đối chứng và khoảng 10–15 seed chung cùng statistical protocol.
6. Đánh giá test qua config khóa; báo cáo mean/sample SD, paired differences/CI và kiểm định
   theo protocol đã chốt, đồng thời phân tích lỗi và routing.

Chưa khóa seed, chưa có finalist. Không chạy test để quyết định cấu hình. Không đưa
metric Linear/Transformer-MoE/Hybrid/NLIMoE lịch sử vào bảng mới. Nguồn cũ: refactor@c04f25d.

Quy ước từ 2026-11-25: không tạo YAML riêng cho smoke. Dùng cùng config/group với
`--smoke-test` hoặc `--no-smoke-test`; giới hạn lấy từ training.smoke trong base.
Run ID dùng một lần: nếu chạy cùng group ở cả hai chế độ, cấp ID mới cho lượt sau.
Smoke trực tiếp bằng train CLI có thể tự cấp ID khi CSV bật và không truyền --run-id.
Logging giữ theo config; muốn tắt W&B dùng --set logging.use_wandb=false trên train CLI.
Giữ danh sách seed hiện có trong group, không tự thêm seed đã chạy trở lại.
