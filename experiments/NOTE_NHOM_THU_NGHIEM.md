# Note: các nhóm thử nghiệm và kết quả (cập nhật 2026-12-16)

Đi kèm file `KET_QUA_THI_NGHIEM_TONG_HOP.xlsx` (sheet **Tất cả run**: 524 run; sheet **Gộp theo cấu hình**: 164 cấu hình, mean ± SD theo seed).

## 0. Nguồn dữ liệu và quy ước

- **Nguồn**: W&B (5 project `cmoe_vihsd`, `cmoe_vianli`, `cmoe_sst2`, `cmoe_mnli`, `cmoe_anli`) được dùng để đối chiếu và bổ sung. Số test và các run đã đồng bộ lấy từ tracker CSV (repo và các lane Kaggle D031–D046), vì W&B không lưu test. Cụ thể:
  - 437 run lấy từ tracker, đều có link W&B.
  - 87 run chỉ có trên W&B (phần lớn D009–D037, seed 42): val lấy tại epoch tốt nhất từ lịch sử W&B, **không có test**.
  - Kiểm tra chéo: exp-021, 030, 032–036 khớp với `experiments/RESULTS.md` (ví dụ exp-035 val 0.6180).
- **Val/test** là macro F1; val tại checkpoint tốt nhất theo val macro F1, test chỉ báo cáo. SD là sample SD.
- **Chế độ train**: Frozen = encoder đóng băng, chỉ train head (cũng là stage 1 của two-stage). Two-stage (stage 2) = mở encoder, khởi tạo từ checkpoint stage 1. Full FT = một giai đoạn.
- **Head**: original = head phân lớp chuẩn HF. MoE mặc định E=4, top-2, expert MLP hidden 512. "Projection" = D038 (phạm vi `moe`, input dropout 0.1, tanh, dropout 0.1).
- Backbone: PhoBERT-base cho ViHSD/ViANLI; RoBERTa-base cho SST-2, MNLI, ANLI.
- Hiệu số bên dưới tính bằng điểm phần trăm macro F1 (MoE − head gốc, ghép cặp theo seed), chỉ để mô tả; chưa kiểm định thống kê.

## 1. Kết quả chính (đợt nhiều seed, nhóm N)

Số seed hiện có, các đợt seed 57–71 (D045–D047) vẫn đang chạy nên n chưa đủ 30.

| Dataset | Chế độ | Head gốc (val / test, n) | MoE top-2 + projection (val / test, n) | Hiệu số ghép cặp val / test |
|---|---|---|---|---|
| ViHSD | Full FT | 0.6851 / 0.6519 (22/21) | 0.6881 / 0.6525 (21/21) | +0.27 / +0.06 (n=21) |
| ViANLI | Full FT | 0.4506 / 0.4431 (24/23) | 0.4484 / 0.4363 (23/23) | −0.17 / −0.69 (n=23) |
| SST-2 | Full FT | 0.9544 / 0.9445 (25) | 0.9527 / 0.9459 (25) | −0.17 / +0.15 (n=25) |
| MNLI | Full FT | 0.8728 / 0.8767 (25) | 0.8730 / 0.8771 (25) | +0.02 / +0.04 (n=25) |
| ANLI | Full FT | 0.4927 / 0.4947 (25) | 0.4946 / 0.4947 (25) | +0.19 / −0.01 (n=25) |
| ViHSD | Frozen | 0.5557 / 0.5385 (21) | 0.5743 / 0.5588 (21) | +1.74 / +1.98 (n=17) |
| ViANLI | Frozen | 0.3525 / 0.3559 (18/16) | 0.3548 / 0.3766 (21/20) | +0.38 / +1.93 (n=18/16) |

- Full FT: MoE ngang head gốc trên cả 5 dataset; chênh lệch đều nhỏ hơn 1 điểm và nhỏ hơn SD giữa các seed. ViANLI nghiêng nhẹ về head gốc trên test (−0.69).
- Frozen: MoE cao hơn head gốc khoảng 2 điểm trên ViHSD và ViANLI. Lưu ý head gốc dùng `<s>` (CLS) còn MoE dùng masked mean (xem nhóm G).
- Two-stage (stage 2) thấp hơn full FT: ViHSD 0.6813 / 0.6408 (n=7), ViANLI 0.4324 / 0.4221 (n=12). Ghép cặp so với full FT projection: −0.93 / −0.83 (ViHSD, n=5), −1.34 / −1.26 (ViANLI, n=9).
- MoE top-2 không projection (exp-082, 084; 10 seed D034) ngang head gốc: ViHSD −0.16 / −0.27, ViANLI −0.58 / −0.77.

## 2. Các nhóm thử nghiệm

### A. Khảo sát ban đầu, full FT 7 epoch (D009–D010; exp-010–017, seed 42/123/2026)
- **Làm gì**: PhoBERT full FT, CLS pooling; so head gốc với MoE 1 expert và MoE E=4 top-2 (balance 0.01).
- **Kết quả**: ViHSD head gốc 0.6815 (3 seed), MoE 0.679–0.680 (seed 42). ViANLI head gốc 0.4573, MoE 0.432–0.450. Chênh nhỏ, chỉ một seed MoE.

### B. Frozen PhoBERT, quét LR head (D015–D016; exp-018–029, seed 42)
- **Làm gì**: MoE CLS và head gốc, encoder frozen, 50 epoch, LR head {1e-4, 3e-4, 1e-3}.
- **Kết quả**: ViHSD MoE 0.5408–0.5652 (tốt nhất 1e-4), head gốc 0.5118–0.5661 (tốt nhất 1e-3). ViANLI MoE 0.3236–0.3601, head gốc 0.3489–0.3607. Kết quả phụ thuộc LR nhiều, hai head không phân biệt rõ.

### C. Screening ViHSD frozen: loss, pooling, router LR, balance loss, top-4 (D017–D024; exp-030–037)
- **Làm gì**: lần lượt đổi một yếu tố trên MoE frozen ViHSD (seed 42): weighted CE (exp-030, 031), masked mean thay CLS (034), router LR 3e-5/3e-4 (032, 033), balance coef 0/0.1 (035, 036), top-4 (037).
- **Kết quả**: weighted CE 0.5672 so với 0.5652 nhưng làm giảm accuracy. Masked mean +0.022 (0.5871). Router LR gần như bằng nhau (0.5946 và 0.5945). **Balance coef 0 cho kết quả cao nhất, 0.6180 (exp-035)**; 0.1 đạt 0.6060. Top-4 (dense mixture) 0.6076, thấp hơn top-2.

### D. Fine-tune toàn mô hình từ checkpoint exp-035 (D025–D027; exp-038–040)
- **Làm gì**: khởi tạo từ best checkpoint exp-035, mở encoder, giảm dần LR head/encoder.
- **Kết quả**: exp-038 val 0.6537 (epoch 6, train F1 0.92, dấu hiệu overfit); giảm LR head (039) 0.6441, giảm thêm LR encoder (040) 0.6314. Tất cả thấp hơn full FT head gốc ở nhóm A.

### E. Head gốc vs MoE theo use case trên 5 dataset (D028; exp-041–055)
- **Làm gì**: mở rộng sang RoBERTa/SST-2/MNLI/ANLI. Dữ liệu lớn (MNLI, ANLI): full FT cả hai head và MoE frozen. Dữ liệu nhỏ (ViHSD, ViANLI, SST-2): head gốc full FT, MoE frozen rồi two-stage.
- **Kết quả (seed 42, val/test)**:
  - MNLI: full FT MoE 0.8733 / 0.8769. Frozen 0.5953 / 0.5883.
  - ANLI: full FT MoE 0.4965 / 0.4906. Frozen 0.3353 / 0.3135.
  - SST-2: head gốc 0.9549 / 0.9426, MoE two-stage 0.9503 / 0.9449, frozen 0.8894 / 0.8771.
  - ViHSD: frozen 0.6031 → two-stage 0.6749 / 0.6260. ViANLI: frozen 0.3394 → two-stage 0.4224 / 0.4298.
- **Nhận xét**: frozen kém rõ rệt trên dữ liệu lớn và khó; two-stage cải thiện nhiều so với frozen.

### F. Sweep LR head, frozen kéo dài, balance loss (D029–D030; exp-056–075)
- **Làm gì**: tăng LR head MoE frozen (3e-4, 1e-3); kéo dài epoch (MNLI 12, ANLI 15, SST-2 50); balance coef {0.1, 0.5} trên two-stage SST-2 và ViHSD.
- **Kết quả**: LR head 1e-3 tốt hơn trên MNLI (0.6224 → 0.6248 khi 12 epoch) và SST-2 (0.9285 → 0.9383 khi 50 epoch). ANLI frozen 15 epoch 0.3443. Balance coef 0.1/0.5 không cải thiện: ViHSD two-stage 0.6679 / 0.6650 (so 0.6749 khi coef 0).

### G. Ô đối chứng công bằng (D031; exp-076–093)
- **Làm gì**: head gốc frozen (LR {1e-4, 1e-3}), MoE 1 expert (control), MoE frozen balance 0.1, MoE full FT, two-stage ViANLI.
- **Kết quả (seed 42)**: ViHSD frozen head gốc 0.4925 (1e-4), MoE 1 expert 0.5899/0.6045, MoE top-2 0.6087, tức MoE frozen cao hơn, nhưng MoE 1 expert đã đạt phần lớn mức này, nên một phần chênh có thể do pooling (mean so với CLS) và dạng head, không chỉ do routing. ViANLI two-stage 0.3906–0.4176, MoE frozen 0.3331–0.3357.

### H. Balance loss full FT trên tập tiếng Anh (D032; exp-094–096)
- **Làm gì**: thêm coef 0.1 vào MNLI, ANLI, SST-2 full FT (seed 42).
- **Kết quả**: MNLI 0.8699 (exp-059, coef 0: 0.8765), ANLI 0.4946 (coef 0: 0.4965), SST-2 0.9529. Không cải thiện so với coef 0 ở seed 42.

### I. Quét cấu hình full FT trước khi khóa (D033; exp-097–106)
- **Làm gì**: LR encoder {1e-5, 2e-5, 3e-5}, 7 và 10 epoch, cho cả hai head ở ViHSD và ViANLI.
- **Kết quả**: ViHSD head gốc 0.6743–0.6837, MoE 0.6744–0.6937. ViANLI head gốc 0.4440–0.4565, MoE 0.4444–0.4542. Theo quy tắc D033 giữ 2e-5 / 7 epoch cho đợt nhiều seed.

### J. Router ReLU và top-1 Switch (D035, D037; exp-113–139, 144–147)
- **J1 – ReLU router (ViHSD, ViANLI, full FT, seed 42)**: sparsity 0.5/0.75 × 3 biến thể. ViHSD val 0.6817–0.6935 (test 0.649–0.656); ViANLI val 0.4300–0.4515. Ngang MoE top-2. Theo D035 router ReLU có xu hướng dồn về 1–2 expert; chưa có biến thể nào qua quy tắc chọn.
- **J3 – ReLU trên MNLI (D037)**: val 0.8690–0.8726, test 0.8720–0.8780, ngang top-2 (0.8733 / 0.8769).
- **J2 – top-1 Switch (5 dataset, seed 42)**: full FT ngang top-2 (ViHSD 0.6905 / 0.6528, MNLI 0.8730 / 0.8764, ANLI 0.4926 / 0.4912, SST-2 0.9509 / 0.9461). Frozen thấp hơn (ViHSD 0.5764–0.5869). Two-stage stage 2 cao hơn top-2 khi đã dồn về một expert (ViHSD 0.6913 / 0.6614, SST-2 0.9560 / 0.9461). Mới một seed.

### K. Projection sau pooling, trước router (D037; exp-140–143, 148–157)
- **Làm gì**: thêm Linear + tanh + dropout sau pooling; phạm vi `moe` (cho router và expert) hay `router` (chỉ router); cả ba chế độ train; ViHSD và ViANLI, seed 42.
- **Kết quả**: ViHSD full FT 0.6871 (moe) / 0.6770 (router); two-stage 0.6829 / 0.6932; frozen 0.5882–0.6025. ViANLI full FT 0.4526 / 0.4410; two-stage 0.3996 / 0.4223. Khác biệt nằm trong nhiễu của một seed, nên chọn phạm vi `moe` làm hướng chính.

### L. Projection sát head gốc + side check CLS (D038; exp-158–171)
- **Làm gì**: thêm dropout trước Linear cho giống head gốc; thử luôn CLS thay mean (165–171).
- **Kết quả (seed 42)**: CLS full FT ViHSD 0.6831 / 0.6598, ViANLI 0.4534 / 0.4560 (ngang mean). CLS frozen thấp hơn rõ (ViHSD 0.5384–0.5536 so với 0.5743 khi mean), nên pooling vẫn quan trọng khi encoder frozen.

### M. Projection D038 trên SST-2, MNLI, ANLI (D039; exp-172–179)
- **Làm gì**: biến thể D038 trên dataset tiếng Anh cho các chế độ train.
- **Kết quả (seed 42)**: SST-2 two-stage 0.9508 / 0.9472, frozen 0.9021–0.9194. ANLI two-stage 0.4991 / 0.4930, frozen 0.3366. Full FT chuyển sang nhóm N.

### N. Đợt nhiều seed (D034, D039–D048)
- **Làm gì**: mọi cấu hình đã khóa chạy nhiều seed, 30 seed (42–71) là mục tiêu. D034: 10 seed head gốc và MoE top-2 không projection (exp-050, 053, 082, 084). D039–D043: projection (exp-158, 161, 162, 164, 172, 176, 179) cùng đối chứng head gốc (exp-041, 044, 050, 053, 064, 077, 080) và two-stage (exp-159/160, 162/163). D045–D047: seed 57–71, D048 chạy lại các run lỗi 401.
- **Kết quả**: xem bảng mục 1.

## 3. Lưu ý khi dùng số liệu

- Các đợt seed 57–71 chưa xong (13 run W&B vẫn `running`/lỗi), nên n ở nhóm N sẽ tăng thêm. Chạy lại tổng hợp khi D045–D048 hoàn tất.
- 7 cặp exp+seed có hai run (chạy lại): bảng gộp giữ run có test, sau đó là run mới hơn; cả hai vẫn nằm ở sheet **Tất cả run**, cột Ghi chú. Trường hợp seed 54 của exp-053 (ViHSD) cho hai kết quả khác nhau (val 0.6948 và 0.6839).
- Run W&B-only chưa có test (nhóm A–L chủ yếu seed 42); các cột test để trống, không điền 0.
- Cột "Ghi chú" trong tracker gốc còn dòng "not executed" cũ, không phản ánh trạng thái thật; trạng thái lấy theo `status=completed` và W&B.
- Toàn bộ số ở nhóm A–M là seed 42 (một số seed khác ở nhóm A), chỉ nên dùng để mô tả quá trình chọn cấu hình, không dùng để kết luận so sánh.
- Sheet gộp chưa có chi phí tính toán và hành vi expert (routing); các số này nằm trong artifact `diagnostics/` từng run.
