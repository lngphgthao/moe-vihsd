# Phạm vi luận văn hiện hành

**Cập nhật 2026-12-17 (D049):** câu hỏi nghiên cứu gồm RQ1–RQ3 ở mục dưới.

**Cập nhật 2026-12-03 (D028):** phạm vi mở rộng theo hướng GVHD. So sánh head gốc
và MoE head (E=4, top-2) trên cùng encoder, cùng dữ liệu, qua MNLI/ANLI (lớn),
ViHSD/ViANLI/SST-2 (nhỏ/dễ), RoBERTa-base cho tiếng Anh, PhoBERT-base cho tiếng Việt.
Câu hỏi chính: trường hợp nào nên dùng head nào và train ra sao (full FT, frozen, hai
giai đoạn), kèm chênh lệch val–test. Chi tiết ở D028; các đoạn dưới mô tả phạm vi D013
và vẫn đúng cho phần PhoBERT.

Cập nhật phạm vi triển khai 2026-11-24. Nghiên cứu áp dụng Mixture of Experts cho phân lớp văn bản tiếng Việt,
với MoE tại classifier/head trên encoder dense. ViANLI (premise/hypothesis) và ViHSD
(single text) là điểm xuất phát. Theo D013, cố định **vinai/phobert-base** cho nghiên cứu
thiết kế classifier; đây là lựa chọn backbone, không phải khóa config finalist.

Ưu tiên hiện hành thay thế D010: kiểm chứng original PhoBERT-base, rồi khảo sát
pooling, expert, scoring, selection, balance loss và đường kết hợp của MoE head.
Không tiếp tục chọn backbone bằng bảng xếp hạng multilingual. Config và hồ sơ XLM-R/
mDeBERTa giữ nguyên. Kết luận giới hạn ở PhoBERT-base và các dataset được khảo sát;
không tuyên bố tổng quát qua backbone hoặc ngôn ngữ.

PhoBERT có bằng chứng trên nhiều tác vụ tiếng Việt, gồm NLI
([Nguyen & Nguyen, 2020](https://aclanthology.org/2020.findings-emnlp.92/)).
Đây là cơ sở lựa chọn phù hợp, không phải bằng chứng ổn định trên ViANLI/ViHSD hiện tại.
Sự hội tụ, biến động giữa seed, segmentation, truncation và chi phí cần kiểm chứng tại chỗ.
Chọn đúng bản base gốc, không thay bằng base-v2. Model/tokenizer cùng revision
`01daacda68afe13d83023d16ec647239e344a1e6`.

## Câu hỏi nghiên cứu

Cập nhật 2026-12-17 (D049), thay ba câu hỏi của D013. Chờ GVHD góp ý.

1. **RQ1 — Hiệu quả.** MoE head so với head gốc khác nhau thế nào về macro F1, theo chế độ huấn luyện
   (full FT, đóng băng encoder) và theo loại dữ liệu? Full FT xét trên cả năm dataset; đóng băng encoder
   chỉ so được hai head trên ViHSD và ViANLI vì ba tập tiếng Anh chưa có head gốc frozen. Two-stage là kết
   quả bổ sung, chưa có head gốc two-stage làm đối chứng.
2. **RQ2 — Nguồn gốc.** Phần khác biệt đến từ routing nhiều expert, hay từ pooling, LR head và số tham số?
   Xét chính trên ViHSD và ViANLI, kiểm tra lại trên SST-2. MNLI và ANLI không thuộc RQ2.
3. **RQ3 — Cơ chế.** Balance loss ảnh hưởng thế nào đến cách router chia tải và mức chuyên biệt của expert
   theo lớp, và điều đó có đi kèm thay đổi F1 không? Chỉ kết luận ở mức mô tả.

Chi phí (tham số, thời gian, bộ nhớ) là mục báo cáo kèm. Top-1 Switch, router ReLU và projection là phần
khám phá, chủ yếu một seed. Năm dataset khác nhau đồng thời về quy mô, ngôn ngữ, encoder và số lớp, nên
không quy khác biệt cho riêng quy mô hay độ khó. Hai head tương đương không có nghĩa routing không có tác
dụng: hiệu ứng của pooling và routing có thể bù nhau; chỉ RQ2 phân tách được điều này.

### Phân loại dataset theo kích thước và độ khó

Cập nhật 2026-12-17 (D049), thay cách gọi lớn/nhỏ và dễ/khó của D028.

- **Kích thước** theo số mẫu train: nhỏ < 10.000; trung bình 10.000–100.000; lớn > 100.000.
- **Độ khó** theo điểm chuẩn hóa của head gốc full FT trên test, `(F1 − F1_ngẫu_nhiên) / (1 − F1_ngẫu_nhiên)`:
  dễ ≥ 0.75; trung bình 0.40 đến < 0.75; khó < 0.40. F1 là macro F1 trung bình 30 seed. F1 ngẫu nhiên là macro F1
  kỳ vọng xấp xỉ khi đoán đều các lớp, `mean_c 2·p_c·(1/C) / (p_c + 1/C)`, với p_c là tỉ lệ lớp c trên test. Không
  dùng kết quả MoE để xếp loại.

| Dataset | Mẫu train | Kích thước | F1 head gốc | F1 ngẫu nhiên | Điểm chuẩn hóa | Độ khó |
|---|---|---|---|---|---|---|
| ViANLI | 8.012 | nhỏ | 0.443 | 0.333 | 0.16 | khó |
| ViHSD | 24.048 | trung bình | 0.653 | 0.248 | 0.54 | trung bình |
| SST-2 | 65.349 | trung bình | 0.944 | 0.500 | 0.89 | dễ |
| ANLI | 162.865 | lớn | 0.496 | 0.333 | 0.24 | khó |
| MNLI | 382.702 | lớn | 0.877 | 0.333 | 0.82 | dễ |

Ngưỡng là quy ước của đề tài, đặt sau khi đã thấy số liệu. Độ khó này gắn với encoder đang dùng (PhoBERT-base cho
tiếng Việt, RoBERTa-base cho tiếng Anh), không phải độ khó tuyệt đối. Mỗi ô kích thước × độ khó có nhiều nhất một
dataset và chưa có tập nhỏ mà dễ, nên phân loại chỉ dùng để mô tả.

Implementation đợt đầu chỉ gồm original và MoE linear/top-k. LSTM/BiLSTM, router khác
và dataset mở rộng được xem xét sau; chưa có kết quả hoặc lựa chọn cuối cho chúng.
Transformer-MoE, Hybrid và NLIMoE không thuộc pipeline hiện hành.

## Protocol

- Ưu tiên từ 2026-11-26 (D015): phát triển router/MoE head với encoder pretrained
  frozen, train tối đa 50 epoch và chọn checkpoint theo validation macro F1.
  Đây là protocol mới, khác full fine-tuning giai đoạn 0–1. Các phép so sánh cô lập
  routing trong đợt này phải cùng encoder frozen và budget; kết quả cũ chỉ làm mốc
  hệ thống. Không cam kết F1 tăng khi freeze hoặc tăng epoch.
- Original dùng AutoModelForSequenceClassification, giữ head chuẩn theo backbone.
  MoE dùng AutoModel, CLS hoặc masked mean pooling và expert MLP hai lớp.
  Theo D016, original frozen là đối chứng trực tiếp cho MoE frozen: cùng pretrained
  encoder/freeze policy và budget, tune classifier LR riêng với cùng phạm vi và
  số lần thử như LR chung head/router của MoE.
- Cùng backbone, revision, preprocessing, split, seed, freeze policy và training budget khi so sánh.
  Công khai khác biệt pooling, dropout, capacity và tham số trainable giữa hai head.
- Validation macro F1 dùng chọn checkpoint và phát triển cấu hình. Test chỉ dùng sau
  khóa config finalist, baseline đối chứng, seed và statistical protocol.
- Screening có thể dùng seed 42. Cấu hình cuối dự kiến khoảng 10–15 seed chung;
  số seed/danh sách cụ thể chưa khóa. Không tăng seed dựa trên p-value.
- Báo cáo mean, sample SD, số run thực tế và phân tích ghép cặp/CI/kiểm định thích hợp
  khi có đủ dữ liệu. Kết quả âm hoặc thiếu bằng chứng vẫn được báo cáo.
- Chỉ báo cáo chi phí với phép đo, đơn vị và phạm vi. Parameter count không thay thế
  phép đo runtime hoặc FLOPs. Không giả định MoE tốt hơn hay rẻ hơn baseline.

Baseline Linear lịch sử và metric của nó không phải kết quả original head mới.
Source/provenance lịch sử được lưu tại commit c04f25d trên nhánh refactor.
