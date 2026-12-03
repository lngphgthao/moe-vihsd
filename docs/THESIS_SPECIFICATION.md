# Phạm vi luận văn hiện hành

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

1. MoE head so với head chuẩn backbone và head thay thế có chất lượng/độ ổn định ra sao?
2. Scoring network, selection rule và số expert ảnh hưởng kết quả, chi phí và hành vi expert thế nào?
3. Kết luận nhất quán giữa dataset và seed đến đâu, trong tài nguyên miễn phí thực có?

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
