# Báo cáo kết quả và luồng trả lời câu hỏi

Cập nhật 2026-12-01. Báo cáo này tách kết quả screening đã có artifact khỏi kết luận cần xác nhận. Metric bên dưới là **validation**, chọn checkpoint theo macro F1; chưa có test finalist được khóa trong scope hiện hành.

## 1. Câu hỏi nghiên cứu và phạm vi bằng chứng

Luồng nghiên cứu hiện tại hỏi liệu MoE classifier trên PhoBERT-base frozen có thể đạt phân loại tốt trên ViANLI/ViHSD, và lựa chọn pooling, learning rate router, balance loss, selection nào đáng đưa sang xác nhận nhiều seed. Artifact tìm thấy trong checkout hiện tại chỉ cung cấp chuỗi screening cho **ViHSD**; chưa có full run PhoBERT/ViANLI được xác nhận ở đây. Do đó chưa thể trả lời câu hỏi tổng quát MoE có tốt hơn baseline trên cả hai tập hay không.

Các run exp-021, exp-030, exp-032–036 dùng seed 42. Đây là screening để hình thành giả thuyết, không phải kiểm định ý nghĩa thống kê. Không dùng các metric lịch sử Linear/Transformer-MoE/Hybrid/NLIMoE làm baseline cho kết luận này.

## 2. Bảng kết quả screening ViHSD

| Experiment | Thay đổi chính so với mốc liên quan | Best val macro F1 | Accuracy | Weighted F1 | F1 CLEAN / OFFENSIVE / HATE | Epoch tốt nhất |
|---|---|---:|---:|---:|---|---:|
| exp-021 | MoE, CLS, CE, balance coef 0.01; mốc ban đầu | 0.5652 | 0.8357 | 0.8230 | 0.9159 / 0.2970 / 0.4826 | 45 |
| exp-030 | exp-021 + weighted CE | 0.5672 | 0.7799 | 0.7963 | 0.8794 / 0.3462 / 0.4762 | 11 |
| exp-034 | exp-021 + masked mean pooling | 0.5871 | 0.8297 | 0.8271 | 0.9139 / 0.3511 / 0.4964 | 44* |
| exp-032 | exp-034, router LR 3e-5 | 0.5946 | 0.8585 | 0.8412 | 0.9296 / 0.3243 / 0.5299 | 43 |
| exp-033 | exp-034, router LR 3e-4 | 0.5945 | 0.8293 | 0.8281 | 0.9122 / 0.3504 / 0.5209 | 44 |
| exp-035 | exp-032, balance coef 0 | 0.6180 | 0.8402 | 0.8386 | 0.9186 / 0.4076 / 0.5279 | 44 |
| exp-036 | exp-032, balance coef 0.1 | 0.6060 | 0.8458 | 0.8379 | 0.9224 / 0.3937 / 0.5020 | 47 |

`*` exp-034 không có summary.json trong artifact; mọi số ở hàng này lấy từ dòng validation có macro F1 cao nhất trong metrics.jsonl.

## 3. Diễn giải theo từng câu hỏi

### Q1. Weighted CE có cải thiện chất lượng so với CE thường không?

Trong cặp MoE CLS exp-021 → exp-030, macro F1 tăng nhẹ từ 0.5652 lên 0.5672 (+0.0021), và F1 lớp OFFENSIVE tăng 0.2970 → 0.3462. Accuracy giảm 0.8357 → 0.7799, weighted F1 giảm 0.8230 → 0.7963, còn F1 HATE gần như không đổi. Vì vậy screening gợi ý weighted CE đổi trade-off giữa lớp đa số và lớp thiểu số; nó **chưa chứng minh cải thiện tổng thể**. Chưa có original cùng weighted CE được xác nhận để quy kết hiệu ứng riêng cho MoE. Dừng nhánh này cho đến khi có lý do mới; không so trực tiếp validation loss giữa hai objective.

### Q2. Pooling masked mean có đáng theo đuổi thay CLS không?

MoE CE chuyển từ exp-021 CLS (0.5652) sang exp-034 masked mean (best 0.5871), tăng khoảng 0.0220 macro F1 ở seed 42. Weighted F1 nhích lên 0.8230 → 0.8271, trong khi accuracy giảm nhẹ 0.8357 → 0.8297. Đây là tín hiệu thuận cho masked mean theo metric chính, với trade-off nhỏ ở accuracy. Vì chỉ một seed và chưa có đối chứng original cùng pooling/freeze/budget, kết quả chưa chứng minh pooling là nguyên nhân ổn định hoặc MoE có lợi thế.

### Q3. Router LR nào làm anchor phát triển tốt hơn?

Exp-032 (3e-5) và exp-033 (3e-4) gần như bằng nhau về macro F1: 0.5946 so với 0.5945. Exp-032 cao hơn về accuracy và weighted F1; exp-033 nhỉnh hơn về F1 OFFENSIVE. Chênh macro F1 quá nhỏ để tuyên bố LR tối ưu. Chọn exp-032 làm anchor tạm thời theo macro F1 đã định trước, rồi thử balance loss trên cùng cấu hình.

### Q4. Auxiliary balance loss có giúp không?

Trong ba cấu hình kế thừa exp-032, exp-035 (coef=0) đạt macro F1 0.6180, cao hơn exp-032 (coef=0.01, 0.5946) và exp-036 (coef=0.1, 0.6060) ở seed 42. Bỏ auxiliary loss vẫn để router nhận task gradient qua mixture top-2; đây không phải tắt router. Quan sát này ủng hộ dùng coef=0 làm nhánh tiếp theo để kiểm tra, nhưng chưa chứng minh balance loss luôn có hại hoặc routing lệch luôn tốt. Cần xem routing cùng metric phân lớp và xác nhận nhiều seed.

### Q5. Sparse top-2 có cần so với dense learned mixture không?

Đây vẫn là câu hỏi mở. D024 đề xuất exp-037 đổi `top_k=2` thành `top_k=4` trên anchor exp-035 (coef=0), giữ các yếu tố khác. Chưa có artifact/run ID cho exp-037, nên chưa có kết quả để trả lời.

## 4. Kết luận được phép rút ra hiện tại

1. Screening ViHSD cho thấy masked mean và router LR thấp là lựa chọn phát triển hợp lý; khác biệt LR rất nhỏ.
2. Trong thiết lập đã chạy, bỏ balance loss đạt validation macro F1 cao nhất trong các lựa chọn balance-loss đang có.
3. Weighted CE tăng F1 OFFENSIVE nhưng làm giảm accuracy/weighted F1; bằng chứng chưa ủng hộ kết luận cải thiện chung.
4. Chưa trả lời được MoE có vượt original classifier, kết quả có ổn định qua seed/dataset không, dense mixture tốt hơn top-2 không, hay có ý nghĩa thực tiễn trên test không.

Không gọi elapsed_seconds/CUDA peak hiện tại là latency hoặc FLOPs; đây là chi phí scope train/validation/diagnostics ghi trong artifact. Chưa có benchmark inference độc lập.

## 5. Luồng báo cáo và thí nghiệm tiếp theo

```text
Screening đã chạy (ViHSD, seed 42)
  → chọn anchor masked mean + MoE top-2 + coef=0 theo validation macro F1
  → chạy exp-037: top-4 dense learned mixture so với exp-035 top-2
  → xác nhận original và MoE cùng protocol/pooling/objective bằng seed chung
  → chỉ giữ ứng viên khi hiệu quả và routing đủ thuyết phục trên cả ViANLI/ViHSD
  → khóa finalist, seed, metric và paired statistical protocol
  → train xác nhận; sau khóa mới evaluate test và báo mean, sample SD, n,
    paired differences/CI, per-class F1, routing và chi phí có đúng scope.
```

Mỗi phép so sánh tiếp theo cần giữ dataset, backbone/revision, split, freeze policy, loss, batch, epoch budget và checkpoint rule cố định, chỉ đổi yếu tố nêu trong câu hỏi. Không tăng seed theo p-value. Dùng validation để phát triển; test chỉ chạy sau khi khóa finalist theo [PLAN](PLAN.md) và [DECISIONS](../docs/DECISIONS.md).

## 6. Chất lượng và giới hạn hồ sơ

- Artifact cho exp-021, 030, 032–036 ghi `status=completed`, `verification=unverified`, `wandb_sync=synced`; do đó số ở đây được trích từ artifact local đã có, nhưng chưa gắn nhãn verified.
- `experiments/experiment_tracker.csv` hiện vẫn liệt kê các run mới là planned và chưa chứa các metric trên. Cần đồng bộ tracker sau đối chiếu, không sửa trạng thái chỉ dựa vào tên thư mục.
- Có run ID trùng giữa artifact (ví dụ run-059/run-058 xuất hiện ở nhiều experiment). Xác định artifact theo experiment ID trong manifest **và** resolved config; trước khi dùng dữ liệu như hồ sơ verified cần đối chiếu W&B URL, config fingerprint, checkpoint và tracker để giải quyết xung đột ID.
- exp-034 thiếu summary.json; bảng dùng metrics.jsonl. Các bản export W&B có thể là snapshot cũ, nên không được dùng thay cho manifest/config của artifact local khi chúng không khớp.
- Không có metric test hợp lệ trong báo cáo này. Metric test để trống cho đến khi có finalization đã khóa và evaluation artifact.

## 7. Nguồn dữ liệu

Metric lấy từ `artifacts/cmoe_vihsd/exp-*/summary.json`; riêng exp-034 lấy từ `metrics.jsonl`. Cấu hình và quan hệ đối chứng lấy từ `configs/experiments/vihsd/exp-*.yaml`; cách diễn giải thiết kế theo D017, D020–D024 trong [DECISIONS](../docs/DECISIONS.md). Tình trạng dự kiến và cổng nghiên cứu xem tại [PLAN](PLAN.md). Không gộp dữ liệu lịch sử trước refactor vào bảng này.
