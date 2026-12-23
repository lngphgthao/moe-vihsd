# Báo cáo kết quả và luồng trả lời câu hỏi

Cập nhật 2026-12-23: kết quả mới nhất ở mục 11; mục 1–10 là hồ sơ các đợt trước.

Mục 1–7 viết ngày 2026-12-01. Báo cáo này tách kết quả screening đã có artifact khỏi kết luận cần xác nhận. Metric bên dưới là **validation**, chọn checkpoint theo macro F1; chưa có test finalist được khóa trong scope hiện hành.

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

## 8. PhoBERT ViHSD: exp-011 và fine-tune tiếp exp-038/039/040

Đối chiếu artifact local ngày 2026-12-02. Tất cả full run, seed 42, cùng split ViHSD
(train 24048 / validation 2672 / test 6680), backbone PhoBERT-base revision
`01daacda68afe13d83023d16ec647239e344a1e6`, max length 128. Checkpoint được chọn
theo validation macro F1. Bảng ghi thang điểm 0–1; số được làm tròn 4 chữ số.

| Experiment | Run ID* | Thiết lập | Val loss | Val accuracy | Val macro F1 | Val weighted F1 | Test loss | Test accuracy | Test macro F1 | Test weighted F1 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| exp-011 | run-021 | Original head; fine-tune toàn bộ; LR 1e-5 | 0.5097 | 0.8671 | **0.6794** | **0.8667** | 0.5105 | **0.8692** | **0.6566** | **0.8686** |
| exp-038 | run-058 | MoE mean/top-2, coef 0; khởi tạo từ exp-035; encoder LR 1e-5, head 1e-4, router 3e-5 | 1.2384 | **0.8679** | 0.6537 | 0.8605 | 1.2208 | 0.8597 | 0.6060 | 0.8522 |
| exp-039 | run-058* | Như exp-038, head LR giảm còn 3e-5 | 0.7422 | 0.8593 | 0.6441 | 0.8548 | 0.7381 | 0.8576 | 0.6220 | 0.8545 |
| exp-040 | run-063 | Như exp-039, encoder LR giảm còn 3e-6; checkpoint nguồn là đường dẫn Drive riêng | 0.5830 | 0.8597 | 0.6314 | 0.8513 | 0.5946 | 0.8533 | 0.5958 | 0.8470 |

| Experiment | Val F1 CLEAN | Val F1 OFFENSIVE | Val F1 HATE | Test F1 CLEAN | Test F1 OFFENSIVE | Test F1 HATE |
|---|---:|---:|---:|---:|---:|---:|
| exp-011 | 0.9353 | **0.5202** | 0.5827 | **0.9375** | **0.4466** | **0.5857** |
| exp-038 | 0.9349 | 0.4367 | **0.5896** | 0.9314 | 0.3466 | 0.5401 |
| exp-039 | 0.9310 | 0.4359 | 0.5654 | 0.9293 | 0.3779 | 0.5589 |
| exp-040 | 0.9304 | 0.3988 | 0.5650 | 0.9271 | 0.3166 | 0.5436 |

### Quan sát

- Exp-011 có macro F1 cao nhất cả validation và test trong bốn artifact: 0.6794/0.6566.
  Đây là baseline original độc lập. Resolved config exp-038/039 trỏ tới checkpoint
  exp-035; exp-040 ghi đường dẫn Drive khác nên artifact hiện có không xác nhận nguồn
  checkpoint đó. Pooling cũng khác: exp-011 dùng native PhoBERT sequence
  classification head trên biểu diễn CLS; ba MoE dùng masked mean của hidden states
  tại mọi vị trí `attention_mask=1` (có cả special tokens). Vì vậy đối chiếu này không
  cô lập hiệu ứng loại head hay pooling.
- Trong ba run MoE, exp-038 đứng đầu validation macro F1 (0.6537), nhưng exp-039
  đứng đầu test macro F1 (0.6220). Thứ tự trên validation không dự báo thứ tự test
  giữa các cấu hình này; không chọn lại cấu hình bằng test.
- Từ exp-038 sang exp-039, chỉ giảm head LR: validation macro F1 giảm 0.0096,
  test macro F1 tăng 0.0160. Từ exp-039 sang exp-040, giảm encoder LR: validation
  macro F1 giảm 0.0127 và test macro F1 giảm 0.0263. Mỗi cấu hình chỉ có một seed,
  do đó đây là mô tả screening, không phải ước lượng hiệu ứng ổn định.
- CLEAN là lớp dễ nhất (test F1 khoảng 0.927–0.938). OFFENSIVE là điểm yếu nhất;
  exp-011 đạt 0.4466 test F1, cao hơn ba MoE (0.3166–0.3779). HATE test F1 dao động
  0.5401–0.5857, cao nhất ở exp-011.
- Validation-to-test macro F1 giảm lần lượt 0.0228, 0.0477, 0.0220, 0.0356 cho
  exp-011/038/039/040. Chênh lệch này mô tả các split hiện có, không tự nó chứng minh
  overfitting hay thay thế phân tích nhiều seed.
- Khác biệt pooling có thể ảnh hưởng đáng kể đến biểu diễn đầu vào và F1 theo lớp;
  không thể quy phần chênh exp-011 so với MoE cho riêng pooling từ các run này vì
  đồng thời khác classifier/head và lịch sử train (checkpoint exp-040 chưa xác minh).
  Một phép
  screening MoE riêng trước đó (exp-021 CLS → exp-034 masked mean) tăng validation
  macro F1 khoảng 0.0220, nhưng dùng encoder frozen và budget 50 epoch; đó chỉ là tín
  hiệu trong thiết lập ấy, không phải ước lượng hiệu ứng pooling cho exp-011/038–040.

### Chất lượng hồ sơ và giới hạn

- `summary.json` cung cấp validation; `evaluation/test.json` cung cấp test và per-class
  metrics. Cả bốn manifest ghi `completed`, `verification=unverified`, `wandb_sync=synced`.
  Tracker CSV hiện không có dòng cho bốn experiment này.
- Run ID `run-058` bị trùng giữa exp-038 và exp-039, trong khi W&B URL và config
  fingerprint khác nhau. Cần sửa/đối chiếu định danh tracker với W&B trước khi đánh dấu
  verified; bảng này phân biệt kết quả bằng experiment ID và artifact path.
- Test evaluation đã tồn tại trong artifact nhưng hồ sơ hiện có không chứng minh các
  experiment này là finalist đã khóa trước khi mở test. Vì vậy test được báo cáo như
  kết quả đã quan sát, không dùng để chọn cấu hình hay tuyên bố xác nhận finalist.
- Nguồn: `artifacts/cmoe_vihsd/exp-{011,038,039,040}/summary.json`,
  `evaluation/test.json`, `manifest.json`, `resolved_config.yaml`. `*` đánh dấu ID
  lặp cần giải quyết; kết quả exp-039 không bị gộp với exp-038.
- Implementation xác nhận MoE `pooling: mean` dùng trung bình các hidden states có
  mask 1 tại `src/models/classifier.py`; original gọi native
  `AutoModelForSequenceClassification` tại `src/models/heads/original.py`.

## 9. D034: head gốc so với MoE top-2, full FT, 10 seed (2026-12-07)

PhoBERT-base, cấu hình khóa D034 (ViHSD exp-053/082, ViANLI exp-050/084), seed 42–51, run-400..457, cùng
commit `3b2c92b`. Validation dùng chọn checkpoint; test chỉ báo cáo. Hiệu số MoE − head gốc ghép cặp theo
seed, đơn vị điểm macro F1; TOST với ngưỡng ±1 điểm (CI 90% nằm trong ±1).

| Dataset | Split | Head gốc | MoE top-2 | Hiệu số | CI 95% | TOST ±1 | MoE thắng |
|---|---|---|---|---|---|---|---|
| ViHSD | val | 0.6862 ± 0.0081 | 0.6846 ± 0.0049 | −0.16 | [−0.82, +0.51] | tương đương | 5/10 |
| ViHSD | test | 0.6538 ± 0.0039 | 0.6511 ± 0.0076 | −0.27 | [−0.67, +0.14] | tương đương | 3/10 |
| ViANLI | val | 0.4515 ± 0.0047 | 0.4457 ± 0.0048 | −0.58 | [−1.05, −0.12] | tương đương | 1/10 |
| ViANLI | test | 0.4444 ± 0.0064 | 0.4367 ± 0.0118 | −0.77 | [−1.77, +0.24] | chưa kết luận | 3/10 |

Quan sát:
- ViHSD: MoE và head gốc tương đương trong ±1 điểm trên cả validation và test. Mức +1.0 điểm của MoE ở
  một seed (run-281, D034) không lặp lại khi có 10 seed.
- ViANLI: MoE thấp hơn khoảng 0.6 điểm trên validation, nhất quán (1/10 seed thắng, CI 95% không chứa 0),
  nhưng vẫn trong ngưỡng tương đương. Test dao động lớn hơn nên chưa kết luận.
- Routing tại best checkpoint (validation): entropy trung bình 1.374 (ViHSD) và 1.365 (ViANLI), sát mức tối
  đa ln 4 = 1.386; tải mỗi expert 18–30%. Router top-2 với balance coef 0.1 gần như chia đều, nên MoE head
  hoạt động gần với trung bình hai expert. Đây là động lực cho D035.
- Thời gian mỗi run khoảng 14 phút (ViHSD) và 6 phút (ViANLI), không khác đáng kể giữa hai head.
- Seed 42 chạy lại khác run cũ cùng cấu hình (ViHSD head gốc 0.6759 so với 0.6803 ở run-173), cho thấy nhiễu
  do GPU không deterministic ở mức vài phần nghìn.

Nguồn: `kaggle_outputs/d034/lane_{A,B,C}` (tracker, `summary.json`, `evaluation/test.json`,
`diagnostics/validation.json`, `manifest.json`); tracker đã gộp vào `experiments/experiment_tracker.csv`.

## 10. D035: router ReLU (screening) và top-1 kiểu Switch, seed 42 (2026-12-08)

27 run (run-460..475, 480..483, 490..492, 500..502, 510..514), đều completed, cùng commit `27a8ce9`.
Một seed nên mọi chênh lệch chỉ là tín hiệu. Thang nhiễu tham chiếu từ D034 (10 seed, full FT): SD của
hiệu số ghép cặp khoảng 0.9 điểm (ViHSD) và 0.65 điểm (ViANLI); chênh dưới khoảng 1 điểm coi như nhiễu.

### 10.1 Router ReLU, full FT (cơ sở exp-082 / exp-084)

a: đúng paper; b: chặn λ ≤ 1; c: chặn λ ≤ 1 và router LR 1e-4. "Expert active" và tải lấy trên validation
tại best checkpoint (đã gồm fallback). "0 expert (train)" là tỉ lệ example có cả bốn gate ReLU bằng 0 ở epoch
tốt nhất, tức tỉ lệ dùng fallback khi train. NMI: lớp × lượt gán expert trên validation.

| Dataset | Độ thưa | Biến thể | Run | Val F1 | Test F1 | Expert active | 0 expert (train) | λ ở epoch tốt nhất | Tải 4 expert | NMI |
|---|---|---|---|---|---|---|---|---|---|---|
| ViHSD | 0.5 | a | run-460 | 0.6891 | 0.6535 | 1.98 | 0% | ≈0 (3e-177) | .50/.00/.01/.48 | 0.02 |
| ViHSD | 0.5 | b | run-461 | 0.6935 | 0.6514 | 2.04 | 0% | ≈0 | .49/.04/.02/.45 | 0.04 |
| ViHSD | 0.5 | c | run-462 | 0.6889 | 0.6494 | 1.94 | 0% | ≈0 | .51/.00/.00/.49 | 0.01 |
| ViHSD | 0.75 | a | run-470 | 0.6844 | 0.6494 | 1.01 | 1.4% | 0.28 | .82/.00/.18/.00 | 0.32 |
| ViHSD | 0.75 | b | run-471 | 0.6816 | 0.6490 | 1.06 | 1.6% | 0.83 | .12/.00/.10/.77 | 0.28 |
| ViHSD | 0.75 | c | run-472 | 0.6881 | 0.6557 | 1.00 | 0.4% | 0.07 | .00/.00/.00/1.0 | 0.04 |
| ViANLI | 0.5 | a | run-463 | 0.4476 | 0.4337 | 2.04 | 0% | ≈0 | .49/.02/.49/.00 | 0.00 |
| ViANLI | 0.5 | b | run-464 | 0.4514 | 0.4441 | 1.91 | 0% | ≈0 | .53/.01/.47/.00 | 0.00 |
| ViANLI | 0.5 | c | run-465 | 0.4370 | 0.4407 | 1.83 | 0% | ≈0 | .53/.00/.47/.00 | 0.00 |
| ViANLI | 0.75 | a | run-473 | 0.4299 | 0.4166 | 1.12 | 10.1% | 8e-4 | .56/.36/.00/.07 | 0.05 |
| ViANLI | 0.75 | b | run-474 | 0.4440 | 0.4394 | 1.10 | 9.5% | 0.40 | .46/.38/.08/.08 | 0.04 |
| ViANLI | 0.75 | c | run-475 | 0.4486 | 0.4270 | 1.00 | 10.1% | 1e-11 | 1.0/.00/.00/.00 | 0.00 |

Đối chiếu MoE top-2 D034 (10 seed, validation): ViHSD 0.6846 ± 0.0049 (khoảng 0.6771–0.6920), ViANLI
0.4457 ± 0.0048 (0.4410–0.4531); NMI của top-2 seed 42 (run-401/405) là 0.015 và 0.019.

Quan sát:
- Chất lượng: mọi biến thể ViHSD nằm trong hoặc sát khoảng của top-2 D034. ViANLI 0.75-a (0.4299) và 0.5-c
  (0.4370) thấp hơn khoảng D034, các biến thể còn lại nằm trong khoảng. Không có biến thể nào tốt hơn rõ rệt.
- Độ thưa 0.5: L1 gần như không hoạt động. Router ReLU khởi tạo đã có độ thưa khoảng 0.5 nên λ giảm liên tục
  về khoảng 0 (1e-100 trở xuống). Router dồn về đúng hai expert cố định cho hầu như mọi example, hai expert còn
  lại gần như chết; gate chỉ đổi độ lớn theo example. Thực chất là tổ hợp mềm của hai expert cố định, không còn
  chọn expert theo example, và không liên quan đến lớp (NMI ≤ 0.04).
- Độ thưa 0.75: λ hoạt động (khoảng 0.01–1), độ thưa train đạt đúng 0.75, validation 0.72–0.75, khoảng một expert
  mỗi example. Routing dồn về một đến hai expert; hai ô (ViHSD-c, ViANLI-c) dồn 100% về một expert. ViHSD 0.75-a/b
  có chuyên môn hóa theo lớp rõ nhất trong mọi run đến nay (NMI 0.28–0.32: CLEAN về một expert, OFFENSIVE/HATE
  về expert khác). ViANLI không có chuyên môn hóa theo lớp ở bất kỳ biến thể nào.
- Fallback: không cần ở độ thưa 0.5; ViHSD 0.75 khoảng 0.4–1.6% example, ViANLI 0.75 khoảng 10% example khi train.
- Vụ nổ λ thấy trong mô phỏng tổng hợp không xảy ra: λ không chặn (a) chỉ lên tối đa khoảng 0.8; chặn λ ≤ 1 gần
  như không có tác dụng. Router LR 1e-4 (c) làm routing dồn về một expert nhanh hơn ở 0.75.

### 10.2 Top-1 kiểu Switch so với top-2 tham chiếu cùng ô, seed 42

Tham chiếu là cấu hình top-2 tốt nhất theo validation của ô đó (chọn trong một lưới), nên so sánh thiên về
phía top-2. "Coef" là balance loss coef (giữ nguyên như tham chiếu).

| Dataset | Cách huấn luyện | Coef | Top-2 val / test | Top-1 val / test | Δ val (điểm) | Tải top-1 trên validation |
|---|---|---|---|---|---|---|
| ViHSD | frozen | 0.1 | 0.6087 / 0.5601 | 0.5764 / 0.5603 | −3.2 | cân bằng (.25/.18/.34/.23) |
| ViHSD | two-stage s1 | 0 | 0.6031 / 0.5791 | 0.5869 / 0.5702 | −1.6 | 99% một expert |
| ViHSD | two-stage s2 | 0 | 0.6749 / 0.6260 | 0.6913 / 0.6614 | +1.6 | 100% một expert |
| ViHSD | full FT | 0.1 | 0.6902 / 0.6487 | 0.6905 / 0.6528 | +0.0 | .33/.38/.11/.18 |
| ViANLI | frozen = s1 | 0 | 0.3394 / 0.3728 | 0.3529 / 0.3672 | +1.4 | 100% một expert |
| ViANLI | two-stage s2 | 0 | 0.4224 / 0.4298 | 0.4436 / 0.4328 | +2.1 | 100% một expert |
| ViANLI | full FT | 0.1 | 0.4525 / 0.4294 | 0.4399 / 0.4303 | −1.3 | cân bằng (.27/.28/.21/.24) |
| SST-2 | frozen | 0 | 0.9383 / 0.8876 | 0.9316 / 0.8840 | −0.7 | .53/.09/.37/.01 |
| SST-2 | two-stage s1 | 0 | 0.9026 / 0.8828 | 0.8952 / 0.8805 | −0.7 | .25/.06/.04/.65 |
| SST-2 | two-stage s2 | 0 | 0.9528 / 0.9587 | 0.9560 / 0.9461 | +0.3 | .49/.19/.20/.12 |
| SST-2 | full FT | 0.1 | 0.9529 / 0.9415 | 0.9509 / 0.9461 | −0.2 | cân bằng |
| MNLI | frozen | 0 | 0.6248 / 0.6356 | 0.6171 / 0.6208 | −0.8 | .00/.40/.33/.27 |
| MNLI | full FT | 0 | 0.8765 / 0.8748 | 0.8730 / 0.8764 | −0.4 | 100% một expert |
| ANLI | frozen | 0 | 0.3443 / 0.3402 | 0.3357 / 0.3276 | −0.9 | 99.7% một expert |
| ANLI | full FT | 0 | 0.4965 / 0.4906 | 0.4926 / 0.4912 | −0.4 | .59/.00/.00/.41 |

Quan sát:
- Full FT: top-1 ngang top-2 trên cả năm dataset (|Δ| ≤ 1.3 điểm, trong mức nhiễu một seed). Top-1 ViHSD full FT
  (0.6905) nằm trong khoảng 10 seed của top-2 D034; ViANLI full FT (0.4399) thấp hơn khoảng D034 (0.4410–0.4531).
- Frozen: top-1 thấp hơn ở 4/5 dataset; ViHSD giảm 3.2 điểm trên validation nhưng test bằng nhau (0.5603 so
  với 0.5601), nên một phần là thiên lệch chọn tham chiếu.
- Two-stage stage 2: top-1 cao hơn trên ViHSD (+1.6 val, +3.5 test) và ViANLI (+2.1 val), nhưng ở cả hai ô top-1
  đã dồn 100% về một expert, tức thực chất là head một MLP; tham chiếu top-2 của hai ô này cũng là cấu hình yếu
  (best epoch 7/7 và 1/7).
- Không có balance loss (coef 0), top-1 dồn về một expert ở 6/10 ô; top-2 coef 0 trước đó cũng thường dồn về hai
  expert (.50/.00/.00/.50). Có balance loss 0.1, tải cân bằng nhưng entropy router gần tối đa (1.35–1.38),
  tức router vẫn gần như chia đều xác suất. Riêng ViHSD full FT top-1 có chuyên môn hóa vừa phải theo lớp
  (NMI 0.12; 83% example OFFENSIVE vào một expert).
- Chi phí: thời gian mỗi run gần như không đổi giữa top-1, top-2 và ReLU (head chiếm phần rất nhỏ so với encoder).

Nguồn: `kaggle_outputs/d035/lane_{A,B,C}`; top-2 tham chiếu trong `kaggle_outputs/d028`–`d034`; tracker đã gộp.

## 11. D040–D049: 30 seed và phân tách nguồn gốc khác biệt (đối chiếu artifact 2026-12-23)

Tính lại trực tiếp từ `summary.json`, `evaluation/test.json` và `predictions.json` của từng run (version Kaggle
54–86), không lấy từ Excel. 655 run full của D040–D049 đã gộp vào tracker: 594 completed, 61 failed. Cả 61 run
lỗi đều do không tải được `vinai/phobert-base` (gated repo), không phải do kết quả huấn luyện; run thay thế có ID mới
(D043, D048). Mọi run đủ test khớp tracker và không run nào dừng sớm. Trạng thái `verification` vẫn là `unverified`
vì chưa đối chiếu W&B; manifest ghi `working_tree_dirty=true` ở mọi run.

Đơn vị: điểm phần trăm macro F1. Hiệu số ghép cặp theo seed. "CI seed" là paired t 95%; "CI bootstrap" lấy lại cả
seed và mẫu test (2000 lần), nên tính thêm dao động do chọn mẫu test. TOST dùng biên ±1 điểm theo CI seed.

**Số seed đã tăng 10 → 15 → 30 sau khi xem số liệu**, và test đã được xem ở các đợt trước. Vì vậy p-value của
mục 11.1 không phải p-value của một thiết kế cố định trước. Mục 11.2 có số seed cố định trước (D049).

### 11.1 RQ1: MoE + projection, masked mean, so với head gốc

| Ô | n | Head gốc (test) | MoE (test) | Hiệu số test | CI seed | CI bootstrap | TOST | Hiệu số val [CI seed] |
|---|---|---|---|---|---|---|---|---|
| ViHSD full FT | 30 | 65.29 ± 0.67 | 65.14 ± 0.68 | −0.16 | [−0.47, +0.16] | [−0.72, +0.44] | tương đương | +0.23 [−0.10, +0.55] |
| ViANLI full FT | 30 | 44.29 ± 0.71 | 43.47 ± 1.05 | −0.82 | [−1.29, −0.35] | [−1.86, +0.16] | không đạt | −0.26 [−0.61, +0.09] |
| SST-2 full FT | 30 | 94.40 ± 0.57 | 94.57 ± 0.41 | +0.17 | [−0.08, +0.42] | [−0.18, +0.58] | tương đương | −0.12 [−0.25, +0.01] |
| MNLI full FT | 30 | 87.66 ± 0.16 | 87.70 ± 0.15 | +0.04 | [−0.05, +0.13] | [−0.10, +0.19] | tương đương | +0.03 [−0.05, +0.11] |
| ANLI full FT | 30 | 49.57 ± 0.55 | 49.51 ± 0.57 | −0.06 | [−0.35, +0.23] | [−0.53, +0.38] | tương đương | +0.17 [−0.06, +0.41] |
| ViHSD frozen | 30 | 53.76 ± 0.75 | 55.89 ± 0.86 | +2.13 | [+1.64, +2.62] | [+0.92, +3.41] | không đạt | +1.95 [+1.56, +2.34] |
| ViANLI frozen | 25 | 35.74 ± 1.57 | 37.70 ± 1.06 | +1.96 | [+1.14, +2.78] | [−0.20, +3.92] | không đạt | +0.14 [−0.27, +0.56] |

- Full FT: bốn trên năm tập tương đương trong ±1 điểm. ViANLI thấp hơn head gốc theo CI seed, nhưng CI bootstrap còn
  chứa 0: kết luận đúng cho tập test này, chưa chắc cho mẫu test khác.
- ViHSD frozen là ô duy nhất MoE cao hơn theo cả hai loại CI và cả validation.
- ViANLI frozen thiếu seed 43–47 ở cả hai nhánh (exp-162, exp-080) vì lỗi tải model. Lợi thế trên test không thấy ở validation và CI bootstrap
  chứa 0, nên không dùng làm bằng chứng MoE có lợi.

### 11.2 RQ2: tách routing, pooling và head (full FT)

M-cls: MoE dùng CLS. D: MLP một expert H=2051 cùng tổng tham số. O: head gốc cùng LR head. M-mean: MoE masked mean.

| Phép so | Ô | n | Hiệu số test | CI seed | CI bootstrap | p | TOST | Hiệu số val [CI seed] |
|---|---|---|---|---|---|---|---|---|
| **Routing: M-cls − D (chính)** | ViANLI | 30 | +0.20 | [−0.26, +0.65] | [−0.60, +0.98] | 0.383 | tương đương | +0.31 [−0.07, +0.70] |
| | ViHSD | 30 | +0.02 | [−0.32, +0.37] | [−0.51, +0.53] | 0.897 | tương đương | −0.13 [−0.47, +0.21] |
| | SST-2 | 15 | −0.10 | [−0.36, +0.16] | [−0.61, +0.36] | 0.418 | tương đương | +0.05 [−0.08, +0.18] |
| M-cls − O | ViANLI | 30 | +0.44 | [−0.22, +1.09] | [−0.52, +1.34] | 0.183 | tương đương | +0.78 [+0.40, +1.17] |
| | ViHSD | 30 | −0.10 | [−0.47, +0.28] | [−0.65, +0.44] | 0.611 | tương đương | −0.18 [−0.49, +0.14] |
| | SST-2 | 15 | −0.19 | [−0.51, +0.12] | [−0.74, +0.32] | 0.211 | tương đương | +0.03 [−0.11, +0.16] |
| Pooling: M-mean − M-cls | ViANLI | 30 | −0.82 | [−1.35, −0.29] | [−1.85, +0.27] | 0.004 | không đạt | −0.94 [−1.35, −0.53] |
| | ViHSD | 30 | −0.19 | [−0.54, +0.16] | [−0.74, +0.36] | 0.267 | tương đương | +0.67 [+0.37, +0.97] |
| | SST-2 | 15 | +0.30 | [−0.08, +0.68] | [−0.25, +0.89] | 0.114 | tương đương | −0.11 [−0.22, +0.01] |

- **Routing:** ở cả ba ô full FT, thay MoE bằng một MLP cùng số tham số cho kết quả tương đương trong ±1 điểm. Không
  thấy lợi ích của khối nhiều expert. Phép so chính còn ô thứ tư (ViHSD frozen, `d049_sat`) đang chạy; p Holm chỉ tính khi đủ bốn ô.
- **Pooling trên ViANLI:** MoE masked mean thấp hơn MoE CLS ở cả test và validation, với độ lớn bằng mức thấp hơn head
  gốc ở 11.1. Khi dùng CLS, MoE không còn thấp hơn. Dữ liệu phù hợp với giải thích mức giảm đến từ pooling, không phải
  từ MoE. Đối chứng MLP mean pooling (D050-C) kiểm tra trực tiếp điều này.
- Ảnh hưởng của pooling khác nhau theo tập: trên ViHSD, validation nghiêng về mean nhưng test không cho thấy khác biệt.
- M-mean chạy ở commit cũ hơn M-cls, nên phép so pooling không cùng commit.

### 11.3 ViHSD: bỏ mẫu test trùng văn bản với train

746/6680 mẫu test trùng train sau khi chuẩn hóa. Tính lại trên 5934 mẫu còn lại:

| Phép so | n | Toàn bộ test | Không trùng | CI seed (không trùng) |
|---|---|---|---|---|
| MoE mean − head gốc, full FT | 30 | −0.16 | −0.13 | [−0.47, +0.21] |
| MoE mean − head gốc, frozen | 30 | +2.13 | +1.61 | [+1.08, +2.14] |
| Routing: M-cls − D | 30 | +0.02 | +0.02 | [−0.33, +0.37] |
| M-cls − O | 30 | −0.10 | −0.10 | [−0.49, +0.30] |
| Pooling: M-mean − M-cls | 30 | −0.19 | −0.19 | [−0.54, +0.15] |

Không kết luận nào đổi chiều; lợi thế khi đóng băng encoder nhỏ hơn khoảng 0.5 điểm.

### 11.4 RQ3: hành vi expert tại best checkpoint, trên validation

Tải đều khi CV = 0 và tải lớn nhất = 0.25. Entropy chia cho ln 4. NMI giữa lớp và expert đã hiệu chỉnh ngẫu nhiên.
Trung bình ± SD theo seed.

| Cấu hình | n | Balance coef | CV tải | Tải lớn nhất | Entropy / ln 4 | NMI |
|---|---|---|---|---|---|---|
| ViHSD full FT, mean (exp-161) | 30 | 0.1 | 0.147 ± 0.078 | 0.292 ± 0.024 | 0.996 ± 0.001 | 0.023 ± 0.012 |
| ViHSD full FT, CLS (exp-165) | 30 | 0.1 | 0.181 ± 0.083 | 0.308 ± 0.028 | 0.995 ± 0.003 | 0.029 ± 0.013 |
| ViHSD frozen, mean (exp-158) | 30 | 0.1 | 0.127 ± 0.059 | 0.291 ± 0.022 | 0.885 ± 0.019 | 0.012 ± 0.006 |
| ViANLI full FT, mean (exp-164) | 30 | 0.1 | 0.142 ± 0.115 | 0.296 ± 0.042 | 0.993 ± 0.004 | 0.009 ± 0.006 |
| ViANLI full FT, CLS (exp-166) | 30 | 0.1 | 0.123 ± 0.063 | 0.287 ± 0.021 | 0.990 ± 0.008 | 0.009 ± 0.005 |
| ViANLI frozen, mean (exp-162) | 25 | 0 | 0.723 ± 0.162 | 0.463 ± 0.047 | 0.988 ± 0.007 | 0.002 ± 0.002 |
| SST-2 full FT, mean (exp-176) | 30 | 0.1 | 0.148 ± 0.064 | 0.300 ± 0.020 | 0.999 ± 0.001 | 0.061 ± 0.056 |
| SST-2 full FT, CLS (exp-185) | 15 | 0.1 | 0.201 ± 0.093 | 0.308 ± 0.028 | 0.997 ± 0.006 | 0.087 ± 0.070 |
| MNLI full FT, mean (exp-172) | 30 | 0 | 0.871 ± 0.179 | 0.500 ± 0.000 | 0.582 ± 0.176 | 0.070 ± 0.096 |
| ANLI full FT, mean (exp-179) | 30 | 0 | 0.887 ± 0.184 | 0.491 ± 0.039 | 0.906 ± 0.057 | 0.007 ± 0.011 |

- Các cấu hình có coef 0.1 đều chia tải gần đều; ba cấu hình có coef 0 đều dồn tải (một expert nhận gần 50% lượt gán,
  tức mức tối đa của top-2). Coef lại đi cùng tập dữ liệu và chế độ train, nên đây là tương quan; D050-B so coef 0.1 với
  0 trên cùng tập để kiểm tra trực tiếp.
- NMI trung bình không quá 0.09 ở mọi cấu hình: chưa thấy expert chuyên theo lớp. Điều này không loại trừ chuyên môn hóa theo tiêu chí khác.
- Entropy sát tối đa nghĩa là xác suất router gần đều, dù top-2 vẫn chọn expert khác nhau giữa các mẫu.

Nguồn: `kaggle_outputs_restored/` (ngoài Git); bảng đầy đủ tại `experiments/analysis/2026-12-23/`; lệnh:
`scripts/analyze_paired.py`, `scripts/find_test_overlap.py`, `scripts/analyze_experts.py`.
