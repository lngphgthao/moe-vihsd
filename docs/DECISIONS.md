# Quyết định hiện hành

## D052 — 2026-12-25: số expert được chọn, router ReLU và số expert (RQ2, RQ3)

Người dùng yêu cầu ngày 2026-12-25 soạn năm điều kiện dưới đây để trả lời "vì sao top-2, vì sao bốn expert" và bỏ top-3, rồi
duyệt chạy cùng ngày. D052 thay điểm 4 của D049 (không chạy thêm top-1 và ReLU).

Đã xem trước khi quyết định: toàn bộ D049, D050 và sàng lọc D035 (một seed, chưa có projection). E chỉ từng chạy ở 1 (MLP) và 4; k ở 1
và 2; H của MoE chỉ 512. Kết quả của tham chiếu exp-165/166 và của MLP exp-183/182 đã biết. D050 không thấy router học hơn router cố
định, nên khác biệt nhỏ giữa các điều kiện là kết quả được dự đoán trước.

| Điều kiện (full FT, CLS, có projection) | ViHSD | ViANLI | Khác tham chiếu (top-2, E=4, H=512) |
|---|---|---|---|
| Top-1 kiểu Switch | exp-205 | exp-210 | top_k 1, weight không chuẩn hóa lại |
| Top-4 (mọi expert) | exp-206 | exp-211 | top_k 4 |
| Router ReLU, độ thưa 0.5 | exp-207 | exp-212 | router và regularizer (L1 thay balance loss) |
| E=2, H=1025 | exp-208 | exp-213 | num_experts, expert_hidden_dim; tổng tham số bằng nhau |
| E=8, H=256 | exp-209 | exp-214 | num_experts, expert_hidden_dim; nhiều hơn 6.148 tham số (dưới 0,2% đầu phân lớp) |

Quyết định, cố định trước khi chạy:
1. Seed: ViANLI 42–71 (30), ViHSD 42–56 (15), như D050. Không tăng seed theo kết quả. Tổng 225 run.
2. Họ D052-A (chính, Holm trên sáu phép so): top-1, top-4, ReLU, mỗi điều kiện trừ top-2, trên hai tập. Họ D052-B (chính, Holm trên bốn
   phép so): E=2 và E=8, mỗi điều kiện trừ E=4. Họ D052-C (mô tả): top-1 trừ top-4; E=2 và E=8 trừ MLP một expert.
3. Metric chính macro F1 test, kèm validation; paired t, CI 95%, TOST ±1 điểm. Báo kèm tải, entropy và NMI.
4. Top-2, E=4 vẫn là cấu hình chính dù kết quả thế nào; D052 chỉ đo độ nhạy, không chọn lại cấu hình bằng test.
5. ReLU dùng biến thể b của D035 (λ ≤ 1, router LR 3e-5): validation cao nhất trong sáu biến thể ở seed 42 trên cả hai tập (ViHSD
   0.6935, ViANLI 0.4515). Quy tắc chọn của D035 (không expert nào tải dưới 1%) không chọn được biến thể nào; ở đây chấp nhận khả năng dồn tải.
6. Lane `configs/groups/d052` (run-2000..2224), smoke `d052_smoke` (run-2230..2239). Năm điều kiện của một seed nằm cùng lane. Chỉ chạy
   lại run lỗi, bằng ID mới.

| Phiên (hai GPU) | Nội dung | Run | Giờ quota ước tính |
|---|---|---|---|
| a0, a1 | ViANLI | 150 | 7,4 |
| b0, b1 | ViHSD 42–49 | 40 | 4,7 |
| c0, c1 | ViHSD 50–56 | 35 | 4,7 |

Tổng khoảng 16,8 giờ quota, theo thời gian mỗi run đã đo của MoE (ViANLI 5,9 phút, ViHSD 14,2 phút), chưa tính cài đặt và smoke. Chỉ đẩy
sau khi D051 xong và quota reset (7:00 ngày 26/12).

Giới hạn: H giảm khi E tăng, nên họ B đo việc chia cùng số tham số thành nhiều expert, không tách riêng E và H. Với E=2 top-2 và E=4 top-4,
mọi expert luôn chạy. Tham số kích hoạt mỗi mẫu khác nhau giữa các điều kiện. Top-1 đổi cả cách nhân weight; ReLU đổi cả regularizer.
E khác nhau làm khởi tạo khác nhau dù cùng seed. exp-165, 166, 182, 183 chạy ở commit trước. Chưa khảo sát top-3, H khi giữ E=4, và các
tập tiếng Anh.

## D051 — 2026-12-24: đối chứng một MLP trên ANLI/MNLI, SST-2 đóng băng và router cố định khi đóng băng (RQ1–RQ3)

Người dùng yêu cầu ngày 2026-12-24 dùng gần hết quota 30 giờ của cả ba tài khoản trước 7:00 thứ Bảy 26/12 cho thực nghiệm
bổ sung; trợ lý chọn nội dung dưới đây. Trần 25 giờ/tuần trong quy tắc tự động hóa được nâng cho tuần này.

Đã xem trước khi quyết định: toàn bộ D049 và D050. D049 không thấy MoE hơn MLP cùng tham số ở bốn ô. D050 không thấy router
học hơn router cố định (ViANLI +0,03; ViHSD +0,01) và trên MLP, mean trừ CLS là −0,14 ở test ViANLI (validation −0,76).
Vì vậy D051 mở rộng sang ô chưa có đối chứng, không thêm seed cho ô đã có kết quả.

| Ô | Điều kiện chạy | Seed | Run |
|---|---|---|---|
| ANLI full FT | exp-193 MoE CLS, exp-194 MLP CLS, exp-195 MLP mean | 42–56 | 45 |
| MNLI full FT | exp-196 MLP mean | 42–51 | 10 |
| SST-2 full FT | exp-197 MLP mean | 42–56 | 15 |
| SST-2 đóng băng | exp-198 head gốc, exp-174 MoE mean (chạy lại), exp-199 MoE CLS, exp-200 MLP CLS, exp-201 MLP mean | 42–56 | 75 |
| ViHSD đóng băng | exp-202 MLP CLS, exp-203 MoE coef 0, exp-204 MoE coef 0 và LR router 0 | 42–56 | 45 |

Quyết định, cố định trước khi chạy:
1. Họ D051-A (chính, Holm trên bảy phép so): MoE trừ MLP cùng tham số, cùng pooling, ở ANLI CLS, ANLI mean, MNLI mean, SST-2 mean,
   SST-2 đóng băng CLS và mean, ViHSD đóng băng CLS.
2. Họ D051-B (chính, một phép so): router học trừ router cố định khi đóng băng encoder, ViHSD.
3. Họ D051-C (mô tả): pooling theo từng loại head; MoE trừ head gốc trên SST-2 đóng băng. Danh sách đầy đủ ở `scripts/analyze_paired.py`.
4. Metric chính macro F1 test, kèm validation; paired t, CI 95%, TOST ±1 điểm. Không tăng seed theo kết quả. MNLI chỉ 10 seed vì mỗi run
   khoảng 116 phút và SD hiệu số trước đó khoảng 0,23 điểm.
5. Lane `configs/groups/d051` (run-1700..1889): a0–a5 acc1, b0–b5 acc2, c0–c5 acc3, mỗi phiên hai lane. Smoke một lần mỗi config bằng
   `d051_smoke`. Run lỗi chỉ chạy lại bằng ID mới.

Giới hạn: SST-2 đóng băng dùng công thức 20 epoch, LR head 3e-4 của exp-174 vì chi phí; ở seed 42, công thức 50 epoch (exp-173) có
validation cao hơn, và LR của head gốc không được dò riêng. exp-172, 176, 179, 158, 167, 184, 186 chạy ở commit trước. MNLI chỉ có mean pooling.
ANLI và MNLI dùng coef 0, nên routing ở đó là routing dồn tải.

## D050 — 2026-12-23: router học được, balance loss và pooling của MLP (RQ2, RQ3)

Người dùng duyệt kế hoạch và cho dùng cả ba tài khoản ngày 2026-12-23. Toàn bộ 210 run full FT của D049 đã chạy ngày 17/12
(version 83–86); 30 run ViHSD frozen (`d049_sat`) đẩy ngày 23/12 (version 91).

Bối cảnh: D049 thay cả khối nhiều expert bằng một MLP, nên không tách routing học được với việc trung bình hai expert. Balance
loss mới được so ở seed 42. Hiệu ứng pooling mới đo trên MoE. Kết quả sơ bộ của D049 đã được xem trước khi viết quyết định này.

Quyết định:
1. Config mới, mỗi config chỉ đổi một yếu tố (`tests/test_d050.py`):

| Điều kiện | ViANLI | ViHSD | Khác với |
|---|---|---|---|
| MoE CLS, balance coef 0 | exp-187 | exp-188 | exp-166 / exp-165 |
| Như trên, LR router 0 (ma trận router giữ giá trị khởi tạo) | exp-189 | exp-190 | exp-187 / exp-188 |
| MLP một expert, masked mean | exp-191 | exp-192 | exp-182 / exp-183 |

2. Seed cố định trước: ViANLI 42–71, ViHSD 42–56. Không tăng seed theo kết quả. ViANLI nhiều seed hơn vì SD hiệu số khoảng
   1,2 điểm, so với khoảng 0,7 của ViHSD.
3. Phép so chính. Họ D050-B: router học trừ router cố định (187 − 189, 188 − 190). Họ D050-C: MLP mean trừ MLP cls
   (191 − 182, 192 − 183). Metric là macro F1 test, kèm validation; paired t, CI 95%, TOST ±1 điểm, Holm trong từng họ.
   Balance 0,1 trừ 0 (F1, tải, NMI) chỉ mô tả.
4. Lane `configs/groups/d050`: b0, b1 (ViANLI, acc2, khoảng 5,1 giờ) và c0, c1 (ViHSD, acc3, khoảng 6,2 giờ), run-1540..1674.
   Smoke trước full. `keep_checkpoints: false` như D049.
5. Chỉ chạy lại run lỗi hoặc `stopped_early`, bằng run ID mới.

Giới hạn: phép chiếu trước router vẫn học, nên router cố định chỉ là ma trận router cố định. Các điều kiện đối chứng của D049
chạy ở commit trước.

## D049 — 2026-12-17: chốt ba câu hỏi nghiên cứu và đối chứng phân tách cho RQ2

Người dùng chọn ngày 2026-12-17, sau khi rà soát phạm vi và kết quả 30 seed; chờ GVHD góp ý. Nội dung RQ ở
`docs/THESIS_SPECIFICATION.md`, kế hoạch chạy ở `experiments/PLAN.md`.

Bối cảnh (tính lại từ `experiments/KET_QUA_THEO_SEED_D047_D048.xlsx`, chưa đối chiếu W&B/artifact; điểm macro F1
trên test, MoE + projection trừ head gốc, ghép cặp theo seed):

| Ô | n | Hiệu số | CI 95% | TOST ±1 |
|---|---|---|---|---|
| ViHSD full FT | 30 | −0.16 | [−0.47, +0.16] | tương đương |
| ViANLI full FT | 30 | −0.82 | [−1.29, −0.35] | không đạt; MoE thấp hơn (p = 0.0014) |
| SST-2 full FT | 30 | +0.17 | [−0.08, +0.42] | tương đương |
| MNLI full FT | 30 | +0.04 | [−0.05, +0.13] | tương đương |
| ANLI full FT | 30 | −0.06 | [−0.35, +0.23] | tương đương |
| ViHSD frozen | 30 | +2.13 | [+1.64, +2.62] | không đạt; MoE cao hơn |
| ViANLI frozen | 25 | +1.96 | [+1.14, +2.78] | không đạt; validation chỉ +0.14 |

Các hiệu số này trộn pooling, LR head, cấu trúc MLP, số tham số và routing. Ở seed 42, MoE dùng CLS trên ViHSD
frozen (exp-167) đạt test 0.520 so với head gốc 0.534, gợi ý pooling đóng vai trò lớn; một seed chưa đủ kết luận.

Quyết định:
1. RQ2 dùng ba head cùng CLS, cùng projection và cùng LR head 1e-4 khi full FT: head gốc, MLP một expert H=2051
   (cùng tổng tham số với MoE), MoE E=4 top-2. Config C1–C3 cũ (exp-107..112) không có projection nên không dùng.
2. Dataset của RQ2: ViHSD và ViANLI là chính (có khác biệt cần giải thích, chi phí thấp); SST-2 là tập kiểm tra
   trên tiếng Anh và RoBERTa. ANLI và MNLI cần khoảng 53 và 56 giờ GPU cho 15 seed nên chỉ phục vụ RQ1.
3. Config mới exp-180..186, lane `d049`, `d049_sat` và `d049_colab` (run-1300..1539). Số seed cố định trước: ViHSD/ViANLI full FT 30 seed (42–71); SST-2 và ViHSD frozen 15 seed (42–56).
   Không tăng seed theo kết quả. Báo cáo phải nêu các đợt trước đã tăng 10 → 15 → 30 seed sau khi xem số liệu.
4. Top-1, ReLU và two-stage không chạy thêm; báo cáo ở phần khám phá hoặc bổ sung.
5. Phân loại dataset theo ba mức kích thước (mốc 10.000 và 100.000 mẫu train) và ba mức độ khó (điểm chuẩn hóa của
   head gốc, mốc 0.40 và 0.75); định nghĩa và bảng ở `docs/THESIS_SPECIFICATION.md`. So với D028, ViHSD và SST-2
   chuyển từ nhỏ sang trung bình. Ngưỡng đặt sau khi thấy số liệu nên chỉ dùng để mô tả.
6. Lane D049 đặt `keep_checkpoints: false`: xóa best checkpoint sau khi đã ghi kết quả test, vì một phiên tới 66 run,
   mỗi checkpoint khoảng 0.5 GB, sẽ vượt 20 GB của `/kaggle/working`. Đây là ngoại lệ của quy tắc giữ checkpoint; vẫn giữ
   manifest, config, metrics, diagnostics và dự đoán test. Muốn dùng lại trọng số phải train lại.

## D048 — 2026-12-16: chạy lại 32 run PhoBERT lỗi 401 của tài khoản A (D045 và D046)

Bối cảnh: phiên tài khoản A của D045 (version 73) và D046 (version 74) thiếu secret `HF_TOKEN`, nên mọi run PhoBERT báo 401 GatedRepoError khi tải `vinai/phobert-base` (B và C có token, không lỗi). Mỗi bộ có 14 run lỗi và 2 run stage 2 bị bỏ qua vì stage 1 lỗi; các run MNLI, ANLI và SST-2 (roberta-base) của A vẫn hoàn tất. Lỗi bench d047 của B và C không phải lỗi run: bảng `estimate_lanes.py` mặc định ước lượng mọi lane trong khi mỗi tài khoản chỉ bench hai lane của mình.

Quyết định: lane `configs/groups/d048/{a0,a1}.yaml` (khoảng 4.4 giờ mỗi lane), cấu hình và seed giữ nguyên, run ID mới run-1200..1231; chạy `--group-set d048 --lanes a0 a1` trên tài khoản đã có `HF_TOKEN`. Run cũ không dùng khi tổng hợp.

| Run cũ | Run mới | Experiment | Seed | Lane |
|---|---|---|---|---|
| run-902 | run-1200 | exp-080 | 57 | a0 |
| run-905 | run-1201 | exp-159 | 57 | a0 |
| run-906 | run-1202 | exp-160 | 57 | a0 |
| run-904 | run-1203 | exp-158 | 57 | a0 |
| run-915 | run-1204 | exp-161 | 57 | a0 |
| run-917 | run-1205 | exp-077 | 58 | a0 |
| run-908 | run-1206 | exp-050 | 59 | a0 |
| run-911 | run-1207 | exp-053 | 60 | a0 |
| run-1002 | run-1208 | exp-080 | 62 | a0 |
| run-1005 | run-1209 | exp-159 | 62 | a0 |
| run-1006 | run-1210 | exp-160 | 62 | a0 |
| run-1004 | run-1211 | exp-158 | 62 | a0 |
| run-1015 | run-1212 | exp-161 | 62 | a0 |
| run-1017 | run-1213 | exp-077 | 63 | a0 |
| run-1008 | run-1214 | exp-050 | 64 | a0 |
| run-1011 | run-1215 | exp-053 | 65 | a0 |
| run-903 | run-1216 | exp-053 | 57 | a1 |
| run-916 | run-1217 | exp-080 | 58 | a1 |
| run-918 | run-1218 | exp-159 | 58 | a1 |
| run-919 | run-1219 | exp-160 | 58 | a1 |
| run-921 | run-1220 | exp-164 | 59 | a1 |
| run-912 | run-1221 | exp-158 | 60 | a1 |
| run-924 | run-1222 | exp-161 | 60 | a1 |
| run-925 | run-1223 | exp-077 | 61 | a1 |
| run-1003 | run-1224 | exp-053 | 62 | a1 |
| run-1016 | run-1225 | exp-080 | 63 | a1 |
| run-1018 | run-1226 | exp-159 | 63 | a1 |
| run-1019 | run-1227 | exp-160 | 63 | a1 |
| run-1021 | run-1228 | exp-164 | 64 | a1 |
| run-1012 | run-1229 | exp-158 | 65 | a1 |
| run-1024 | run-1230 | exp-161 | 65 | a1 |
| run-1025 | run-1231 | exp-077 | 66 | a1 |

## D045 — 2026-12-16: nâng đợt seed lên 30 seed (42..71) cho mọi điều kiện đã có 15 seed

Bối cảnh: các điều kiện đã có (hoặc đã lên lane) seed 42..56. Quyết định: chạy thêm seed 57..71 (15 seed) cho cả 5 dataset, mỗi điều kiện một run mỗi seed, giữ nguyên cấu hình: ViHSD exp-053, 077, 158, 161 và two-stage exp-159 rồi 160; ViANLI exp-050, 080, 164 và exp-162 rồi 163 (exp-162 vừa là frozen projection vừa là stage 1, chỉ chạy một lần mỗi seed); SST-2 exp-064, 176; ANLI exp-044, 179; MNLI exp-041, 172. Top-2 gốc (exp-082, 084) không chạy thêm (D040). Seed 43..56 của two-stage nằm ở D044.

Chia theo seed để mỗi phiên có đủ cặp cùng seed: d045 = seed 57..61, d046 = 62..66, d047 = 67..71. Mỗi group set có sáu lane a0, a1, b0, b1, c0, c1, mỗi lane khoảng 7.5 giờ (tổng khoảng 135.6 giờ GPU, 255 run). Mỗi tài khoản chạy ba phiên (một phiên mỗi group set): `--group-set d045 --account A --mode full`, rồi d046, d047; khoảng 22.5 giờ quota mỗi tài khoản, nằm trong 30 giờ còn lại. Run ID: d045 run-900..984, d046 run-1000..1084, d047 run-1100..1184 (chừa ID trống cho retry). Giờ ước lượng thô: exp-053, 050, 077 chưa bench; bench trước (`--mode bench`) nếu cần. Trước khi chạy kiểm tra các run ID chưa có trên W&B; ba tài khoản checkout cùng một commit.

## D043 — 2026-12-12: chạy lại 25 run lỗi của D040 và D042

Bối cảnh: tải `vinai/phobert-base` trả 403 GatedRepoError từ khoảng 23:09–23:23 ngày 11/12 (giờ VN). D040 lỗi 7 run (run-664 và run-682 train xong nhưng thiếu kết quả test; 637, 639, 665, 683, 684 chưa train); D042 lane c0, c1 lỗi 18 run (738..746, 752..760). D041 không bị ảnh hưởng.

Quyết định: lane `configs/groups/d043/{a0,a1}.yaml`, chạy bằng `--group-set d043 --lanes a0 a1` trên một tài khoản đã tải được phobert-base. Cấu hình và seed giữ nguyên, cấp run ID mới (run-761..785). Run cũ không dùng khi tổng hợp. D042 lane b0, b1 chưa tải về nên chưa đưa vào.

| Run cũ | Run mới | Experiment | Seed | Lane |
|---|---|---|---|---|
| run-664 | run-761 | exp-158 | 55 | a0 |
| run-665 | run-762 | exp-158 | 56 | a0 |
| run-637 | run-763 | exp-164 | 49 | a0 |
| run-738 | run-764 | exp-162 | 48 | a0 |
| run-739 | run-765 | exp-162 | 49 | a0 |
| run-740 | run-766 | exp-162 | 50 | a0 |
| run-741 | run-767 | exp-162 | 51 | a0 |
| run-742 | run-768 | exp-162 | 52 | a0 |
| run-743 | run-769 | exp-162 | 53 | a0 |
| run-744 | run-770 | exp-162 | 54 | a0 |
| run-745 | run-771 | exp-162 | 55 | a0 |
| run-746 | run-772 | exp-162 | 56 | a0 |
| run-682 | run-773 | exp-053 | 54 | a1 |
| run-683 | run-774 | exp-053 | 55 | a1 |
| run-684 | run-775 | exp-053 | 56 | a1 |
| run-639 | run-776 | exp-164 | 50 | a1 |
| run-752 | run-777 | exp-080 | 48 | a1 |
| run-753 | run-778 | exp-080 | 49 | a1 |
| run-754 | run-779 | exp-080 | 50 | a1 |
| run-755 | run-780 | exp-080 | 51 | a1 |
| run-756 | run-781 | exp-080 | 52 | a1 |
| run-757 | run-782 | exp-080 | 53 | a1 |
| run-758 | run-783 | exp-080 | 54 | a1 |
| run-759 | run-784 | exp-080 | 55 | a1 |
| run-760 | run-785 | exp-080 | 56 | a1 |

## D042 — 2026-12-12: đợt chạy trong khung quota còn lại trước khi reset 07:00

Bối cảnh: quota chưa reset tới 07:00; còn khoảng 6 giờ ở một tài khoản (B) và 12 giờ ở một tài khoản (C). Quota tính theo từng phiên, hai GPU trong một phiên tính một phiên, nên mỗi tài khoản chạy một phiên hai lane và cân hai lane để không GPU nào rảnh. Chưa có kết quả D040 và D041 trên máy (chưa tải), nên đợt này chỉ gồm phần chắc chắn chưa chạy.

Quyết định: lane `configs/groups/d042/{b0,b1,c0,c1}.yaml`, chạy bằng `--group-set d042 --account B` và `--account C`, mỗi tài khoản một phiên.

| Lane | Nội dung | Giờ ước |
|---|---|---|
| b0 (B, GPU 0) | MNLI head gốc exp-041 seed 50, 51; ViANLI frozen projection exp-162 seed 43..47 | 4.7 |
| b1 (B, GPU 1) | MNLI exp-041 seed 52, 53; ViANLI frozen head gốc exp-080 seed 43..47 | 4.7 |
| c0 (C, GPU 0) | MNLI exp-041 seed 54, 55; ViANLI frozen projection exp-162 seed 48..52 | 4.7 |
| c1 (C, GPU 1) | MNLI exp-041 seed 56; ViANLI frozen projection exp-162 seed 53..56 và head gốc exp-080 seed 48..56 | 4.3 |

Run ID: MNLI head gốc run-726..732 (seed 50..56, tiếp công thức D041), ViANLI frozen projection run-733..746 (seed 43..56), ViANLI frozen head gốc run-747..760 (seed 43..56). Hoàn tất MNLI head gốc 15 seed (seed 42 dùng lại run-100; seed 43..49 ở D041) và đưa ViANLI frozen vào đợt seed (exp-080 chọn khi hai LR hòa, D040). Mỗi phiên khoảng 4.9 giờ quota; quota thừa (khoảng 1 giờ ở B, 7 giờ ở C) không dùng. Nếu run D041 của tài khoản A bị bỏ (MNLI seed 47 run-723, seed 49 run-725) thì thêm vào lane c1 sau khi xác nhận.

## D041 — 2026-12-11: phiên thứ hai của mỗi tài khoản (đối chứng head gốc ANLI, MNLI và ViANLI projection còn lại)

Bối cảnh: quota tính theo từng phiên chạy song song; hai GPU trong một phiên tính một phiên. D040 dùng một phiên mỗi tài khoản (khoảng 17.5 giờ quota trong 51 giờ); phiên thứ hai chạy cùng lúc tới trước 23:59, mỗi phiên vẫn hai lane cân nhau để không GPU nào rảnh. Quota A còn khoảng 4.1 giờ sau phiên D040 nên phiên thứ hai của A ngắn (hai run MNLI mỗi lane); B và C đủ quota cho phiên khoảng 5.5 giờ.

Quyết định: lane `configs/groups/d041/{a0,a1,b0,b1,c0,c1}.yaml`, chạy bằng `--group-set d041 --account <A|B|C>`, một phiên mỗi tài khoản, cùng lúc với phiên D040.

| Lane | Nội dung | Giờ ước |
|---|---|---|
| a0 (A, GPU 0) | MNLI head gốc exp-041 seed 46, 47 | 3.7 |
| a1 (A, GPU 1) | MNLI head gốc exp-041 seed 48, 49 | 3.7 |
| b0 (B, GPU 0) | ANLI head gốc exp-044 seed 43..47 | 5.3 |
| b1 (B, GPU 1) | ANLI head gốc exp-044 seed 48..52 | 5.3 |
| c0 (C, GPU 0) | ANLI head gốc exp-044 seed 53..56; ViANLI projection exp-164 seed 51..56 | 5.4 |
| c1 (C, GPU 1) | MNLI head gốc exp-041 seed 43, 44, 45 | 5.6 |

Run ID: ANLI head gốc run-705..718 (seed 43..56), MNLI head gốc run-719..725 (seed 43..49), ViANLI projection theo công thức D039 (run-641..651 cho seed 51..56). Sau D041, ANLI đủ cặp (projection D040, head gốc D041). Để sau: MNLI head gốc seed 50..56 (7 run, khoảng 13 giờ) và ViANLI frozen (28 run, đang hoãn vì gần mức đoán ngẫu nhiên, D040). exp-041 chọn vì LR chung 2e-5 khớp exp-172; nếu muốn đối chứng LR head 1e-4 thì dùng exp-058 và phải chạy lại cả seed 42. Quota A hụt thì bỏ run thứ hai mỗi lane a0, a1.

## D040 — 2026-12-11: đợt seed còn lại, chia theo quota trong ngày (frozen và đối chứng head gốc)

Bối cảnh: D039 chạy đợt seed 15 seed (42..56) cho biến thể projection; ViHSD, SST-2 và MNLI đã đủ, ANLI (exp-179) và ViANLI (exp-164) chưa chạy vì các lane D039 chạy trước khi thêm hai dataset này. Tracker chỉ có đối chứng head gốc cùng seed cho ViHSD và ViANLI ở seed 42..51 (D034). Ba tài khoản còn 10, 18 và 23 giờ quota; hôm nay còn khoảng 6 giờ tới 23:59, phần còn lại để sau khi quota reset. Quota tính theo từng phiên, hai GPU trong một phiên tính một phiên, nên mỗi tài khoản chạy một phiên hai lane và cân hai lane cùng độ dài để không có GPU rảnh.

Quyết định:
- Top-2 gốc (không projection) không còn là nhánh so sánh; biến thể projection là biến thể chính của top-2. Đối chứng nhiều seed chỉ còn head gốc. exp-082 và exp-084 seed 52..56 bỏ.
- Frozen chạy nhiều seed cho ViHSD, cả nhánh projection (exp-158) lẫn head gốc, seed 43..56 (seed 42 dùng lại). LR head của head gốc chọn theo validation seed 42 (D031, run-260/261): exp-077 (LR 1e-3, val 0.5566, test 0.5344) hơn exp-076 (LR 1e-4, val 0.4925, test 0.4800). ViANLI frozen (exp-162 với exp-079/080) hoãn: mọi cấu hình đều gần mức đoán ngẫu nhiên (val 0.351..0.361 so với 0.333). Với head gốc ViANLI hai LR hòa (exp-079 0.3512, exp-080 0.3517); nếu chạy sẽ dùng exp-080 theo quy tắc validation cao hơn, ghi rõ là hòa.
- Đối chứng head gốc full FT cần seed: ViHSD exp-053 seed 52..56, ViANLI exp-050 seed 52..56, SST-2 exp-064 seed 42..56 (LR head 1e-4 khớp exp-176). Để sau: MNLI exp-041 seed 43..56 (LR chung 2e-5 khớp exp-172, khoảng 1.85 giờ mỗi run) và ANLI exp-044 seed 43..56 (khoảng 1.05 giờ mỗi run).
- Chọn exp-064 và exp-041 là suy luận từ LR của exp-176 và exp-172; exp-059, exp-064 và exp-096 hiện là planned trong tracker, cần đối chiếu lại.

Lane `configs/groups/d040/{a0,a1,b0,b1,c0,c1}.yaml`, một phiên mỗi tài khoản:

| Lane | Nội dung | Giờ ước |
|---|---|---|
| a0 (A, GPU 0) | ViHSD frozen projection exp-158 seed 43..56 | 5.9 |
| a1 (A, GPU 1) | ViHSD frozen head gốc exp-077 seed 43..56 | 5.9 |
| b0 (B, GPU 0) | ANLI exp-179 seed 43..47 | 5.3 |
| b1 (B, GPU 1) | ANLI exp-179 seed 48..52 | 5.3 |
| c0 (C, GPU 0) | ANLI exp-179 seed 53..56; ViHSD exp-053 seed 52..56; ViANLI exp-164 seed 49, 50 | 5.8 |
| c1 (C, GPU 1) | SST-2 exp-064 seed 42..56; ViANLI exp-050 seed 52..56; ViANLI exp-164 seed 43..48 | 5.6 |

Run ID: ANLI và ViANLI giữ công thức D039 (ANLI run-(624 + 2(s − 43)), ViANLI run-(625 + 2(s − 43))); các run mới là run-652..704 (a0 652..665, a1 666..679, c0 ViHSD head gốc 680..684, c1 SST-2 685..699, c1 ViANLI head gốc 700..704). Các run ANLI seed 43..56 và ViANLI seed 43..50 trong lane D039 chuyển sang D040; không chạy lại lane D039. ViANLI exp-164 seed 51..56 (run-641..651 theo công thức) và đối chứng ANLI/MNLI đã có lane ở D041; ViANLI frozen vẫn hoãn.
Chưa bench ViANLI full FT (ước 0.2 giờ mỗi run); nếu lane quá giờ thì bỏ các seed lớn nhất ở cuối lane, không cắt giữa chừng. Test chạy sau mỗi run chỉ để báo cáo. Config exp-053 và exp-050 chạy ở commit hiện tại, khác commit khóa D034; test hồi quy D035 xác nhận cấu hình cũ cho cùng forward và loss, nêu lại ở phần hạn chế.
Chưa chạy test hay smoke GPU cho lane D040; trước khi chạy kiểm tra run-652..704 chưa có trên W&B và chạy `--group-set d040 --account A --mode smoke`.

## D039 — 2026-12-11: biến thể projection D038 trên MNLI, SST-2, ANLI và đợt seed

Bối cảnh: biến thể projection của D038 (phạm vi moe, mean pooling, `input_dropout` 0.1, top-2) là ứng viên biến thể chính. Mới có seed 42 trên ViHSD và ViANLI (D038). Đợt này chạy biến thể trên ba dataset còn lại (MNLI, SST-2, ANLI), bắt đầu đợt nhiều seed cho ViHSD, SST-2, MNLI, ANLI và ViANLI, chia cho ba tài khoản (A, B, C), mỗi tài khoản hai GPU, đều dưới khoảng 10 giờ mỗi phiên.

Quyết định (chuẩn bị, chưa khóa finalist; danh sách seed và quy trình thống kê chốt ở D036):
- Screening seed 42:
  - MNLI: exp-172 (khác exp-059 chỉ ở `head.projection`; projection học với LR chung 2e-5 như phần còn lại của exp-059), run-574.
  - SST-2: frozen exp-173 (từ exp-067), two-stage stage 1 exp-174 (từ exp-060) và stage 2 exp-175 (từ exp-061, init_from exp-174), full FT exp-176 (từ exp-096), run-584..587.
  - ANLI: frozen = stage 1 exp-177 (từ exp-066) rồi stage 2 exp-178 (init_from exp-177), run-588..589; full FT exp-179 (từ exp-045), run-590.
- Đợt seed 43..56 (14 seed; seed 42 dùng lại run cùng ô, tổng 15 seed), full FT, exp-161 (ViHSD, seed 42 là run-561 của D038), exp-176 (SST-2, seed 42 là run-587), exp-172 (MNLI, seed 42 là run-574):
  - ViHSD seed 43..51 là run-575..583, seed 52..56 là run-591..595.
  - SST-2 và MNLI: SST-2 seed s là run-(596 + 2(s − 43)), MNLI seed s là run-(597 + 2(s − 43)).
  - ANLI (exp-179, seed 42 là run-590) seed s là run-(624 + 2(s − 43)); ViANLI (exp-164, seed 42 là run-566 của D038) seed s là run-(625 + 2(s − 43)). Seed 43..56 như các dataset trên.
- Chia lane, giờ ước lượng từ bench trên Kaggle (`scripts/estimate_lanes.py`, tốc độ train bench trung bình theo experiment; thiên về chậm vì gồm warm-up):

| Lane | Nội dung | Giờ |
|---|---|---|
| a0 (A, GPU 0) | MNLI seed 42, 49, 50; SST-2 seed 53..56; ViANLI seed 43; ANLI seed 43..45 | 9.75 |
| a1 (A, GPU 1) | ANLI frozen rồi stage 2; MNLI seed 51, 52; ViANLI seed 44..47; ANLI seed 46, 47 | 9.7 |
| b0 (B, GPU 0) | SST-2 bốn run, ANLI full; MNLI seed 53, 54; ViANLI seed 48; ANLI seed 48, 49 | 9.8 |
| b1 (B, GPU 1) | ViHSD seed 43..56; MNLI seed 55, 56; ViANLI seed 49..51; ANLI seed 50, 51 | 9.8 |
| c0 (C, GPU 0) | MNLI seed 43..45; SST-2 seed 43..47; ANLI seed 52..54 | 9.85 |
| c1 (C, GPU 1) | MNLI seed 46..48; SST-2 seed 48..52; ViANLI seed 52..56; ANLI seed 55, 56 | 9.8 |

  Các phần đã có bench (xem dưới) dùng giờ bench; phần ViANLI (exp-164) chưa có bench, ước khoảng 0.2 giờ mỗi run nên cần bench lại trước khi chạy full.
  Bench cho MNLI khoảng 1.8–1.9 giờ mỗi run (175–181 ví dụ/giây), SST-2 full khoảng 0.2 giờ, ViHSD khoảng 0.2 giờ (207 ví dụ/giây), ANLI frozen 2.1 giờ và stage 2 1.0 giờ, ANLI full 1.0 giờ, SST-2 frozen/s1/s2 là 1.9/0.4/0.2 giờ. Trước đợt ANLI/ViANLI, sáu lane dài 6.4–7.5 giờ; sau khi thêm ANLI (14 run, khoảng 1.05 giờ mỗi run) và ViANLI (14 run, ước), sáu lane dài 9.7–9.85 giờ; phiên mỗi tài khoản bằng lane dài hơn (A 9.75, B 9.8, C 9.85 giờ), budget 11.5 giờ, dư khoảng 1.7 giờ. Bảng bench lần đầu báo "c1 vượt budget" do `estimate_lanes.py` gán mọi run của exp-172/exp-176 cho lane cuối; đã sửa để cộng theo từng lane (`lane_entries`, thêm `--lanes`) và thêm `tests/test_estimate_lanes.py`.
- Mỗi config SST-2 và ANLI khác cấu hình top-2 tốt nhất theo validation của ô (như D035) chỉ ở `head.projection`; riêng exp-178 khác exp-177 ở freeze_backbone và recipe stage 2.
- ANLI stage 2: lưới D028–D035 chưa có top-2 stage 2 cho ANLI, nên exp-178 không có tham chiếu top-2 cùng ô. Recipe stage 2 theo SST-2 exp-061 (3 epoch, LR encoder 2e-5, head/router 3e-5); chỉ so được với frozen và full FT của chính biến thể.
- Tham số projection học với LR head của ô: 1e-3 (SST-2 frozen, ANLI frozen), 3e-4 (SST-2 stage 1), 3e-5 (stage 2) và 1e-4 (full FT), khác 1e-4 ở ViHSD/ViANLI.
- Tham chiếu SST-2/ANLI: top-2 và top-1 Switch ở RESULTS mục 10.2 (SST-2 frozen 0.9383, s1 0.9026, s2 0.9528, full 0.9529; ANLI frozen 0.3443, full 0.4965).
- Đối chứng nhiều seed: head gốc (exp-053) và top-2 (exp-082) của ViHSD chỉ có seed 42..51 (D034), nên seed 52..56 chưa có đối chứng cùng seed; SST-2 và MNLI chưa có đối chứng nhiều seed (chỉ seed 42), nên đợt seed của hai dataset này chỉ cho độ phân tán của biến thể projection trừ khi chạy thêm đối chứng.
- Đối chứng nhiều seed cho ViANLI: head gốc (exp-050) và top-2 (exp-084) có seed 42..51 (D034), nên seed 52..56 của ViANLI chưa có đối chứng cùng seed. ANLI chưa có đối chứng nhiều seed (chỉ seed 42), nên đợt seed ANLI chỉ cho độ phân tán của biến thể projection trừ khi chạy thêm đối chứng.
- ANLI full FT khoảng 1.05 giờ mỗi run nên ANLI là phần dài nhất của đợt seed; nếu bench lại cho thấy lane vượt budget thì bỏ các seed ANLI cuối lane (seed lớn nhất) thay vì cắt giữa chừng.

Ghi chú 2026-12-11: các run ANLI và ViANLI của đợt seed (run-624..651) chưa chạy ở D039 (các lane D039 chạy trước khi thêm hai dataset này) và đã chuyển sang D040 và D041; đã xóa chúng khỏi `configs/groups/d039`, các lane D039 chỉ còn run-574..623 và không chạy lại.

Kiểm tra: `load_config` nạp đúng exp-172, exp-161 và exp-173..179; so với config nền chỉ khác ở `head.projection` (trừ exp-178); mọi đường dẫn trong lane D039 tồn tại; run-574..651 mỗi ID xuất hiện đúng một lần trong sáu lane, và mỗi `init_from` đứng sau stage 1 cùng tên trong cùng lane.

## D038 — 2026-12-09: projection sát head gốc hơn (dropout đầu vào)

Người dùng yêu cầu 2026-12-09: projection D037 chưa khớp hoàn toàn head phân lớp RoBERTa/PhoBERT, cần chạy lại cho sát head gốc.

Bối cảnh: head gốc là `dropout → Linear(d, d) → tanh → dropout → out_proj` trên CLS. Projection D037 chỉ có
`Linear → tanh → dropout`, thiếu dropout trước Linear. Dropout sau tanh vẫn có nhưng đứng trước expert (use_residual
false nên classifier chỉ nhận đầu ra expert), không đứng ngay trước lớp ra. Chưa đổi các khác biệt sau, ghi lại để
nêu khi báo cáo: pooling của các run D037 là masked mean (head gốc dùng CLS); `classifier_dropout` giữ 0.0 (đã có
dropout 0.1 sau tanh và trong từng expert, đặt thêm sẽ thành ba lớp dropout trên cùng đường).

Quyết định:
1. Thêm `model.head.projection.input_dropout` (mặc định 0.0): dropout trên h trước Linear. Mặc định tắt thì không
   tạo module, state_dict và forward/loss giữ nguyên mọi config D037 trở về trước. Dropout không có tham số nên
   key checkpoint không đổi. Chỉ áp dụng cho nhánh projection; ở phạm vi `router`, expert vẫn nhận h không dropout.
2. Chạy lại phạm vi `moe` (bản chính), ViHSD và ViANLI, đủ ba cách huấn luyện, screening seed 42, `input_dropout: 0.1`
   (7 run, exp-158..164, run-560..566). Mỗi config chỉ khác config D037 phạm vi moe cùng ô ở `input_dropout`;
   so với D037 moe và top-2 tham chiếu của ô (RESULTS 10.2):
   | Dataset | Cách huấn luyện | D037 moe | D038 |
   |---|---|---|---|
   | ViHSD | frozen | exp-148 | exp-158 |
   | ViHSD | two-stage s1 / s2 | exp-150 / exp-152 | exp-159 / exp-160 |
   | ViHSD | full FT | exp-140 | exp-161 |
   | ViANLI | frozen = s1 / s2 | exp-154 / exp-156 | exp-162 / exp-163 |
   | ViANLI | full FT | exp-142 | exp-164 |
   Stage 2 khởi tạo từ stage 1 cùng cấu hình. Không chạy phạm vi `router` (không phải bản sát head gốc).
3. Lane `configs/groups/d038`: b0 (run-560, 561, 566; khoảng 50 phút), b1 (run-562..565; khoảng 60 phút), tài khoản B.
   Kiểm tra phụ pooling CLS (tài khoản A): cùng bảng 7 ô nhưng `head.pooling: cls` (exp-165..171, run-567..573),
   vì head gốc lấy token CLS còn các run D034/D037 dùng masked mean. Lane a0 (run-567 ViHSD full, 568 ViANLI full,
   569 ViHSD frozen; khoảng 50 phút), lane a1 (run-570..573, two-stage s1 → s2 cho ViHSD rồi ViANLI; khoảng
   60 phút). Mỗi config chỉ khác config D038 mean pooling cùng ô ở `pooling`; stage 2 CLS khởi tạo từ stage 1 CLS.
   Chỉ so với head original cùng seed/cách huấn luyện và với bản mean pooling D038; không so với tham chiếu top-2 cũ.
   Validation macro F1 để chọn; test chạy sau mỗi run chỉ để báo cáo. Chưa chạy nhiều seed; nhiễu giữa seed ở các ô
   này khoảng 0.02–0.03 F1 (D034, D037), nên một seed chỉ là tín hiệu. Đợt seed (D036) chỉ sau khi chốt cấu hình.

Kiểm chứng cài đặt (2026-12-09, CPU, encoder nhỏ): `tests/test_d038_projection.py` (6 test cấu trúc + 1 test lane):
tắt thì giống hệt D037 (state_dict, forward ở train và eval), bật không thêm tham số và eval không đổi, dropout chỉ
khi train, đúng vị trí trước Linear và chỉ ở nhánh projection, kiểm tra giá trị hợp lệ, config model, config/lane.
Cùng test_d037_projection và test_heads: 18 test qua. Chưa smoke GPU; chưa chạy toàn bộ suite (`test_groups` cần
`scripts/`).
Trước khi chạy: kiểm tra run-560..566 chưa có trên W&B, smoke trên Kaggle (`--group-set d038 --account B --mode smoke`).

## D037 — 2026-12-08: projection sau pooling trước router; router ReLU trên dữ liệu lớn

Góp ý GVHD 2026-12-08 (người dùng chuyển lại): (1) thêm một lớp projection và dropout sau pooling, trước
router, chạy thử trên 1–2 dataset để xem có cải thiện không; (2) với router ReLU, chạy thêm trên dữ liệu lớn
xem có thay đổi hay khác biệt nào. Số D036 vẫn dành cho đợt seed mở rộng.

Bối cảnh: MoE head hiện đưa thẳng vector pooled h (masked mean hoặc CLS từ `last_hidden_state`, không qua
pooler HF) vào router và expert. Head gốc (`AutoModelForSequenceClassification`, RoBERTa/XLM-R/PhoBERT) có
dropout → Linear(d, d) → tanh → dropout trên CLS trước lớp ra, nên hai nhánh D034 khác nhau cả ở phần
projection, không chỉ ở MoE.

Quyết định:
1. Thêm `model.head.projection` (mặc định không có, không tạo tham số, giữ nguyên forward/loss của mọi
   config cũ): h' = Dropout(act(W h)), W là Linear(d, d), act mặc định tanh (như head gốc), dropout 0.1.
   `scope: moe` đưa h' vào router, expert, shared expert và residual; `scope: router` chỉ đưa h' vào router,
   expert vẫn nhận h. Tham số projection thuộc nhóm LR head. Projection được tạo sau các module cũ nên cùng
   seed thì router/expert/classifier khởi tạo giống hệt D034.
2. Thí nghiệm projection: ViHSD và ViANLI, đủ ba cách huấn luyện (người dùng yêu cầu 2026-12-08), hai phạm vi,
   screening seed 42 (14 run). Mỗi config chỉ khác top-2 tốt nhất theo validation của ô đó ở `head.projection`
   (cùng tham chiếu như bảng top-1 D035, RESULTS 10.2):
   | Dataset | Cách huấn luyện | Tham chiếu top-2 | moe | router |
   |---|---|---|---|---|
   | ViHSD | frozen | exp-078 | exp-148 | exp-149 |
   | ViHSD | two-stage s1 / s2 | exp-054 / exp-055 | exp-150 / exp-152 | exp-151 / exp-153 |
   | ViHSD | full FT | exp-082 | exp-140 | exp-141 |
   | ViANLI | frozen = s1 / s2 | exp-051 / exp-052 | exp-154 / exp-156 | exp-155 / exp-157 |
   | ViANLI | full FT | exp-084 | exp-142 | exp-143 |
   Stage 2 khởi tạo từ stage 1 cùng phạm vi. Một seed chỉ là tín hiệu (nhiễu khoảng 1 điểm theo D034); tham
   chiếu top-2 được chọn trong một lưới nên so sánh thiên về phía tham chiếu. Chỉ chạy đợt nhiều seed sau khi
   chốt cấu hình (người dùng nhắc 2026-12-08). Lưu ý: tham chiếu chạy ở commit cũ; test hồi quy xác nhận config
   cũ cho cùng forward/loss.
3. Router ReLU trên MNLI (382.7k example, khoảng 35.9k bước, so với khoảng 5.3k bước ở ViHSD): cơ sở exp-059
   (top-2 full FT, coef 0, LR chung 2e-5; top-1 tương ứng exp-137), độ thưa {0.5, 0.75} × biến thể {a: đúng
   paper, b: chặn λ ≤ 1}, fallback argmax, seed 42 (exp-144..147, 4 run, khoảng 1 giờ 50 phút mỗi run). Không
   có biến thể c vì exp-059 đã dùng LR chung cho router. Câu hỏi: với nhiều bước hơn, L1 ở độ thưa 0.5 có hoạt
   động không, độ thưa có hội tụ, expert có chết, routing có chuyên môn hóa theo lớp (NMI) hay vẫn dồn về
   một đến hai expert như ViHSD/ViANLI. Một seed nên chỉ là tín hiệu.
4. Lane `configs/groups/d037`: a0/a1 MNLI ReLU (run-520..523), b0 projection phạm vi moe (run-530..536),
   b1 phạm vi router (run-540..546).
   Validation macro F1 để chọn; test chạy sau mỗi run chỉ để báo cáo.

Kiểm chứng cài đặt (2026-12-08, CPU, encoder nhỏ): 7 test mới (không tham số mới khi tắt, khởi tạo giống hệt,
phương trình hai phạm vi, dropout chỉ khi train, ReLU + projection có gradient, nhóm LR head, config/lane),
toàn bộ 99 test qua. Chưa smoke GPU.

## D035 — kết quả (2026-12-08)

27/27 run completed, cùng commit `27a8ce9` (chi tiết RESULTS mục 10). Áp quy tắc chọn biến thể ReLU đã đề xuất:
mọi biến thể đều có ít nhất một expert tải dưới 1% trên ít nhất một dataset, trừ ViHSD 0.5-b (run-461) và
ViANLI 0.75-b (run-474); không biến thể nào qua quy tắc trên cả hai dataset ở cùng mức độ thưa. Quy tắc vì vậy
không chọn được biến thể nào; chưa tạo đợt seed ReLU. Router ReLU trong MoE head có xu hướng dồn về một đến hai
expert (độ thưa 0.5: L1 không hoạt động, hai expert cố định; 0.75: một expert, đôi khi 100%). Top-1 Switch ngang
top-2 ở full FT, thấp hơn ở frozen, cao hơn ở stage 2 của two-stage khi đã dồn về một expert. Hướng tiếp theo
(đợt seed ReLU/top-1 nào, nếu có) chờ người dùng và GVHD quyết định.

## D035 — 2026-12-08: router top-1 kiểu Switch và router ReLU trên MoE head

Người dùng duyệt ngày 2026-12-08, theo góp ý GVHD ngày 2026-12-07: cần kết quả top-1 và chạy thêm router ReLU;
sau đó, nếu đủ thời gian, chạy 14 seed khác theo thứ tự ViHSD, SST-2, MNLI, ANLI, ViANLI (đợt seed thuộc D036).

Bối cảnh từ D034: router top-2 hiện hành gần như không phân biệt expert (entropy routing trung bình 1.374 trên
ViHSD, 1.365 trên ViANLI; mức tối đa ln 4 = 1.386; tải mỗi expert 18–30%). Top-1 hiện hành chuẩn hóa lại
weight trong tập được chọn nên weight luôn bằng 1: task loss không truyền gradient tới router, router chỉ học
từ balance loss. Chạy top-1 nguyên trạng không phải phép so độ thưa, nên phải đổi gating trước khi chạy.

Quyết định:
1. Top-1 dùng gating kiểu Switch: weight = xác suất softmax của expert được chọn, không chuẩn hóa lại
   (`head.router.normalize_weights: false`; mặc định `true` giữ nguyên hành vi D034). Giữ balance loss coef 0.1
   như exp-082/084 để chỉ đổi một yếu tố so với top-2.
2. Router ReLU điều chỉnh từ ReMoE (Wang và cộng sự, ICLR 2025, arXiv 2412.14711): gate = ReLU(W·h), không
   softmax, không chuẩn hóa; số expert active thay đổi theo mẫu. Regularizer là L1 có cân bằng tải
   (L = mean_b Σ_e f_e · g_{b,e}, f_e = E/(k·B) · số mẫu trong batch bật expert e, f_e không nhận gradient, k = E·(1 − độ thưa
   mục tiêu)) với λ thích nghi: λ ← λ · α^{sign(độ thưa mục tiêu − độ thưa batch)}, α = 1.2, λ₀ = 1e-8 theo paper.
   Biến thể ReLU không dùng balance loss cũ (`routing.balance_loss_coef` phải bằng 0, kiểm tra khi load config).
3. Hai mức độ thưa mục tiêu: 0.5 (trung bình khoảng 2 expert, ghép với top-2) và 0.75 (khoảng 1 expert, ghép với top-1).
4. Engine giữ và cập nhật λ (theo D008: trainer sở hữu hệ số). Head trả L1 chưa nhân hệ số và độ thưa của
   batch trong `aux`. λ chỉ cập nhật sau bước optimizer thực sự (bỏ qua bước fp16 bị skip). Log theo epoch:
   λ, độ thưa train, số expert active trung bình, tỉ lệ mẫu 0 expert.
5. Mẫu có 0 expert active: đo trước ở screening seed 42. Nếu tỉ lệ trên validation tại best checkpoint vượt 1%
   ở bất kỳ ô nào, bật fallback cho riêng các mẫu đó: dùng expert có logit router lớn nhất với weight hằng 1
   (các mẫu này không gửi gradient tới router; báo cáo tỉ lệ). Không bật residual vì sẽ đổi thêm một yếu tố
   so với top-2. Ghi kết quả đo và lựa chọn fallback vào D035 trước đợt seed.
6. Chuẩn hóa hợp đồng `aux` cho mọi router: thêm `gates` [B, E] (weight thực dùng, 0 với expert không bật)
   và `active_mask` [B, E]. TopK giữ `probabilities`, `top_indices`, `routing_weights` để code và artifact cũ
   còn đọc được. Diagnostics và `scripts/analyze_routing.py` tính tải, số expert active, tỉ lệ 0 expert,
   entropy (trên gate đã chuẩn hóa) và tham số active trung bình từ hai trường mới; "expert chính" là
   argmax gate, mẫu 0 expert tách nhóm riêng.
7. Báo cáo compute bằng số expert active thực đo trên validation/test, không bằng k danh nghĩa.
8. Cách gọi trong báo cáo: "router ReLU (điều chỉnh từ ReMoE)", không gọi là ReMoE và không so số liệu hay
   mượn kết luận của paper (thiết lập gốc là FFN trong Transformer, routing theo token, pretrain từ đầu).
   Bảng khác biệt đặt ở chương phương pháp. Nếu dùng fallback thì không nói "khả vi hoàn toàn".

Ràng buộc cài đặt: mặc định mọi key mới giữ nguyên hành vi hiện tại, nên config D034 (exp-053/082/050/084)
phải cho cùng forward/loss; có test hồi quy cho điều này. Thêm test: gradient tới router khác 0 với top-1
Switch và bằng 0 với top-1 chuẩn hóa; ReLU gate, `active_mask`, L1 có cân bằng tải; controller λ tăng/giảm
đúng chiều và không cập nhật ở bước bị skip; diagnostics với số expert thay đổi và mẫu 0 expert.

Thí nghiệm (cơ sở exp-082 ViHSD, exp-084 ViANLI; giữ PhoBERT-base, E=4, H=512, GELU, masked mean, LR 2e-5,
7 epoch, head/router 1e-4 / 3e-5):
- Screening seed 42 cho router ReLU: 2 dataset × 2 mức độ thưa = 4 run. Kiểm tra độ thưa hội tụ, quỹ đạo λ,
  tỉ lệ 0 expert, expert chết. Chỉ được chỉnh α/λ₀ trên validation ở bước này nếu độ thưa không hội tụ, rồi khóa.
- Đợt seed 42–51 ghép cặp với D034: top-1 Switch, ReLU 0.5, ReLU 0.75 trên cả hai dataset (60 run, khoảng
  10 giờ GPU). Seed 42 của screening được chạy lại trên commit khóa. Phân tích như D034: mean ± SD, CI 95%
  hiệu số ghép cặp với top-2 (D034), TOST ±1 điểm; test chỉ báo cáo.
Experiment/run ID cấp khi tạo config sau khi cài đặt xong và test qua.

Ghi chú cài đặt (2026-12-08): đã cài đặt theo D035, mặc định giữ nguyên hành vi cũ (head top-k mới
khớp tuyệt đối với code trước D035 về logits, balance loss và gradient trên 45 cấu hình kiểm tra);
toàn bộ test qua. Thêm tùy chọn `routing.relu_l1.lambda_max` (mặc định không chặn, đúng paper).
Mô phỏng nhỏ trên dữ liệu tổng hợp (head đơn, 2000 bước, batch 32, router LR = 0.3 × head LR; chỉ
là tín hiệu, không phải bằng chứng trên PhoBERT) cho thấy:
- Độ thưa 0.5: hội tụ được với tham số paper vì router ReLU khởi tạo đã có độ thưa khoảng 0.5; λ
  dao động rất rộng (có lúc lên 1e4) trước khi giảm.
- Độ thưa 0.75 với tham số paper: λ tăng tới khoảng 1e38 trước khi độ thưa kịp phản ứng (Adam giới
  hạn bước cập nhật router theo LR), 2/3 seed sụp hoàn toàn (mọi expert chết). Chặn λ ≤ 1 tránh sụp
  nhưng chỉ đạt độ thưa 0.55–0.58; router LR bằng head LR đạt 0.68–0.71.
- Tỉ lệ example 0 expert 4–12% ở mọi biến thể không sụp, cao hơn ngưỡng 1% của quyết định 5.
Cần quyết định trước screening: có thêm biến thể chặn λ (và/hoặc router LR riêng) vào screening
hay không, và có bật fallback ngay từ screening không.

Screening đã chốt (người dùng duyệt 2026-12-08, sau ghi chú cài đặt): thêm biến thể chặn λ và router LR
riêng, bật fallback argmax ngay từ screening. Seed 42, cơ sở exp-082 (ViHSD) và exp-084 (ViANLI), mỗi
mức độ thưa {0.5, 0.75} ba biến thể: (a) đúng paper α 1.2, λ₀ 1e-8, không chặn, router LR 3e-5;
(b) chặn λ ≤ 1, router LR 3e-5; (c) chặn λ ≤ 1, router LR 1e-4 (bằng LR head). ViHSD exp-113..118,
ViANLI exp-119..124 (thứ tự 0.5 a/b/c rồi 0.75 a/b/c). Lane `configs/groups/d035/a0.yaml` (độ thưa 0.5,
run-460..465) và `a1.yaml` (0.75, run-470..475), một tài khoản, khoảng 60 phút mỗi lane. Quy tắc chọn
biến thể cho đợt seed (đề xuất, chờ người dùng duyệt trước khi xem kết quả), áp cho từng mức độ thưa và chung cho hai dataset: loại biến thể có expert chết
(tải < 1% trên validation) hoặc độ thưa validation lệch mục tiêu quá 0.1; trong số còn lại chọn theo
validation macro F1 trung bình hai dataset; chênh dưới 0.005 thì ưu tiên biến thể gần paper hơn (a, rồi b).
Báo cáo cả tỉ lệ fallback. Test chỉ báo cáo.

Top-1 Switch một seed trên mọi dataset và cách huấn luyện (người dùng duyệt 2026-12-08; thay phần top-1
của đợt seed 42–51 bằng một seed cho mọi ô, đợt nhiều seed của top-1 quyết định sau): seed 42, mỗi ô
(dataset × frozen / two-stage / full FT) lấy cấu hình top-2 tốt nhất theo validation seed 42 của ô đó và chỉ
đổi router sang top-1 với `normalize_weights: false`, giữ nguyên balance loss coef của tham chiếu (0.1 ở
ViHSD frozen và full FT, ViANLI full FT, SST-2 full FT; 0 ở các ô còn lại, nơi router không có lực cân bằng
và có thể dồn về một expert). Tham chiếu → top-1: ViHSD frozen exp-078 → exp-125, two-stage exp-054/055 →
exp-126/127, full FT exp-082 → exp-128; ViANLI frozen và stage 1 exp-051 → exp-129, stage 2 exp-052 →
exp-130, full FT exp-084 → exp-131; SST-2 frozen exp-067 → exp-132, two-stage exp-060/061 → exp-133/134,
full FT exp-096 → exp-135; MNLI frozen exp-065 → exp-136, full FT exp-059 → exp-137; ANLI frozen exp-066 →
exp-138, full FT exp-045 → exp-139 (MNLI/ANLI chưa có two-stage). Stage 2 khởi tạo từ stage 1 top-1
(init_from). Lane `configs/groups/d035_top1/{b0,b1,c0,c1}.yaml`, run-480..483, 490..492, 500..502,
510..514, tài khoản B và C, khoảng 2 giờ 35 phút đến 2 giờ 50 phút mỗi lane. So sánh với run top-2 seed 42
tương ứng chỉ là screening một seed, không kết luận ý nghĩa thống kê.

Còn chờ GVHD (thuộc D036): "14 seed khác" là tổng 15 seed hay thêm 14 seed; đợt mở rộng dùng MoE nào.

## D034 — kết quả (2026-12-07)

40/40 run completed, cùng commit `3b2c92b`, mỗi experiment một `config_fingerprint`; `working_tree_dirty`
bật ở mọi run (D034 cho phép do tracker CSV; manifest không ghi tên file nên không xác minh tuyệt đối).
Tracker đã gộp từ ba lane. 10 seed (42–51), hiệu số MoE − head gốc ghép cặp theo seed, đơn vị điểm macro F1:

| Dataset | Split | Head gốc | MoE top-2 | Hiệu số | CI 95% | TOST ±1 | MoE thắng |
|---|---|---|---|---|---|---|---|
| ViHSD | val | 0.6862 ± 0.0081 | 0.6846 ± 0.0049 | −0.16 | [−0.82, +0.51] | tương đương | 5/10 |
| ViHSD | test | 0.6538 ± 0.0039 | 0.6511 ± 0.0076 | −0.27 | [−0.67, +0.14] | tương đương | 3/10 |
| ViANLI | val | 0.4515 ± 0.0047 | 0.4457 ± 0.0048 | −0.58 | [−1.05, −0.12] | tương đương | 1/10 |
| ViANLI | test | 0.4444 ± 0.0064 | 0.4367 ± 0.0118 | −0.77 | [−1.77, +0.24] | chưa kết luận | 3/10 |

ViHSD: MoE ngang head gốc; mức +1.0 của một seed (run-281) không còn. ViANLI: MoE kém nhẹ và nhất quán
trên validation, vẫn trong ±1 điểm. Routing gần đều (xem D035). Seed 42 chạy lại khác run cũ
(ViHSD head gốc 0.6759 so với run-173 0.6803) do nhiễu GPU không deterministic.

## D034 — 2026-12-07: khóa cấu hình full FT cho đợt nhiều seed

Áp quy tắc D033 lên kết quả quét (seed 42, validation macro F1; run-340..354 cùng commit `eab86bdb`):

| Dataset | Head | 1e-5 / 7 ep | 2e-5 / 7 ep (mặc định) | 3e-5 / 7 ep | 2e-5 / 10 ep | Chọn |
|---|---|---|---|---|---|---|
| ViHSD | head gốc | 0.6794 | 0.6803 (run-173) | 0.6743 | 0.6837 | mặc định (kém tốt nhất 0.0034) |
| ViHSD | MoE | 0.6744 | 0.6902 (run-281) | 0.6885 | 0.6937 | mặc định (kém tốt nhất 0.0035) |
| ViANLI | head gốc | 0.4565 | 0.4556 (run-170) | 0.4440 | – | mặc định (kém tốt nhất 0.0009) |
| ViANLI | MoE | 0.4444 | 0.4525 (run-291) | 0.4542 | – | mặc định (kém tốt nhất 0.0017) |

Cả bốn cặp giữ LR 2e-5, 7 epoch. Khoảng dao động trong lưới chỉ 1.0–1.9 điểm, và hiệu số MoE − head gốc
giữ nguyên khi lấy cấu hình tốt nhất của mỗi head (ViHSD +1.0, ViANLI −0.2), nên full FT không nhạy với
các tham số này. 10 epoch không cần: head gốc đi ngang 0.675–0.684 từ epoch 5, MoE đạt đỉnh ở epoch 3.

Cấu hình khóa: ViHSD head gốc exp-053, MoE exp-082; ViANLI head gốc exp-050, MoE exp-084 (PhoBERT-base,
batch 32, fp16, warmup 6% tuyến tính, MoE E=4 top-2 H=512 mean, head/router 1e-4 / 3e-5, coef 0.1).

Đợt seed: seed 42–51, mỗi seed chạy cặp head gốc + MoE trên cả hai dataset, 40 run, kể cả chạy lại seed
42. Lane `configs/groups/d034/{a0,a1,b0,b1,c0,c1}.yaml`, run-400..457, ba tài khoản. Mọi run của đợt
phải cùng `git_commit`; `working_tree_dirty` chỉ được phép do tracker CSV được ghi trong lúc chạy.
Không sửa `src/`, `train.py`, `scripts/`, dữ liệu và bốn config trên cho tới khi đợt xong. Phân tích:
mean ± SD, CI 95% hiệu số ghép cặp theo seed (paired t), TOST ±1 điểm macro F1 trên validation; test
báo cáo cùng cách. Số seed chốt trước khi chạy; nếu GVHD yêu cầu ít seed hơn thì dùng seed 42–46 cho
mọi ô, không chọn seed theo kết quả. Nhóm `configs/groups/p2_capacity` (run-360..365) độc lập với đợt này.

## D033 — 2026-12-07: quét cấu hình full FT và quy tắc khóa trước đợt nhiều seed

Người dùng duyệt ngày 2026-12-07. Claim chính (head gốc full FT ngang MoE full FT trên ViHSD/ViANLI)
cần đợt nhiều seed; để đợt đó không phải chạy lại, cấu hình được quét rồi khóa trước.

Lưới quét (seed 42, cùng lưới cho hai head):
- ViHSD: LR encoder {1e-5, 2e-5, 3e-5} với 7 epoch, và LR 2e-5 với 10 epoch (run-173/281 đạt best ở
  epoch 7 và 6 trên 7).
- ViANLI: LR encoder {1e-5, 2e-5, 3e-5} với 7 epoch (best epoch đã sớm, không thêm epoch).
- Head gốc dùng một LR chung. MoE giữ head/router 1e-4 / 3e-5, coef 0.1, E=4, top-2, H=512, mean.
- Mức 2e-5 / 7 epoch đã có: run-173, run-170 (head gốc), run-281, run-291 (MoE). Run mới: exp-097..106,
  run-340..344 và run-350..354, lane `configs/groups/d033/{a0,a1}.yaml`, một tài khoản.

Quy tắc chọn và khóa:
1. Với mỗi cặp (dataset, head), chọn cấu hình có validation macro F1 cao nhất. Nếu cấu hình
   2e-5 / 7 epoch kém cấu hình tốt nhất không quá 0.005, giữ 2e-5 / 7 epoch để tránh chọn theo nhiễu
   của một seed. Test chỉ báo cáo, không dùng để chọn.
2. Ghi cấu hình đã chọn và một commit sạch vào quyết định khóa (D034) trước khi chạy đợt seed;
   không sửa `src/`, `train.py`, dữ liệu hay config của cấu hình đã khóa cho tới khi đợt seed xong.
3. Đợt seed dự kiến: 10 seed (42–51), chạy lại cả seed 42 trên commit đã khóa; báo cáo mean ± SD,
   CI 95% của hiệu số ghép cặp theo seed và TOST với ngưỡng ±1 điểm macro F1. Số seed chốt trước
   khi chạy, không tăng theo kết quả. Chờ GVHD góp ý số seed.
4. Không buộc chạy lại đợt seed khi thêm thí nghiệm khác (ablation thiết kế MoE, C1 full FT, Dense
   two-stage, đo latency/bộ nhớ trên checkpoint đã lưu); buộc chạy lại khi đổi recipe hoặc code
   huấn luyện của cấu hình đã khóa.

## D032 — 2026-12-05: MoE full FT có balance loss trên tập tiếng Anh

Người dùng duyệt ngày 2026-12-05 sau khi tổng hợp D028–D031. Mọi run MoE tiếng Anh có coef 0 nên
router dồn về 2 expert (D030), làm claim "MoE ngang dense" trên tiếng Anh yếu hơn tiếng Việt; SST-2
chưa có MoE full FT một giai đoạn. Bổ sung 3 run, mỗi run chỉ đổi một yếu tố so với cấu hình tốt
nhất hiện có: MNLI exp-094 = exp-059 + coef 0.1; ANLI exp-095 = exp-045 + coef 0.1; SST-2 exp-096 =
head exp-048, recipe full FT exp-047 (3 epoch, LR 2e-5), LR head/router 1e-4 / 3e-5, coef 0.1.
Không chạy balance loss cho frozen/two-stage MNLI/ANLI và không quét LR thêm. Seed 42; chọn bằng
validation, test chỉ báo cáo. Lane `configs/groups/d032/{a0,a1}.yaml`, run-320, 330, 331, một tài
khoản. Đề xuất early stopping (PLAN dưới D030) vẫn chưa duyệt, sẽ nhận mã sau nếu được duyệt.

## D031 — 2026-12-04: bổ sung ô đối chứng để so sánh kiến trúc công bằng (P1)

Người dùng duyệt ngày 2026-12-04 sau khi tổng hợp D028–D030 (seed 42) cho GVHD. Ma trận
hiện có lẫn ba yếu tố với kiến trúc head: (1) chế độ train — dense chỉ có full FT, MoE có
frozen/two-stage; (2) dữ liệu nhỏ chưa có MoE full FT một giai đoạn; (3) ViANLI MoE mới có
một cấu hình (coef 0, stage 2 best ở epoch 1/7). P1 bổ sung ba nhóm, mỗi nhóm một tài khoản Kaggle:

1. Head gốc frozen (thực hiện D016 trên recipe D028): ViHSD exp-076/077, ViANLI exp-079/080,
   LR head {1e-4, 1e-3}, 50 epoch. Thêm exp-078 (ViHSD MoE frozen coef 0.1, LR 1e-3 / 3e-4) để hai
   head frozen trên ViHSD có cùng tập LR; ViANLI MoE frozen {1e-4, 1e-3} đến từ stage 1 ở nhóm 3.
   Thêm control một expert C1 (E=1, top-1, H=512, masked mean, coef 0) frozen cùng hai LR:
   ViHSD exp-090/091, ViANLI exp-092/093. Head gốc lấy biểu diễn <s> còn MoE dùng masked mean;
   screening cũ (exp-021 CLS 0.5652 → exp-034 mean 0.5871, ViHSD frozen, seed 42) cho thấy pooling
   có thể đổi khoảng 2 điểm khi encoder frozen, ngang chênh lệch giữa các head. C1 tách hai hiệu ứng:
   head gốc → C1 là pooling + MLP, C1 → MoE là routing nhiều expert.
2. MoE full FT một giai đoạn, coef 0.1: ViHSD exp-081/082, ViANLI exp-083/084; LR head/router
   {2e-5 chung với encoder, 1e-4 / 3e-5} như MNLI exp-059/042; recipe full FT như exp-050/053.
3. ViANLI two-stage coef 0.1: stage 1 exp-085 (LR 1e-4 / 3e-5) → stage 2 exp-086 (recipe exp-052)
   và exp-087 (LR 1e-5 chung); stage 1 exp-088 (LR 1e-3 / 3e-4) → stage 2 exp-089.

Giữ PhoBERT-base, dữ liệu, kiến trúc head (E=4, top-2, H=512, masked mean), seed 42. Chọn bằng
validation macro F1. Theo yêu cầu người dùng (tiết kiệm thời gian), test vẫn chạy sau mỗi run như
D028–D030 nhưng chỉ để báo cáo kèm gap, không dùng chọn cấu hình hay finalist. Full FT không thêm
control pooling vì encoder được cập nhật; xét ở P2 bằng C1 full FT. Lane
`configs/groups/d031/{a0,a1,b0,b1,c0,c1}.yaml`, run-260..311.
P2 (Dense-2stage, head FFN cùng dung lượng, sweep LR head gốc) và đề xuất early stopping
(ghi ở PLAN dưới D030) chưa thuộc D031.

## D030 — 2026-12-04: frozen kéo dài epoch và ablation balance loss

Người dùng duyệt ngày 2026-12-04 sau khi phân tích D029 (seed 42). Hai câu hỏi:
1. Frozen bị giới hạn bởi ngân sách epoch đến mức nào? Ở LR head 1e-3 / router 3e-4, best
   epoch là epoch cuối trên MNLI (5/5) và SST-2 (20/20); ANLI frozen D028 (1e-4, 10 epoch)
   cũng dừng ở epoch cuối. Thêm exp-065 (MNLI, 12 epoch), exp-066 (ANLI, LR 1e-3 / 3e-4,
   15 epoch) và exp-067 (SST-2, 50 epoch). Lịch LR giãn theo epoch nên đây là run mới.
2. Routing sụp về hai expert (0 và 3) có phải cái giá phải trả không? Balance loss thô khoảng
   1.55 (tối thiểu 1 khi cân bằng) so với CE khoảng 0.2–0.4, nên coef 0.01 gần như không tác
   động; thử coef {0.1, 0.5} trên two-stage SST-2 (từ exp-060, stage 2 theo exp-061) và
   ViHSD (từ exp-054, stage 2 theo exp-055), coef áp cho cả hai stage: exp-068..075.
   Screening D023 (ViHSD frozen, coef 0/0.01/0.1) mới có một regime và chưa đối chiếu tải expert.

Giữ dữ liệu, backbone, kiến trúc head, pooling, dropout, seed 42; chọn bằng validation macro F1,
test chỉ báo cáo kèm gap. Lane `configs/groups/d030/{a0,a1,b0,b1}.yaml`, run-220..253.
Early stopping (đề xuất chờ GVHD) chuyển sang D031 nếu được duyệt.

## D029 — 2026-12-03: sweep LR head theo dataset, đối xứng giữa hai head

Người dùng duyệt ngày 2026-12-03. Config MoE head của D028 (LR head 1e-4, router 3e-5,
epoch frozen) lấy từ anchor ViHSD exp-035, không tune trên MNLI/SST-2/ANLI; recipe
full FT (LR encoder 2e-5, batch 32, 3 epoch, warmup 6%) là recipe chuẩn RoBERTa/GLUE.
Kết quả D028 seed 42 cho thấy hai điểm cần kiểm tra: MNLI frozen có train accuracy 0.569
xấp xỉ validation và vẫn tăng khi LR về 0, nên chưa tách được giới hạn do feature hay do
LR; và hai head đang khác LR head (head gốc 2e-5, MoE 1e-4).

Sweep nhỏ trên MNLI và SST-2, chọn bằng validation macro F1, budget đối xứng:
- MoE frozen: LR head {1e-4 (D028), 3e-4, 1e-3}, router = 0.3 × head
  (MNLI exp-043/056/057; SST-2 exp-048/060/062).
- SST-2 hai giai đoạn: stage 2 giữ recipe exp-049, khởi tạo từ stage 1 tương ứng (exp-061, exp-063).
- Full FT: LR head {bằng encoder 2e-5, 1e-4} cho cả hai head
  (MNLI head gốc exp-041/058, MoE exp-059/042; SST-2 head gốc exp-047/064).
- Không đổi dữ liệu, backbone, kiến trúc head, pooling, dropout, số epoch, seed 42.
- Lane `configs/groups/d029/{a0,a1,b0,b1}.yaml`, run-180..214; `run_lanes.py --group-set d029`.
- Run D028 giữ nguyên làm điểm "config ViHSD áp nguyên". Seed bổ sung chạy cho config
  được chọn sau sweep. Kết quả sweep quyết định LR cho ANLI trước khi chạy; nếu ANLI đã
  chạy theo D028 thì ghi rõ config nào được dùng. Test vẫn chỉ báo cáo kèm gap, không dùng chọn.

## D028 — 2026-12-03: so sánh head gốc và MoE head theo use case (hướng của GVHD)

Theo hướng giảng viên hướng dẫn, người dùng xác nhận ngày 2026-12-03: đóng góp là so
sánh head gốc (head phân lớp chuẩn của HF, dense–tanh–dropout–linear, gọi là "linear
head" trong mô tả của thầy) với MoE head **E=4, top-2** trên cùng pretrained encoder và
cùng dữ liệu, theo hai trục: kích thước (lớn: MNLI, ANLI; nhỏ: ViHSD, ViANLI, SST-2) và
độ khó (SST-2 dễ, ANLI khó). Thay phạm vi chỉ PhoBERT/ViANLI/ViHSD của D013; cấu hình và
metric cũ giữ nguyên.

- Backbone: `FacebookAI/roberta-base` rev `e2da8e2f…` cho dữ liệu tiếng Anh, PhoBERT-base
  cho tiếng Việt. So sánh head luôn trong cùng dataset/backbone; không so tuyệt đối qua backbone.
- Chế độ train: dữ liệu lớn chạy head gốc full FT, MoE full FT, MoE frozen + train head;
  dữ liệu nhỏ chạy head gốc full FT, MoE frozen rồi full FT từ best checkpoint (2 giai đoạn).
- Split: test GLUE không có nhãn nên MNLI/SST-2 tách validation stratified từ train
  (10k/2k, seed 42), test = validation chính thức (MNLI matched; mismatched để kiểm tra
  OOD). ANLI gộp R1–R3. Provenance và content hash ở `data/manifests/{mnli,anli,sst2}.yaml`.
- Recipe chung D028: batch 32, fp16 (CUDA), linear warmup 6% rồi decay, dynamic padding,
  CE, encoder/head gốc LR 2e-5. MoE: masked mean, H=512, coef=0, head LR 1e-4,
  router LR 3e-5 (anchor ViHSD exp-035); stage 2 head/router LR 3e-5 (hướng exp-039).
  Head gốc dùng LR đồng nhất như recipe chuẩn để so được với benchmark công bố; đây là
  khác biệt tuning cần nêu khi diễn giải.
- ViHSD/ViANLI chạy lại theo recipe D028 (exp-050..055); so với exp-010/011/035/038
  (batch 16, fp32, LR cố định) là bằng chứng về ảnh hưởng batch/recipe như thầy đề nghị.
- Test được đánh giá ngay sau mỗi full run để đo chênh lệch val–test theo yêu cầu của thầy.
  Đây là ngoại lệ có chủ đích so với quy tắc chỉ mở test sau khi khóa finalist: test
  chỉ để báo cáo, không dùng chọn cấu hình, checkpoint hay seed. Giả thuyết "MoE ít lệch
  val–test hơn" chưa có bằng chứng (ViHSD seed 42 không ủng hộ) và có thể ra kết quả âm.
- Hạn báo cáo 2026-12-17: seed 42 cho mọi cấu hình; thêm seed cho dataset nhỏ nếu còn
  GPU. Báo cáo là screening, nêu rõ n; không kết luận ý nghĩa thống kê.
- Triển khai: engine thêm `training.mixed_precision`, `lr_scheduler`, `warmup_ratio`,
  loader thêm `dataset.dynamic_padding`; mặc định giữ hành vi lịch sử. Group runner thêm
  `name`/`init_from`, `evaluate_test`, `--continue-on-error`. 8 lane
  (`configs/groups/d028/`, 4 tài khoản Kaggle × 2 GPU) có dải run ID riêng run-100..179;
  tracker đăng ký planned run-100..175. Chưa chạy GPU; smoke CPU lane b1 đạt.

## D027 — 2026-12-02: giảm encoder LR khi fine-tune toàn mô hình

Thêm ViHSD exp-040 kế thừa exp-039 và chỉ giảm `training.learning_rate` (encoder)
từ 1e-5 xuống 3e-6. Giữ head/router LR=3e-5, khởi tạo từ cùng best checkpoint
exp-035, encoder mở, CE, mean pooling, coef=0, seed42, batch16 và 7 epoch. Đây là
bước tiếp theo trong chuỗi kiểm tra overfit của exp-038; so với exp-039, chỉ đổi
encoder LR. Chọn best bằng validation macro F1, không dùng test. Chưa cấp run ID
hoặc chạy; đối chiếu checkpoint, W&B/storage và exp-039 trước khi launch.

## D026 — 2026-12-02: giảm head LR khi fine-tune tiếp từ exp-035

Thêm exp-039 kế thừa exp-038 và chỉ giảm `training.head_learning_rate` từ 1e-4
xuống 3e-5. Giữ encoder LR=1e-5, router LR=3e-5, checkpoint khởi tạo exp-035,
CE, mean pooling, coef=0, seed42, batch16 và 7 epoch. Lý do: exp-038 đạt best
validation macro F1=0.65374 ở epoch6 nhưng train macro F1 đã là 0.92365; epoch7
train macro F1 tăng lên 0.93814 trong khi validation giảm còn 0.63841. Đây là dấu
hiệu overfit; giảm riêng head LR để kiểm tra cập nhật experts/classifier có quá mạnh
hay không. Kết quả exp-038 cao hơn checkpoint exp-035 (0.61804) nhưng thấp hơn các
full-finetuning runs exp-011/015/016/017 hiện có.

Dùng cùng `training.initial_checkpoint` như exp-038; artifact local ghép run-059 với
exp-035, nhưng trước launch cần xác nhận `experiment_id` bên trong đúng checkpoint
được mount do từng có cảnh báo nhãn thư mục exp-035/036 bị đảo. Optimizer tạo mới.
Chọn checkpoint bằng validation macro F1, chưa dùng test. Chưa cấp run ID hoặc chạy
exp-039; đối chiếu W&B/storage trước khi launch.

## D025 — 2026-12-01: fine-tune toàn mô hình từ best checkpoint exp-035

Chuẩn bị ViHSD exp-038 kế thừa exp-035, nạp toàn bộ state dict từ best checkpoint
đã lưu rồi tiếp tục train cả PhoBERT encoder, router và experts/classifier. Mở
`model.freeze_backbone=false`; dùng encoder LR=1e-5, giữ head LR=1e-4 và router
LR=3e-5, CE không trọng số, masked mean, coef=0, seed42, batch16 và 7 epoch.
Checkpoint path để trống và truyền qua CLI khi chạy. Optimizer mới được tạo sau khi
nạp weights; optimizer/scheduler state của run exp-035 không được tiếp tục.

Đây là giai đoạn fine-tuning mới, không gộp metric với exp-035 hay sửa checkpoint
gốc. Chọn checkpoint bằng validation macro F1; test chỉ sau khi khóa finalist.
Chưa xác minh checkpoint path/nội dung, đối chiếu W&B/storage, cấp run ID, cập nhật
tracker, chạy smoke hoặc launch GPU.

## D024 — 2026-12-01: top-k=4 control sau balance-loss screening trên ViHSD

Thêm exp-037 kế thừa exp-035 và chỉ đổi `model.head.router.top_k` từ 2 thành 4.
Với bốn expert, đây là dense learned mixture: mọi expert chạy cho mỗi example, còn
router vẫn sinh softmax weights học được. Giữ coef=0, frozen PhoBERT-base, masked
mean, CE không trọng số, E=4/H=512, head LR=1e-4, router LR=3e-5, batch16,
seed42 và budget50 epoch.

Artifact của balance-loss screening xác nhận exp-035 (coef=0) có macro F1 cao nhất
ở seed42, nên được dùng làm anchor theo selection metric đã công bố. Tuy nhiên hai
thư mục artifact tải về exp-035/036 bị đảo tên: nhận diện theo `manifest.json` và
`resolved_config.yaml`, không theo tên thư mục. Exp-035 có routing lệch; điều này
là quan sát để kiểm tra đóng góp của sparsity, không phải lý do chọn coef khác hoặc
kết luận collapse luôn có hại. So exp-037 với exp-035 bằng best validation macro F1
và báo kèm accuracy/weighted/per-class F1, diagnostics routing và chi phí. Không
so compute như latency; scope chi phí engine khác inference benchmark. Chưa cấp run
ID, chạy GPU hoặc khóa finalist.

## D023 — 2026-12-01: ablation balance-loss sau screening router LR trên ViHSD

Thêm exp-035 và exp-036 kế thừa exp-032, chỉ đổi
`routing.balance_loss_coef` lần lượt thành 0.0 và 0.1 so với mốc 0.01 của
exp-032. Exp-032 là anchor phát triển tạm thời vì router LR=3e-5 có macro F1,
accuracy và weighted F1 tốt hơn trong screening seed42; chênh macro F1 với
exp-033 (3e-4) chỉ 0.011 điểm phần trăm, nên đây chưa là kết luận nhiều seed.

Giữ frozen PhoBERT-base, MoE E=4/k=2/H=512, masked mean, CE không trọng số,
head LR=1e-4, router LR=3e-5, batch16, seed42 và budget50 epoch. Khi coef=0,
router top-2 vẫn nhận task gradient qua trọng số mixture đã chọn; run này là
ablation bỏ auxiliary balance loss, không phải router bị tắt. Không đổi router,
pooling, loss hay LR đồng thời. Chọn bằng best validation macro F1, xem kèm
accuracy/weighted F1, per-class F1 và diagnostics tải/probability tại checkpoint
tốt nhất; không chọn chỉ vì histogram cân bằng hơn. Chưa cấp run ID, chạy GPU,
hoặc khóa finalist.

## D022 — 2026-11-30: chuyển exp-032/033 sang masked mean và CE

Theo yêu cầu người dùng, sửa hai config chuẩn bị exp-032/033 để kế thừa exp-034
thay exp-030; đây là thay thế thiết lập weighted CE/CLS dự kiến trong D019.
Giữ router LR lần lượt 3e-5/3e-4, head LR 1e-4 và toàn bộ thiết lập khác của
exp-034, gồm masked mean, CE không trọng số (class_weights=null), seed42 và50 epoch.
Mốc so router LR là exp-034, không phải exp-021/030 khác pooling hoặc objective.

Chưa thấy run/metric exp-032/033 trong artifact và tracker local lúc sửa; không
tái gán metric cũ. Chưa kiểm tra trạng thái W&B từ xa hoặc launch GPU. Mean pooling
là anchor phát triển tạm thời trong khi exp-034 đang chạy, chưa khóa finalist.

## D021 — 2026-11-30: masked mean pooling cho MoE CE trên ViHSD

Theo yêu cầu người dùng, thêm exp-034 kế thừa exp-021 và chỉ đổi pooling từ cls
sang mean. Giữ CE không class weights, frozen PhoBERT-base, head/router LR 1e-4,
E=4/k=2/H=512, coef=0.01, seed42, batch16, 50 epoch và best validation macro F1.
Đây là B1 trong roadmap D020; không kế thừa nhánh weighted CE exp-030/032/033.

HeadClassifier hiện tính tổng hidden nhân attention_mask chia số vị trí có mask,
denominator clamp_min(1). Padding không đóng góp; special tokens có mask=1 vẫn
được tính. Dùng nguyên implementation này, không đổi thành mean loại special tokens,
không đổi dropout hoặc gradient/freeze policy. Chưa chạy GPU/đăng ký run ID.

## D020 — 2026-11-30: roadmap thiết kế MoE ít tài nguyên trên ViHSD với CE

Theo yêu cầu người dùng sau thảo luận CE/weighted CE, lập roadmap phát triển CE
trong experiments/PLAN.md: pooling trước router LR/balance, sau đó k, controls và
xác nhận shared seeds. Mốc MoE exp-021 và original exp-029; giữ frozen pretrained
encoder và protocol50 epoch, không chọn bằng test. Nhánh loss exp-030/031 tách riêng;
exp-032/033 vẫn weighted CE, chưa đổi nội dung hoặc tái gán metric/ID.

Thứ tự mới ưu tiên representation trước tối ưu routing vì cả router và expert nhận
cùng pooled input; mean pooling là giả thuyết cần thử, chưa phải cải tiến đã chứng minh.
Controls C1/C2 phải cùng freeze/pooling/CE, không tái dùng controls full fine-tuning.
Core có8 run screening/control mới và8 run xác nhận development nếu đủ điều kiện
tái dùng mốc seed42; ablation/ghép/retune tính riêng. Không bắt buộc chạy đủ trần hoặc
phải có kết quả dương. Không thay kế hoạch final shared seeds/statistical protocol.
Đây là kế hoạch, chưa triển khai router mới, tạo config tiếp theo hay chạy GPU.

## D019 — 2026-11-30: chuẩn bị hai config router LR với weighted CE

Theo yêu cầu người dùng, thêm exp-032/033 kế thừa exp-030, chỉ đổi router LR
lần lượt 3e-5/3e-4 so với mốc 1e-4. Giữ head LR 1e-4, seed 42, weights TRAIN
theo D017, frozen encoder, CLS, E=4/k=2/H=512, balance coefficient 0.01 và budget
50 epoch, chọn best validation macro F1. Không đổi implementation hoặc thêm router.

Đây là chuẩn bị config với weighted CE, chưa chốt objective cho đợt router;
người dùng sẽ quyết định sau exp-031. Chưa chạy GPU, đăng ký run ID hay cập nhật CSV.
Nếu đổi loss trước khi chạy, cần mốc MoE cùng loss để so router LR; không sửa
exp-030 đã chạy. Config nghiên cứu đã chạy không đổi nội dung dưới cùng experiment ID.
Nếu chuyển về CE không trọng số, phải đặt cả loss_type=cross_entropy và
class_weights=null; implementation vẫn áp weights nếu chỉ đổi tên loss.

## D018 — 2026-11-30: original frozen với weighted CE làm đối chứng ViHSD

Theo yêu cầu người dùng, thêm exp-031 kế thừa exp-029 và chỉ đổi task loss/weights
giống MoE exp-030. Giữ original HF frozen, classifier LR 1e-3, seed 42, batch 16,
50 epoch, native pooling/dropout, balance coefficient 0 và diagnostics tại best
validation macro F1. Weights và provenance TRAIN theo D017; không thêm early stopping.
Implementation loss/model không đổi. Chưa chạy GPU hoặc đăng ký run ID.

So exp-031/029 để xem tác động objective trên original; so exp-031/030 để có mốc
hai head cùng weighted CE. LR kế thừa screening CE, chưa khẳng định LR tối ưu cho
weighted CE. Sau đối chiếu này có thể phát triển router bằng screening seed 42,
chốt objective và giữ head LR/budget cố định trong từng phép so sánh; mỗi lần chỉ
đổi một yếu tố, experiment ID mới. Không cần MoE phải thắng baseline mới được
khảo sát router, nhưng kết quả một seed chưa chứng minh cải thiện hoặc specialization.
Giữ baseline cùng objective và chỉ xác nhận nhiều seed cho ứng viên được giữ;
test vẫn chờ khóa finalist/protocol.

## D017 — 2026-11-29: screening weighted CE trên ViHSD frozen

Theo yêu cầu người dùng sau phân tích diagnostics exp-021, thêm exp-030 kế thừa
exp-021 và chỉ đổi task loss sang weighted_cross_entropy với class weights tĩnh.
Seed 42; giữ frozen pretrained PhoBERT, CLS, E=4/k=2/H=512, LR head/router 1e-4,
balance coefficient 0.01, batch 16, 50 epoch và chọn best validation macro F1;
không thêm early stopping. Implementation loss sẵn có, không đổi công thức router.

Weights tính ngày 2026-11-29 từ duy nhất cột label_id của TRAIN local tại
data/processed/vihsd_segmented/train: N=24048; CLEAN=19886, OFFENSIVE=1606,
HATE=2556; thứ tự nhãn [CLEAN, OFFENSIVE, HATE]. Dùng w_c=N/(3*n_c), lần lượt
[0.403097656643, 4.991282689913, 3.136150234742]. SHA256 file
train/data-00000-of-00001.arrow:
`b8ae67ba4735461b30767f5780ed451f922c493233a33ede03409521e86c6920`.
Checksum xác định file đã đếm, không xác minh lại provenance segmentation.
Trước full trên máy khác cần đối chiếu train counts/label order; weights không
tự tính lại khi dữ liệu thay đổi. Không dùng validation/test để tính weights.

Giả thuyết: điều chỉnh objective có thể giảm bỏ sót OFFENSIVE/HATE thành CLEAN;
chưa khẳng định nguyên nhân hoặc bảo đảm tăng macro F1. So exp-030 với exp-021
chỉ kiểm tra tác động weights trong MoE; nếu giữ ứng viên, cần original với cùng
weighted CE trước khi kết luận lợi ích MoE. Không so validation loss khác objective
để chọn ứng viên. Chưa chạy GPU, chưa cấp/đặt chỗ run ID hoặc cập nhật metric CSV.

## D016 — 2026-11-26: original frozen làm baseline cho MoE frozen

Theo yêu cầu người dùng, thêm exp-024/025/026 (ViANLI), exp-027/028/029 (ViHSD):
giữ native HF classifier PhoBERT, freeze encoder pretrained cùng revision như MoE.
Chỉ classifier học, router không tồn tại và balance coefficient bằng 0. Giữ dropout
encoder theo train/eval như MoE; không nạp encoder fine-tuned stage 0.

Screening LR classifier 1e-4/3e-4/1e-3, mỗi config seed 42, 50 epoch, batch 16,
CE, cùng data/max_length và checkpoint selection bằng validation macro F1 với đợt
MoE. Hai loại head chọn LR tốt riêng với cùng số lần thử; không ép LR tốt trùng nhau.
MoE exp-018..023 đang tìm LR chung cho head/router, chưa tìm hai LR độc lập.
Giữ nguyên native pooling/dropout/capacity của original, báo rõ khác biệt với MoE.

Đăng ký local planned run-052..057, chưa kiểm tra trùng W&B/storage từ xa. Không
chạy GPU hoặc thay metric cũ. Baseline full fine-tuning cũ chỉ là mốc hệ thống.

## D015 — 2026-11-26: ưu tiên tối ưu MoE head với encoder frozen

Theo yêu cầu người dùng sau stage 0–1: freeze encoder, tập trung train router,
experts và final classifier nhiều epoch để tối ưu validation macro F1. Thay thế
ưu tiên full fine-tuning cho đợt phát triển tiếp theo; không sửa config/metric cũ.
Encoder khởi đầu từ pretrained revision đã pin, không nạp encoder fine-tuned từ
stage 0. Chỉ weights bị freeze; dropout encoder theo train/eval hiện hành (D008),
không đổi công thức model hoặc cache representation trong tác vụ này.

Đợt đầu đăng ký exp-018/019/020 (ViANLI), exp-021/022/023 (ViHSD): kế thừa M0,
freeze_backbone=true, tối đa 50 epoch, seed 42, LR head/router cùng mức lần lượt
1e-4/3e-4/1e-3. Giữ E=4,k=2,H=512, CLS, CE, balance coefficient 0.01, batch 16,
data/revision và dropout cũ. Engine sẵn có đánh giá mỗi epoch, giữ và nạp lại
checkpoint validation macro F1 cao nhất; chưa có early stopping/scheduler.
Ba mức LR là screening, không phải khẳng định tối ưu hoặc bảo đảm F1 cải thiện.

Group dùng ID dự kiến local run-046..051, chưa đặt chỗ/đối chiếu W&B/storage từ xa.
Không ghi tracker hoặc chạy GPU trong tác vụ chuẩn bị. Sau LR screening mới khảo
sát riêng router LR, balance coefficient và top-k; không chọn bằng test. Muốn kết
luận lợi ích routing cần C1/C2 frozen cùng budget và xác nhận seed tương ứng.

## D014 — 2026-11-25: khởi tạo config PhoBERT giai đoạn 0–1

Theo yêu cầu người dùng, cụ thể hóa C1/C2/M0 trong PLAN thành exp-012/013/014 cho
ViANLI và exp-015/016/017 cho ViHSD. Giữ original exp-010/011, revision và budget
đã chọn; không thay toán học model/router/loss. Mỗi experiment mới kế thừa cùng dữ liệu
segmented và diagnostics validation của original. Không chạy nghiên cứu GPU ở bước này.

C1 dùng E=1,k=1,H=512, coef=0. C2 dùng cùng single-expert control với H=2051 để
khớp tổng head parameters M0 tại d=768, 3 nhãn. M0 E=4,k=2,H=512,GELU,dropout=0.1,
linear scoring/top-k, coef=0.01, CLS, không residual/shared expert. Tổng tham số head
C1=790788, C2=M0=3156231, gồm router còn đăng ký và classifier. Router E=1 không
học từ task loss; không khẳng định khớp active compute/runtime hoặc số tham số có gradient.

Thêm hai diagnostic original và tám group theo dataset/stage, IDs dự kiến run-020..039:
stage0 smoke, baseline [42,123,2026], stage1 smoke C1/C2/M0 và screening seed 42.
ID chỉ đối chiếu local, chưa kiểm tra/đặt chỗ W&B/storage từ xa; không cập nhật CSV hoặc
metric trong tác vụ setup. Trước launch phải đối chiếu ID, tái dùng baseline cũ chỉ khi
fingerprint/seed/provenance khớp. Seed development không thay thế tập seed cuối chưa khóa.

Giữ tên project người dùng đã sửa trong base config là cmoe_vianli/cmoe_vihsd.
Không di chuyển run W&B cũ. Đổi project logging không thay đổi phương pháp nghiên cứu.

Xem xét lỗi test notebook: bỏ assertion buộc có chữ `GitHub Actions` vì phụ thuộc câu
chữ markdown, giữ kiểm tra code notebook không tự chạy unittest; kiểm tra trực tiếp
workflow CI chạy suite với biến offline. Không sửa notebook chỉ để làm test đạt.

## D013 — 2026-11-24: cố định PhoBERT-base, tập trung thiết kế MoE classifier

Theo người dùng chốt, chọn `vinai/phobert-base` làm backbone cho cả ViANLI/ViHSD;
không chọn base-v2. Thay thế ưu tiên screening backbone của D010, giữ nguyên hồ sơ cũ.
Mục tiêu là so sánh các thiết kế classifier trên một dense encoder tiếng Việt cố định.
Không cần chứng minh backbone tốt nhất; không suy rộng hiệu quả qua backbone/ngôn ngữ.

Cơ sở: PhoBERT là encoder đơn ngữ có bằng chứng thực nghiệm trên nhiều tác vụ tiếng
Việt, gồm NLI; xem [paper](https://aclanthology.org/2020.findings-emnlp.92/).
Độ ổn định trong pipeline vẫn cần kiểm tra nhiều seed và chi phí thực đo.
Metadata công khai [HF API](https://huggingface.co/api/models/vinai/phobert-base)
được đối chiếu ngày 2026-11-24: revision `01daacda68afe13d83023d16ec647239e344a1e6`;
pin cùng revision cho tokenizer, không kế thừa tokenizer revision XLM-R.

Thêm exp-010 (ViANLI original) và exp-011 (ViHSD original), dữ liệu local segmented,
fine-tune encoder, budget khởi đầu 7 epoch/batch 16/lr 1e-5/seed 42, CE, validation
macro F1 chọn checkpoint. Dùng ID mới thay vì sửa exp-005 chưa pin revision. Chưa
chạy GPU, chưa đăng ký run ID trên W&B/storage, chưa khóa finalist hoặc seed cuối.

`experiments/PLAN.md` sở hữu bảng giai đoạn: baseline, reference MoE, số expert/routing/
balance loss, representation/expert/đường kết hợp, cơ chế mới tùy chọn, xác nhận/ablation.
Các cơ chế mới chỉ là đề xuất, chưa được factory hỗ trợ. Khi triển khai cần quyết định
toán học cụ thể và experiment ID mới; không dùng config giả với key chưa hỗ trợ.
So sánh capacity bằng single-expert/dense controls, không mặc định nhiều tham số là MoE tốt hơn.
Giữ nguyên công thức expert/router/loss trong tác vụ này.

Giới hạn dữ liệu segmented lịch sử theo `data/manifests/` vẫn còn: pin model hiện tại
không xác minh lại recipe segmentation hoặc revision nguồn của từng file local.
Phải kiểm tra truncation train/validation trước full, đặc biệt cặp câu ViANLI ở 256 token.

## D007 — 2026-11-21: ưu tiên MoE tại classifier/head

Theo người dùng đã thống nhất với giảng viên: dùng encoder dense, khảo sát head/router,
khởi đầu ViANLI và ViHSD; finalist và baseline đối chứng dự kiến 10–15 seed chung.
Bản ghi nguyên gốc và D001–D006: refactor@c04f25d05d8802c8a32d26eb1d6a6b53e2781adf.

## D008 — 2026-11-22: làm sạch repo theo scope mới

Người dùng chọn nhánh hiện hành sạch, không giữ tương thích checkpoint/config lịch sử;
bỏ hoàn toàn NLIMoE, Transformer-MoE và Hybrid. Lưu bổ sung hồ sơ chưa commit/chưa
được theo dõi vào nhánh refactor trước khi dọn; commit lưu cố định là c04f25d.

Original baseline dùng head chuẩn Hugging Face; bỏ baseline AutoModel + Linear cũ
khỏi pipeline mới. Đây là thay đổi mô hình đối chứng, cần run mới; không gán metric cũ.
MoE giữ expert/top-k, pooling, dropout, residual và loss thô hiện có trong bước tách code.
Không còn trả auxiliary đã nhân hệ số từ head; trainer sở hữu hệ số duy nhất.

Đợt triển khai gồm original và MoE; hoãn LSTM/BiLSTM và router mới. Hai notebook theo
môi trường dùng CLI chung. Runtime chuyển sang runs; dataset segmented chuyển sang
processed, đối chiếu checksum, gỡ theo dõi Git và giữ local. Không rewrite lịch sử Git.

## D009 — 2026-11-22: cấu hình mới là cấu hình screening

exp-003/004 là original/MoE ViANLI với XLM-R; exp-005/006 là original/MoE ViHSD với
PhoBERT. Seed mẫu 42; budget khởi đầu 7 epoch, batch 16, lr 1e-5, không phải finalist.
Hai head dùng cùng budget trong mỗi dataset. Chưa quyết định backbone/seed/protocol
xác nhận cuối và chưa có metric mới. Thay đổi config đã chạy cần ID mới.


## D010 — 2026-11-23: screening backbone đa ngôn ngữ trước nghiên cứu head

Theo trao đổi và yêu cầu setup của người dùng, ưu tiên XLM-R-base và
mDeBERTa-v3-base cho mục tiêu dài hạn khảo sát MoE head qua nhiều ngôn ngữ.
Bước hiện hành chỉ dùng original head trên ViANLI/ViHSD, seed 42, không mở rộng
ngôn ngữ và không tạo claim cải thiện MoE. PhoBERT/exp-005/006 vẫn giữ nguyên hồ sơ.

Tái dùng exp-003; thêm exp-007 (mDeBERTa/ViANLI), exp-008 (XLM-R/ViHSD) và
exp-009 (mDeBERTa/ViHSD). Pin revision model và tokenizer tương ứng để tránh vô tình
kế thừa revision XLM-R khi đổi backbone. ViHSD dùng text gốc từ Hub, không dùng
DatasetDict đã segment cho PhoBERT. Không thay đổi hai base config hay notebook
người dùng đang sửa. Các experiment kế thừa budget chung hiện tại, không phải finalist.

Bổ sung SentencePiece/Protobuf để đọc checkpoint tokenizer chỉ có spm.model. mDeBERTa
được nhận diện bởi AutoModelForSequenceClassification dưới model_type deberta-v2;
không cần thêm family hoặc thay contract model/trainer.

Nguồn metadata (đối chiếu 2026-11-23):
- [mDeBERTa model card](https://huggingface.co/microsoft/mdeberta-v3-base)
- [mDeBERTa revision metadata](https://huggingface.co/api/models/microsoft/mdeberta-v3-base)
- [ViHSD nguồn có kiểm soát truy cập](https://huggingface.co/datasets/uitnlp/vihsd)

Full run dùng run-003/007/008/009; diagnostic dùng run-010..013. Khóa ID trước
khi phân phối sang hai session Kaggle; chưa có metric mới hoặc full run được xác nhận.
One-seed screening không kết luận significance hoặc khả năng tổng quát đa ngôn ngữ.


## D011 — 2026-11-23: tạm ngừng cập nhật CSV, theo dõi bằng W&B

Theo chỉ đạo người dùng, không cập nhật tracker CSV trong repo/code ở workflow
hiện hành. Giữ CSV làm hồ sơ tĩnh; W&B và artifact local tiếp tục liên kết run ID.
Không xóa dữ liệu, CSV hoặc utility cũ.

Thêm logging.use_tracker=false mặc định. Train/group/evaluate không đọc/ghi CSV
hoặc tạo lock khi tắt. Train yêu cầu --run-id rõ ràng; group dùng ID entry. Hai process
có thể dùng chung checkout và cache, mỗi process một GPU, ID và thư mục artifact riêng.
Group runner vẫn tuần tự, không tự tạo process song song. Notebook bổ sung RUN_ID.

CSV chỉ bật lại khi chủ động đặt logging.use_tracker=true. Khi bật, cơ chế lock cũ
không chờ tranh chấp, nên không dùng cho hai writer đồng thời trong cùng checkout.
Đây là thay đổi vận hành/logging, không đổi kiến trúc, toán học hoặc protocol lựa chọn
checkpoint; không cần cấp lại experiment ID chỉ vì tắt CSV. Chưa kiểm chứng GPU.


## D012 — 2026-11-23: bật lại CSV và xác nhận hai GPU trong một checkout

Thay thế mặc định tạm tắt CSV ở D011 theo yêu cầu mới của người dùng. Base config
và giá trị mặc định runtime bật tracker; opt-out rõ ràng use_tracker=false vẫn được giữ.
Sửa lock sang FileLock có chờ 30 giây và khóa OS tự nhả khi process đóng; không xóa
.lock sau mỗi lần ghi để tránh tách inode/khóa giữa các writer. CSV thay nguyên tử
sau flush/fsync. Sửa mapping manifest dataset/model sang các cột scalar của tracker.
Nguồn thư viện: https://py-filelock.readthedocs.io/en/latest/ ; khai báo dependency trực tiếp.

Thêm notebook parallel_kaggle_smoke.ipynb, hai process trong cùng checkout, shared cache,
mỗi process một GPU và run ID riêng. run-014/015 tham chiếu exp-003/007 nhưng dùng profile
diagnostic (2 epoch, 256 train/64 validation, batch 8), không phải full research run.
Lưu GPU mask, PID, visible GPU count và mốc thời gian train/validation vào manifest.
Notebook chỉ xác nhận parallel nếu các training window chồng nhau và artifact/tracker
đúng; kết quả CPU/fixture không được trình bày thành bằng chứng đã chạy GPU.

Chưa chạy notebook trên Kaggle trong tác vụ chuẩn bị. Không khóa finalist, không đánh
giá test và không thay đổi toán học của model/loss. Mốc kiểm chứng CPU được cập nhật
trong ARCHITECTURE sau khi hoàn thành test.

## 2026-11-25 — dùng CLI chọn smoke/full, không nhân bản config

Theo yêu cầu người dùng, bỏ YAML chỉ dành cho smoke; cùng experiment/group chọn
profile bằng --smoke-test hoặc --no-smoke-test. Giữ training.smoke trong base và
diagnostic tiny-overfit có mục đích riêng. Không đổi phương pháp hoặc run lịch sử.
Run ID vẫn dùng một lần cho mỗi lượt thực thi; không dùng lại ID smoke cho full.
Các ghi nhận config smoke ở quyết định trước là lịch sử setup, không phải file hiện hành.
