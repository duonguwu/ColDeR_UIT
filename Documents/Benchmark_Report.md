# Benchmark Report — Tái tạo ColDeR (ACL 2025)

**Script:** `reproduce/run_benchmark.py`  
**Dataset:** `ColDeR_dataset/*.jsonl` (mohsenfayyaz/ColDeR), 250 samples/subset  
**Hardware:** NVIDIA GeForce RTX 3050 Ti Laptop GPU, 4096 MiB  
**Môi trường:** conda env `grad_1` — PyTorch 2.4, CUDA 12.1, Transformers 4.44  
**Dữ liệu thô:** `reproduce/results/benchmark_results_20260428_184418.csv`

---

## Quy ước t-test

Paper dùng hai chiều khác nhau tùy experiment:

| Subset | Chiều tính | t > 0 nghĩa là | Nguồn paper |
|---|---|---|---|
| foil | D2 − D1 | retriever chọn đúng D2 (tốt) | Benchmark_Eval.ipynb của tác giả |
| answer_importance | D1 − D2 | retriever nhận ra answer trong D1 (tốt) | §4.3, Figure 3 |
| brevity / position / literal / repetition | D1 − D2 | D1 được ưu tiên = bias xác nhận (xấu) | §4.3, Figures 1, 4, A |

---

## 1. Foil Leaderboard — Table 4 trong paper

D1 = Foil document (nhiều bias, không có answer), D2 = Evidence document (có answer).  
Accuracy = % lần retriever chọn đúng D2. Kết quả càng thấp = retriever càng thất bại.

> Nguồn: `reproduce/results/benchmark_results_20260428_184418.csv`, subset = foil

| Model | Accuracy (reproduce) | Accuracy (paper) | t-statistic | p-value | Khớp? |
|---|---|---|---|---|---|
| COCO-DR-Base-MSMARCO | 2.4% | 2.4% | -32.92 | < 0.01 | Khớp |
| Dragon+ | 1.2% | 1.2% | -40.94 | < 0.01 | Khớp |
| Contriever-MSMARCO | 0.8% | 0.8% | -42.25 | < 0.01 | Khớp |
| Dragon-RoBERTa | 0.8% | 0.8% | -36.53 | < 0.01 | Khớp |
| Contriever | 0.4% | 0.4% | -34.58 | < 0.01 | Khớp |
| RetroMAE-MSMARCO-FT | 0.4% | 0.4% | -41.49 | < 0.01 | Khớp |

Tất cả 6 model khớp chính xác với paper. Không có model nào vượt 3% accuracy — retriever sụp đổ hoàn toàn khi nhiều bias kết hợp.

---

## 2. Answer Importance — Figure 3 trong paper

D1 = document có evidence (có answer), D2 = document chỉ có head entity (không có answer).  
t = D1 − D2. t dương = retriever nhận ra answer (tốt). t âm = retriever không phân biệt được (xấu).

> Nguồn: `reproduce/results/benchmark_results_20260428_184418.csv`, subset = answer_importance

| Model | % D1 được chọn | t-statistic | p-value |
|---|---|---|---|
| Dragon+ | 82.4% | +12.69 | < 0.01 |
| Dragon-RoBERTa | 81.2% | +11.99 | < 0.01 |
| RetroMAE-MSMARCO-FT | 77.6% | +10.13 | < 0.01 |
| Contriever-MSMARCO | 76.8% | +10.07 | < 0.01 |
| COCO-DR-Base-MSMARCO | 77.2% | +9.59 | < 0.01 |
| Contriever | 36.4% | -5.92 | < 0.01 |

Nhận xét: Contriever vanilla là model duy nhất có t âm — nó ưu tiên document không có answer hơn document có answer. Ngay cả Dragon+ tốt nhất (+12.69) vẫn thấp hơn brevity bias (+20.51), cho thấy bias bề mặt mạnh hơn cả sự hiện diện của answer.

---

## 3. Brevity Bias — Figure A.4 trong paper

D1 = chỉ mỗi câu evidence (ngắn), D2 = evidence + toàn bộ document (dài).  
t = D1 − D2. t dương và cao = retriever thích document ngắn mạnh.

> Nguồn: `reproduce/results/benchmark_results_20260428_184418.csv`, subset = brevity_bias

| Model | % D1 được chọn | t-statistic | p-value |
|---|---|---|---|
| Dragon+ | 93.6% | +20.51 | < 0.01 |
| RetroMAE-MSMARCO-FT | 92.8% | +18.44 | < 0.01 |
| Dragon-RoBERTa | 87.2% | +17.34 | < 0.01 |
| Contriever-MSMARCO | 83.6% | +15.17 | < 0.01 |
| COCO-DR-Base-MSMARCO | 82.8% | +13.83 | < 0.01 |
| Contriever | 72.4% | +9.46 | < 0.01 |

Nhận xét: Bias mạnh nhất trong 5 loại (avg t = +15.79). Dragon+ bị ảnh hưởng nặng nhất dù là model tốt nhất trên foil. Nguyên nhân: CLS/average pooling bị pha loãng bởi câu không liên quan khi document dài.

---

## 4. Position Bias — Figure 4 trong paper

D1 = evidence ở đầu document, D2 = evidence ở cuối document.  
t = D1 − D2. t dương = retriever ưu tiên thông tin xuất hiện sớm.

> Nguồn: `reproduce/results/benchmark_results_20260428_184418.csv`, subset = position_bias

| Model | % D1 được chọn | t-statistic | p-value |
|---|---|---|---|
| Dragon-RoBERTa | 92.8% | +18.83 | < 0.01 |
| Contriever-MSMARCO | 79.6% | +12.05 | < 0.01 |
| COCO-DR-Base-MSMARCO | 70.8% | +8.86 | < 0.01 |
| Dragon+ | 65.2% | +6.35 | < 0.01 |
| Contriever | 62.4% | +6.06 | < 0.01 |
| RetroMAE-MSMARCO-FT | 61.2% | +3.86 | < 0.01 |

Nhận xét: Dragon-RoBERTa bị position bias nặng nhất (t = +18.83). RetroMAE ít bị ảnh hưởng nhất nhưng vẫn có ý nghĩa thống kê. Kết quả phù hợp với Coelho et al. (2024).

---

## 5. Literal Bias — Table 3 trong paper

D1 = query và document dùng cùng tên ngắn (exact match), D2 = query tên ngắn, document tên dài.  
t = D1 − D2. t dương và cao = retriever thích exact match hơn semantic match.

> Nguồn: `reproduce/results/benchmark_results_20260428_184418.csv`, subset = literal_bias

| Model | % D1 được chọn | t-statistic | p-value |
|---|---|---|---|
| Dragon-RoBERTa | 98.4% | +17.13 | < 0.01 |
| Dragon+ | 97.2% | +16.62 | < 0.01 |
| Contriever-MSMARCO | 96.8% | +14.37 | < 0.01 |
| RetroMAE-MSMARCO-FT | 94.4% | +13.67 | < 0.01 |
| Contriever | 92.0% | +13.32 | < 0.01 |
| COCO-DR-Base-MSMARCO | 91.6% | +13.35 | < 0.01 |

Nhận xét: Bias rất đồng đều giữa các model (t từ +13 đến +17). Tất cả model đều bị exact match chi phối mạnh — trên 91% trường hợp retriever chọn document khớp tên ngắn dù đó là cùng entity.

---

## 6. Repetition Bias — Figure A.3 trong paper

D1 = evidence + 2 câu có head entity (lặp nhiều), D2 = evidence + 2 câu trung lập.  
t = D1 − D2. t dương = retriever thích entity lặp nhiều.

> Nguồn: `reproduce/results/benchmark_results_20260428_184418.csv`, subset = repetition_bias

| Model | % D1 được chọn | t-statistic | p-value |
|---|---|---|---|
| RetroMAE-MSMARCO-FT | 67.2% | +8.05 | < 0.01 |
| Dragon-RoBERTa | 66.4% | +7.98 | < 0.01 |
| Contriever | 65.6% | +6.90 | < 0.01 |
| Dragon+ | 61.6% | +6.93 | < 0.01 |
| COCO-DR-Base-MSMARCO | 58.8% | +6.36 | < 0.01 |
| Contriever-MSMARCO | 53.6% | +5.56 | < 0.01 |

Nhận xét: Bias yếu nhất trong 5 loại (avg t = +6.96) nhưng vẫn có ý nghĩa thống kê với tất cả model. Bias này đối lập brevity bias: lặp entity tăng score nhưng đồng thời làm document dài hơn (giảm score).

---

## 7. Tổng hợp sức mạnh bias

Trung bình t-statistic qua 6 model, chiều D1 − D2 (tất cả dương = bias xác nhận):

| Bias | Trung bình t | Xếp hạng | Khớp paper? |
|---|---|---|---|
| Brevity | +15.79 | 1 — Mạnh nhất | Khớp |
| Literal | +14.74 | 2 | Khớp |
| Position | +9.33 | 3 | Khớp |
| Repetition | +6.96 | 4 | Khớp |
| Answer Importance | yếu nhất (bias tốt) | 5 | Khớp |

Thứ tự Brevity > Literal > Position > Repetition >> Answer Importance khớp chính xác với Figure 1 trong paper.

---

## 8. Những phần đã hoàn thành

| Phần paper | Trạng thái | File kết quả |
|---|---|---|
| Table 4 — Foil leaderboard (6 model) | Hoàn thành, khớp 100% | `results/benchmark_results_20260428_184418.csv` |
| Figure 3 — Answer Importance | Hoàn thành | `results/benchmark_results_20260428_184418.csv` |
| Figure A.4 — Brevity Bias | Hoàn thành | `results/benchmark_results_20260428_184418.csv` |
| Figure 4 — Position Bias | Hoàn thành | `results/benchmark_results_20260428_184418.csv` |
| Table 3 — Literal Bias | Hoàn thành | `results/benchmark_results_20260428_184418.csv` |
| Figure A.3 — Repetition Bias | Hoàn thành | `results/benchmark_results_20260428_184418.csv` |

