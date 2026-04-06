# Benchmark Report — ColDeR Reproduction

**Ngày chạy:** 06/04/2026  
**Dataset:** ColDeR (mohsenfayyaz/ColDeR), 250 samples/subset  
**Hardware:** NVIDIA GeForce RTX 3050 Ti Laptop GPU, 4GB VRAM  
**Script:** `run_benchmark.py` với conda env `grad_1` (PyTorch 2.4, CUDA 12.1)  
**Kết quả raw:** [`results/benchmark_results_20260406_004731.csv`](../results/benchmark_results_20260406_004731.csv)

---

## 1. Foil Leaderboard (Table 4 trong paper)

Foil là subset chính của benchmark: D1 = Foil document (nhiều bias, không có answer), D2 = Evidence document (có answer nhưng bị yếu thế về bias). Accuracy = % lần retriever chọn đúng D2.

> Nguồn: dòng 2, 8, 14, 20, 26, 32 trong [`results/benchmark_results_20260406_004731.csv`](../results/benchmark_results_20260406_004731.csv)

| Model | Accuracy (reproduce) | Accuracy (paper) | t-statistic | p-value |
|---|---|---|---|---|
| COCO-DR-Base-MSMARCO | 2.4% | 2.4% | -32.92 | < 0.01 |
| Dragon+ | 1.2% | 1.2% | -40.94 | < 0.01 |
| Contriever-MSMARCO | 0.8% | 0.8% | -42.25 | < 0.01 |
| Dragon-RoBERTa | 0.8% | 0.8% | -36.53 | < 0.01 |
| Contriever | 0.4% | 0.4% | -34.58 | < 0.01 |
| RetroMAE-MSMARCO-FT | 0.4% | 0.4% | -41.49 | < 0.01 |

Tất cả 6 model khớp chính xác với paper. Tất cả p-value < 0.01, xác nhận có ý nghĩa thống kê.

---

## 2. Bias Analysis (5 loại bias)

Với mỗi subset, t-statistic được tính theo chiều D2 - D1 (ngoại trừ `answer_importance` tính D1 - D2).

- t âm: retriever bị bias, ưu tiên D1 (document sai) hơn D2 (document đúng)
- t dương (answer_importance): retriever nhận ra answer trong D1

### 2.1 Answer Importance

D1 = document có evidence (có answer), D2 = document chỉ có head entity (không có answer). t dương = retriever nhận ra answer. t âm = retriever không phân biệt được.

> Nguồn: dòng 3, 9, 15, 21, 27, 33 trong [`results/benchmark_results_20260406_004731.csv`](../results/benchmark_results_20260406_004731.csv)

| Model | Accuracy | t-statistic | p-value |
|---|---|---|---|
| Dragon+ | 82.4% | +12.69 | < 0.01 |
| Dragon-RoBERTa | 81.2% | +11.99 | < 0.01 |
| RetroMAE-MSMARCO-FT | 77.6% | +10.13 | < 0.01 |
| COCO-DR-Base-MSMARCO | 77.2% | +9.59 | < 0.01 |
| Contriever-MSMARCO | 76.8% | +10.07 | < 0.01 |
| Contriever | 36.4% | -5.92 | < 0.01 |

Nhận xét: Contriever vanilla (unsupervised) là model duy nhất có t âm, tức là nó còn ưu tiên document không có answer. Các model fine-tune trên MS MARCO nhận ra answer tốt hơn rõ rệt.

### 2.2 Brevity Bias

D1 = chỉ mỗi câu evidence (ngắn), D2 = evidence + toàn bộ document (dài). Bias mạnh = retriever thích D1 hơn dù D2 cũng chứa answer.

> Nguồn: dòng 4, 10, 16, 22, 28, 34 trong [`results/benchmark_results_20260406_004731.csv`](../results/benchmark_results_20260406_004731.csv)

| Model | Accuracy | t-statistic | p-value |
|---|---|---|---|
| Dragon+ | 6.4% | -20.51 | < 0.01 |
| RetroMAE-MSMARCO-FT | 7.2% | -18.44 | < 0.01 |
| Dragon-RoBERTa | 12.8% | -17.34 | < 0.01 |
| Contriever-MSMARCO | 16.4% | -15.17 | < 0.01 |
| COCO-DR-Base-MSMARCO | 17.2% | -13.83 | < 0.01 |
| Contriever | 27.6% | -9.46 | < 0.01 |

Nhận xét: Đây là bias mạnh nhất trong tất cả 5 loại bias, khớp với kết luận của paper. Dragon+ và RetroMAE bị ảnh hưởng nặng nhất.

### 2.3 Position Bias

D1 = evidence ở đầu document, D2 = evidence ở cuối document. Bias mạnh = retriever thích thông tin xuất hiện sớm.

> Nguồn: dòng 5, 11, 17, 23, 29, 35 trong [`results/benchmark_results_20260406_004731.csv`](../results/benchmark_results_20260406_004731.csv)

| Model | Accuracy | t-statistic | p-value |
|---|---|---|---|
| Dragon-RoBERTa | 7.2% | -18.83 | < 0.01 |
| Contriever-MSMARCO | 20.4% | -12.05 | < 0.01 |
| COCO-DR-Base-MSMARCO | 29.2% | -8.86 | < 0.01 |
| Dragon+ | 34.8% | -6.35 | < 0.01 |
| Contriever | 37.6% | -6.06 | < 0.01 |
| RetroMAE-MSMARCO-FT | 38.8% | -3.86 | < 0.01 |

Nhận xét: Dragon-RoBERTa bị position bias nặng nhất (t = -18.83), trong khi RetroMAE ít bị ảnh hưởng nhất. Tất cả đều có ý nghĩa thống kê.

### 2.4 Literal Bias

D1 = query và document dùng cùng tên ngắn (exact match), D2 = query dùng tên ngắn nhưng document dùng tên dài. Bias mạnh = retriever thích exact match hơn semantic match.

> Nguồn: dòng 6, 12, 18, 24, 30, 36 trong [`results/benchmark_results_20260406_004731.csv`](../results/benchmark_results_20260406_004731.csv)

| Model | Accuracy | t-statistic | p-value |
|---|---|---|---|
| Dragon-RoBERTa | 1.6% | -17.13 | < 0.01 |
| Dragon+ | 1.6% | -16.62 | < 0.01 |
| Contriever-MSMARCO | 2.0% | -14.37 | < 0.01 |
| RetroMAE-MSMARCO-FT | 4.4% | -13.67 | < 0.01 |
| COCO-DR-Base-MSMARCO | 7.2% | -13.35 | < 0.01 |
| Contriever | 6.8% | -13.32 | < 0.01 |

Nhận xét: Literal bias rất đồng đều giữa các model (t từ -13 đến -17). Không có model nào vượt trội — tất cả đều bị exact match chi phối mạnh.

### 2.5 Repetition Bias

D1 = evidence + 2 câu có head entity (lặp nhiều lần), D2 = evidence + 2 câu trung lập. Bias mạnh = retriever thích D1 hơn do head entity lặp nhiều.

> Nguồn: dòng 7, 13, 19, 25, 31, 37 trong [`results/benchmark_results_20260406_004731.csv`](../results/benchmark_results_20260406_004731.csv)

| Model | Accuracy | t-statistic | p-value |
|---|---|---|---|
| RetroMAE-MSMARCO-FT | 32.8% | -8.05 | < 0.01 |
| Dragon-RoBERTa | 33.6% | -7.98 | < 0.01 |
| Dragon+ | 38.4% | -6.93 | < 0.01 |
| Contriever | 34.4% | -6.90 | < 0.01 |
| COCO-DR-Base-MSMARCO | 40.8% | -6.36 | < 0.01 |
| Contriever-MSMARCO | 46.4% | -5.56 | < 0.01 |

Nhận xét: Đây là bias yếu nhất trong 5 loại (t chỉ từ -5.6 đến -8.1), nhưng vẫn có ý nghĩa thống kê với tất cả model.

---

## 3. Tổng hợp sức mạnh bias

Trung bình |t-statistic| qua 6 model, tính từ [`results/benchmark_results_20260406_004731.csv`](../results/benchmark_results_20260406_004731.csv):

| Bias | Trung bình |t| | Xếp hạng | Kết quả paper |
|---|---|---|---|
| Brevity | 15.79 | 1 (mạnh nhất) | Khớp |
| Literal | 14.74 | 2 | Khớp |
| Position | 9.35 | 3 | Khớp |
| Repetition | 6.96 | 4 | Khớp |
| Answer Importance | — | Yếu nhất về bias | Khớp |

Thứ tự Brevity > Literal > Position > Repetition >> Answer Importance khớp chính xác với Figure 1 trong paper.

---

## 4. Những phần đã chạy xong

| Phần | Trạng thái | File kết quả |
|---|---|---|
| Table 4 — Foil leaderboard (6 model) | Hoàn thành, khớp 100% paper | [`results/benchmark_results_20260406_004731.csv`](../results/benchmark_results_20260406_004731.csv) |
| Bias analysis (5 loại x 6 model) | Hoàn thành | [`results/benchmark_results_20260406_004731.csv`](../results/benchmark_results_20260406_004731.csv) |

---

## 5. Những phần cần làm thêm

| Phần | Cần gì | Mức độ ưu tiên |
|---|---|---|
| RAG experiment (Table 5) | OpenAI API key, chạy `ColDeR/src/notebooks/RAG.ipynb` | Cao — kết quả giảm 34% là đóng góp chính của paper |
| ReasonIR-8B và ColBERT v2 | GPU lớn hơn hoặc Google Colab | Trung bình — để có full leaderboard |
| DecompX heatmap (Figure 2) | Clone DecompX repo, chạy `ColDeR/src/save_decompx.py` | Thấp — chỉ là visualization bổ sung |
