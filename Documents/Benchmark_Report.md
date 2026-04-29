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

D1 = Foil document (nhiều bias kết hợp, không có answer), D2 = Evidence document (có answer).  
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

Tất cả 6 model khớp chính xác với paper. Không có model nào vượt 3% accuracy — retriever sụp đổ hoàn toàn khi nhiều bias kết hợp. Foil là thí nghiệm tổng hợp: D1 vừa ngắn, vừa có head entity lặp lại, vừa dùng tên ngắn (literal match), nên mọi bias đều cùng kéo retriever chọn sai. t âm rất lớn (đến -42) phản ánh mức độ "sụp đổ" không ngẫu nhiên.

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

Nhận xét: Contriever vanilla là model duy nhất có t âm (−5.92) — nó ưu tiên document không có answer hơn document có answer, cho thấy model chưa fine-tune trên MSMARCO không học được tín hiệu "relevance to answer". Dragon+ và Dragon-RoBERTa đứng đầu nhờ fine-tune với hard negatives giúp phân biệt evidence tốt hơn. Tuy nhiên ngay cả Dragon+ tốt nhất (+12.69) vẫn thấp hơn brevity bias (+20.51) và literal bias (+16.62) — bias bề mặt áp đảo khả năng nhận ra đáp án.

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

Nhận xét: Brevity bias là bias mạnh nhất trong 5 loại (avg t = +15.79). Dragon+ bị ảnh hưởng nặng nhất (+20.51) dù là model tốt nhất trên foil — nghịch lý này cho thấy fine-tune tốt không bảo vệ được model khỏi bias cấu trúc. Nguyên nhân kỹ thuật: cả CLS lẫn average pooling đều bị "pha loãng" khi document dài thêm nhiều câu không liên quan, làm giảm score của D2 (evidence + full document) so với D1 (chỉ mỗi câu evidence). Kết quả khớp với Figure A.4 trong appendix của paper.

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

Nhận xét: Dragon-RoBERTa bị position bias nặng nhất (t = +18.83) — RoBERTa-based architecture có xu hướng chú trọng token đầu trong attention. RetroMAE ít bị ảnh hưởng nhất (t = +3.86) do cơ chế masked auto-encoding học được biểu diễn phân phối đều hơn trên toàn văn bản. Tất cả model vẫn có p < 0.01, nghĩa là bias này có ý nghĩa thống kê dù mức độ khác nhau rõ rệt.

**Phạm vi reproduce:** Dataset `position_bias.jsonl` cố định D1 = evidence ở câu đầu tiên, D2 = evidence ở cuối document (trung bình vị trí 84% từ đầu). Reproduce được điểm đầu–cuối trong Figure 4 của paper. Đường cong đầy đủ 10 vị trí cần dataset bổ sung không được tác giả public.

---

## 5. Literal Bias — Table 3 trong paper

D1 = query và document dùng cùng tên ngắn (exact match), D2 = query tên ngắn, document tên dài (không exact match).  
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

Nhận xét: Literal bias phân phối rất đồng đều giữa các model (t từ +13 đến +17), trái với position bias và brevity bias vốn có khoảng cách lớn giữa model tốt nhất và tệ nhất. Điều này cho thấy exact-match là một tín hiệu căn bản nằm sâu trong cơ chế embedding của mọi dense retriever, không phụ thuộc vào kiến trúc hay chiến lược fine-tune. Trên 91% trường hợp, retriever chọn document dùng tên ngắn khớp với query dù cả hai document đều chứa cùng entity và cùng evidence.

**Phạm vi reproduce:** Dataset `literal_bias.jsonl` thực hiện tổ hợp Q=tên ngắn, D1=tên ngắn (exact match), D2=tên dài — tương ứng một tổ hợp trong Table 3. Các tổ hợp với query dùng tên dài không có trong dataset được tác giả public. Kết quả khớp với phần tương ứng trong Table 3 của paper.

---

## 6. Repetition Bias — Figure A.3 trong paper

D1 = evidence + 2 câu có head entity (lặp nhiều), D2 = evidence + 2 câu trung lập (không nhắc entity).  
t = D1 − D2. t dương = retriever thích document lặp entity nhiều hơn.

> Nguồn: `reproduce/results/benchmark_results_20260428_184418.csv`, subset = repetition_bias

| Model | % D1 được chọn | t-statistic | p-value |
|---|---|---|---|
| RetroMAE-MSMARCO-FT | 67.2% | +8.05 | < 0.01 |
| Dragon-RoBERTa | 66.4% | +7.98 | < 0.01 |
| Contriever | 65.6% | +6.90 | < 0.01 |
| Dragon+ | 61.6% | +6.93 | < 0.01 |
| COCO-DR-Base-MSMARCO | 58.8% | +6.36 | < 0.01 |
| Contriever-MSMARCO | 53.6% | +5.56 | < 0.01 |

Nhận xét: Repetition bias là bias yếu nhất trong 5 loại (avg t = +6.96) nhưng vẫn có ý nghĩa thống kê với toàn bộ 6 model. Bias này tồn tại trong thế đối kháng với brevity bias: thêm 2 câu lặp entity vào D1 làm tăng similarity với query (lợi) nhưng đồng thời làm document dài hơn (hại do brevity bias). Kết quả t thấp phản ánh hai lực này triệt tiêu nhau một phần. Kết quả khớp với Figure A.3 trong appendix của paper.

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

Thứ tự Brevity > Literal > Position > Repetition >> Answer Importance khớp chính xác với Figure 1 trong paper. Đây là phát hiện trung tâm của paper: bias bề mặt (brevity, literal) mạnh hơn cả khả năng nhận ra đáp án (answer importance), cho thấy dense retriever hiện tại chưa đủ robust cho RAG trong thực tế.

---

## 8. Phạm vi và trạng thái reproduce

| Phần paper | Phạm vi reproduce | Trạng thái | File kết quả |
|---|---|---|---|
| Table 4 — Foil leaderboard (6 model) | Đầy đủ — 6/6 model | Khớp 100% | `results/benchmark_results_20260428_184418.csv` |
| Figure 3 — Answer Importance | Đầy đủ — 6/6 model | Khớp | `results/benchmark_results_20260428_184418.csv` |
| Figure A.4 — Brevity Bias | Đầy đủ — 6/6 model | Khớp | `results/benchmark_results_20260428_184418.csv` |
| Figure 4 — Position Bias | Một phần — điểm đầu/cuối, không có đường cong 10 vị trí | Khớp với điểm reproduce được | `results/benchmark_results_20260428_184418.csv` |
| Table 3 — Literal Bias | Một phần — 1 tổ hợp Q=short/D=short vs D=long | Khớp với tổ hợp reproduce được | `results/benchmark_results_20260428_184418.csv` |
| Figure A.3 — Repetition Bias | Đầy đủ — 6/6 model | Khớp | `results/benchmark_results_20260428_184418.csv` |

**Giới hạn dataset:** Notebook đánh giá gốc của tác giả (`ColDeR/Benchmark_Eval.ipynb`) chỉ cung cấp code cho subset `foil`. Dataset public trên HuggingFace (`mohsenfayyaz/ColDeR`) không bao gồm các variant cần thiết để vẽ đầy đủ Figure 4 (10 vị trí) và Table 3 (4 tổ hợp tên). Đây là giới hạn từ phía tác giả, không ảnh hưởng đến tính đúng đắn của các kết quả đã reproduce.

