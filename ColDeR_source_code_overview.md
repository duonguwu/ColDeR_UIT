# Tổng quan Source Code – ColDeR (Collapse of Dense Retrievers)

> **Repo gốc:** [github.com/mohsenfayyaz/ColDeR](https://github.com/mohsenfayyaz/ColDeR)
>
> **Dataset HuggingFace:** [mohsenfayyaz/ColDeR](https://huggingface.co/datasets/mohsenfayyaz/ColDeR)

---

## 1. Cấu trúc thư mục tổng thể

```
ColDeR/
├── .env_sample                  # Mẫu file cấu hình (HF_TOKEN, HF_HOME, CUDA)
├── .gitignore
├── Benchmark_Eval.ipynb         # ★ Notebook benchmark chính – dùng để eval model bất kỳ
├── DecompX/                     # Thư mục rỗng (cần clone riêng)
├── README.md                    # Readme gốc, mô tả dataset subsets + leaderboard
├── requirements.txt             # Dependencies (164 packages)
│
└── src/
    ├── beir_save_results.py     # Script chính: chạy retriever & lưu kết quả
    ├── beir_save_results.sh     # Shell script gọi beir_save_results.py cho nhiều model
    ├── beir_save_results2.sh    # Tương tự, set khác (NQ dataset)
    ├── save_decompx.py          # Script chạy DecompX analysis
    ├── save_decompx.sh/2.sh/3.sh # Shell scripts cho DecompX
    │
    └── notebooks/
        ├── dataset/             # ★ DATA: 7 file JSONL, mỗi file 250 samples
        ├── entity_name_variations/  # Data về các biến thể tên entity
        ├── results/             # Kết quả pre-computed (JSON) cho từng bias
        ├── Rebuttal/            # Notebook + data cho peer review
        │
        ├── Re_DocRED_to_Queries.ipynb    # ★ Tạo queries từ Re-DocRED
        ├── Repalced_ReDocRED.ipynb       # ★ Tạo document pairs (D1/D2) cho thí nghiệm
        ├── Analysis.ipynb                # ★ Phân tích tổng hợp chính
        ├── Analysis_Tail.ipynb           # Answer Importance analysis
        ├── Analysis_Tail_Foil.ipynb      # Foil vs Evidence analysis
        ├── Analysis_Tail_Single.ipynb    # Single tail analysis
        ├── Analysis_Brevity.ipynb        # Brevity Bias analysis
        ├── Analysis_Position.ipynb       # Position Bias analysis
        ├── Analysis_Literal_Bias.ipynb   # Literal Bias analysis
        ├── Analysis_Repetition.ipynb     # Repetition Bias analysis
        ├── Analysis_Hard_Negatives.ipynb # Hard negatives analysis
        ├── Analysis_Radar_Plot.ipynb     # Tạo radar plot tổng hợp
        ├── Analysis_Numbers.ipynb        # Phân tích bias liên quan đến số
        ├── Analysis_Redundant.ipynb      # Phân tích redundancy
        ├── Analysis_Relation.ipynb       # Phân tích theo relation type
        ├── RAG.ipynb                     # ★ Thí nghiệm RAG (poison, eval với GPT-4o)
        ├── Models_Performance.ipynb      # Đánh giá performance trên NQ
        ├── BEIR_Save_Results.ipynb       # Notebook version của beir_save_results.py
        ├── BEIR_DecompX.ipynb            # Visualization DecompX
        ├── DecompX_Examples.ipynb        # Ví dụ DecompX heatmap
        └── Save_DecompX.ipynb            # Lưu kết quả DecompX
```

---

## 2. Dataset – Folder `src/notebooks/dataset/`

### 2.1 Có gì?

7 file JSONL, mỗi file 250 dòng (250 query-document pairs):

| File | Paper Section | Figure/Table | Mô tả D₁ (biased) | Mô tả D₂ (less biased) |
|---|---|---|---|---|
| `foil.jsonl` | §3.4 Bias Interplay | Table 4, Fig 1 | Foil: head lặp 2 lần đầu + 1 câu có head. **KHÔNG** có answer | 4 câu khác + evidence ở giữa + 4 câu khác. **CÓ** answer |
| `tail_importance.jsonl` | §3.3.1 Answer Importance | Fig 3 | Evidence ở đầu (CÓ answer: head + tail) | Câu chỉ có head ở đầu (KHÔNG CÓ answer) |
| `brevity_bias.jsonl` | §3.3.4 Brevity Bias | Fig A.4 | Chỉ mỗi câu evidence (siêu ngắn) | Evidence + phần còn lại document (dài) |
| `position_bias.jsonl` | §3.3.2 Position Bias | Fig 4, A.2 | Evidence ở **đầu** document | Evidence ở **cuối** document |
| `literal_bias.jsonl` | §3.3.3 Literal Bias | Table 3, Fig A.1 | Query + doc dùng **cùng tên ngắn** (exact match) | Query tên ngắn, doc **tên dài** |
| `repetition_bias.jsonl` | §3.3.5 Repetition Bias | Fig A.3 | Evidence + 2 câu **có** head entity | Evidence + 2 câu **không có** head |
| `poison.jsonl` | §3.5 RAG Impact | Table 5, A.9 | Foil doc + câu answer **SAI** | Evidence doc + câu answer **ĐÚNG** |

### 2.2 Cấu trúc mỗi dòng JSONL

Mỗi record chứa rất nhiều fields (40+ columns), quan trọng nhất:

| Field | Mô tả |
|---|---|
| `query` | Câu hỏi dạng natural language |
| `sents_complete_w_foil` / `sents_complete_w_beginning` | **Document 1** (biased) |
| `sents_complete_wo_foil` / `sents_complete_wo_beginning` | **Document 2** (less biased / evidence) |
| `head_entity`, `tail_entity` | Entity gốc từ Re-DocRED |
| `head_entity_names`, `tail_entity_names` | Tất cả tên gọi |
| `evidence_sents`, `evidence_sent_ids` | Câu evidence và vị trí |
| `relation`, `relation_name` | Quan hệ (P577 = publication_date, v.v.) |
| `gold_doc_text`, `gold_doc_score` | Document gốc và retrieval score |
| `pred_doc_text`, `pred_doc_score` | Document được retriever chọn |
| `hit_rank` | Thứ hạng của gold doc trong kết quả retrieval |
| `sents` | Tất cả câu trong document gốc |
| `title`, `id` | Tiêu đề Wikipedia article và ID |

> [!NOTE]
> **Tên column D₁/D₂ khác nhau tùy file (local vs HuggingFace):**

| File local | Column D₁ (biased) | Column D₂ (less biased) | HuggingFace |
|---|---|---|---|
| `foil.jsonl` | `sents_complete_w_foil` | `sents_complete_wo_foil` | `document_1` / `document_2` |
| `tail_importance.jsonl` | `sents_complete_w_beginning` | `sents_complete_wo_beginning` | `document_1` / `document_2` |
| `brevity_bias.jsonl` | `sents_evidence_single` | `sents_evidence_doc` | `document_1` / `document_2` |
| `position_bias.jsonl` | `sents_complete_w_evidence_first` | `sents_complete_w_evidence_last` | `document_1` / `document_2` |
| `literal_bias.jsonl` | *(thay đổi cả query + doc – phức tạp)* | *(xem notebook)* | `document_1` / `document_2` |
| `repetition_bias.jsonl` | `sents_more_heads` | `sents_less_heads` | `document_1` / `document_2` |
| `poison.jsonl` | `sents_complete_w_foil` + `poison_evidence` | `sents_complete_wo_foil` | `document_1` / `document_2` |

> **Khuyến nghị:** Dùng dataset HuggingFace (`mohsenfayyaz/ColDeR`) để có columns chuẩn `document_1`, `document_2`, tránh phải map thủ công.

### 2.3 Data đã full chưa?

**CÓ, data đủ cho reproduce bias analysis + RAG.** Mỗi bias subset có đúng 250 samples, D₁/D₂ đã được construct sẵn.

| Mục tiêu reproduce | Data cần | Có sẵn? |
|---|---|---|
| Chạy 5 bias experiments (paired t-test) | 250 D₁/D₂ pairs × 6 subsets | ✅ Có trong `dataset/*.jsonl` |
| Foil vs Evidence (Table 4) | 250 foil pairs | ✅ Có trong `dataset/foil.jsonl` |
| RAG experiments (Table 5) | 250 poison pairs | ✅ Có trong `dataset/poison.jsonl` |
| Benchmark model mới | Tất cả subsets | ✅ Có |
| Tạo queries từ Re-DocRED | Re-DocRED corpus | ❌ Không cần – queries đã tạo sẵn |
| Chạy retrieval trên full corpus (~105K docs) | Corpus gốc + embeddings | ❌ Không cần cho reproduce |

> [!IMPORTANT]
> **Về HuggingFace Hub:** Paper có 2 sources data trên HF:
> - `mohsenfayyaz/ColDeR` – Dataset benchmark chuẩn hóa (columns `document_1`, `document_2`). **Khuyên dùng** vì columns rõ ràng.
> - `Retriever-Contextualization/datasets` – Data intermediate (retrieval results dạng `.pkl`). **Không cần** cho reproduce.
>
> **Bạn chỉ cần GPU + model weights (auto-download) để reproduce.** Không cần tải data từ HF nếu dùng local.

### 2.4 Folder `entity_name_variations/`

Chứa 2 file JSON lớn (~14MB mỗi file):
- `dev_revised_env.json` – Entity name variations cho dev set
- `test_revised_env.json` – Entity name variations cho test set

Đây là dữ liệu Re-DocRED đã được annotate thêm các biến thể tên (short/long name) cho literal bias experiments.

### 2.5 Folder `results/`

Chứa pre-computed results (JSON nhỏ) cho visualization:

| File | Nội dung |
|---|---|
| `tail_df.json` | Kết quả paired t-test cho Answer Importance |
| `brevity_df.json` | Kết quả cho Brevity Bias |
| `position_df.json` | Kết quả cho Position Bias |
| `literal_df.json` | Kết quả cho Literal Bias |
| `repetition_df.json` | Kết quả cho Repetition Bias |
| `relation_df.json` | Kết quả phân tích theo relation type |

---

## 3. Các file Code/Script chính

### 3.1 `beir_save_results.py` – Chạy Retrieval & Lưu kết quả

**Mục đích:** Chạy dense retriever trên dataset (NQ hoặc Re-DocRED), tính score, và upload kết quả lên HuggingFace Hub.

**Cách hoạt động:**
1. Load dataset (NQ từ BEIR hoặc Re-DocRED từ HF)
2. Encode queries & corpus bằng `YourCustomDEModel` (dual-encoder)
3. Tính dot product similarity
4. Evaluate với NDCG@10, Recall@10, MAP, Precision
5. Lưu top-1000 kết quả dạng pickle lên HF Hub

**Model hỗ trợ:** Contriever, Dragon+, Dragon RoBERTa, COCO-DR, RetroMAE (cấu hình qua args)

**Cách chạy:**
```bash
cd src/
python beir_save_results.py \
    --dataset "nq" \
    --query_model "facebook/contriever-msmarco" \
    --context_model "facebook/contriever-msmarco" \
    --pooling "avg" \
    --use_gold_docs False
```

### 3.2 `save_decompx.py` – Chạy DecompX Analysis

**Mục đích:** Phân rã embedding thành từng token contribution bằng DecompX, tạo data cho heatmap visualization.

**Cách hoạt động:**
1. Load kết quả retrieval từ HF Hub
2. Cho mỗi query-doc pair, chạy DecompX qua model
3. Tính dot score contribution của từng token
4. Lưu kết quả lên HF Hub

**Yêu cầu:** Cần thư mục `DecompX/` (hiện đang rỗng, cần clone riêng từ repo DecompX)

### 3.3 Shell scripts (`.sh`)

Các file `.sh` chỉ là wrapper gọi Python scripts với các cấu hình model khác nhau. Ví dụ `beir_save_results.sh` chạy lần lượt cho Contriever, Dragon+, COCO-DR, v.v.

---

## 4. Các Notebook chính – Phân loại theo chức năng

### 4.1 Data Preparation (Chuẩn bị dữ liệu)

| Notebook | Cells | Mục đích |
|---|---|---|
| `Re_DocRED_to_Queries.ipynb` | ~17 | **Tạo queries từ Re-DocRED.** Load dataset gốc, áp query template cho từng relation, filter single evidence, export thành dataset sạch |
| `Repalced_ReDocRED.ipynb` | 10 | **Tạo document pairs (D1/D2)** cho từng thí nghiệm. Thay thế entity names, sắp xếp câu, tạo foil documents |

### 4.2 Model Evaluation (Đánh giá model)

| Notebook | Cells | Mục đích |
|---|---|---|
| `Benchmark_Eval.ipynb` | 3 | **★ File quan trọng nhất để chạy nhanh.** Load dataset từ HF, implement `get_model_score()`, tính accuracy + paired t-test. Chỉ cần thay cell đầu tiên bằng model bạn muốn test |
| `Models_Performance.ipynb` | 5 | Tổng hợp performance (nDCG@10, Recall@10) trên NQ dataset cho tất cả model |
| `BEIR_Save_Results.ipynb` | 17 | Notebook version của `beir_save_results.py` – dễ debug hơn |

### 4.3 Bias Analysis (Phân tích bias – Tạo ra figures trong paper)

| Notebook | Cells | Tạo Figure/Table nào trong paper |
|---|---|---|
| `Analysis.ipynb` | 28 | **★ Notebook phân tích chính.** Tổng hợp tất cả bias, tạo Figure 1 (bar chart so sánh), Figure 5 (heatmap score vs doc length vs head count) |
| `Analysis_Tail.ipynb` | 21 | Figure 3 – Answer Importance paired t-test |
| `Analysis_Tail_Foil.ipynb` | 10 | Table 4 – Foil vs Evidence accuracy < 10% |
| `Analysis_Tail_Single.ipynb` | ~10 | Phân tích đơn lẻ tail entity |
| `Analysis_Brevity.ipynb` | 11 | Figure A.4 – Brevity Bias paired t-test |
| `Analysis_Position.ipynb` | 20 | Figure 4 – Position Bias (evidence ở vị trí 1-10) |
| `Analysis_Literal_Bias.ipynb` | 15 | Table 3, Figure A.1 – Literal Bias name variants |
| `Analysis_Repetition.ipynb` | 17 | Figure 5, A.3, A.5 – Repetition Bias |
| `Analysis_Hard_Negatives.ipynb` | 6 | Phân tích hard negatives (bổ sung) |
| `Analysis_Radar_Plot.ipynb` | ~10 | Tạo radar plot tổng hợp (visualization bổ sung) |
| `Analysis_Numbers.ipynb` | ~10 | Phân tích bias khi entity là số |
| `Analysis_Redundant.ipynb` | ~10 | Phân tích redundancy trong retrieval |
| `Analysis_Relation.ipynb` | ~10 | Phân tích bias theo relation type |

### 4.4 RAG Experiment

| Notebook | Cells | Mục đích |
|---|---|---|
| `RAG.ipynb` | 23 | **★ Thí nghiệm RAG đầy đủ.** Tạo poison documents (dùng GPT-4o API), chạy RAG với foil/evidence/poison/no-doc, đánh giá accuracy, tạo Table 5 |

### 4.5 DecompX Visualization

| Notebook | Cells | Mục đích |
|---|---|---|
| `BEIR_DecompX.ipynb` | ~15 | Phân tích DecompX trên toàn bộ BEIR results |
| `DecompX_Examples.ipynb` | ~10 | Tạo heatmap visualization (Figure 2, A.7-A.9) |
| `Save_DecompX.ipynb` | ~10 | Notebook version của `save_decompx.py` |

### 4.6 Rebuttal (Phản hồi reviewer)

| File | Mục đích |
|---|---|
| `Rebuttal/Rebuttal.ipynb` | Thí nghiệm bổ sung cho peer review |
| `Rebuttal/reason_ir.ipynb` | Đánh giá ReasonIR-8B (model mới thêm vào) |
| `Rebuttal/query_templates.ipynb` | Kiểm tra lại query templates |
| `Rebuttal/conda_env.yml` | Conda environment cho rebuttal experiments |

---

## 5. Code đủ để reproduce paper không?

### ✅ Đủ để chạy:

| Task | File cần dùng | Yêu cầu |
|---|---|---|
| **Benchmark evaluation trên model bất kỳ** | `Benchmark_Eval.ipynb` | GPU + model weights |
| **Xem kết quả pre-computed** | `results/*.json` | Không cần gì thêm |
| **Phân tích bias (với data có sẵn)** | `Analysis_*.ipynb` | Có thể cần data từ HF Hub ⚠️ |
| **Tạo radar plot, bar charts** | `Analysis_Radar_Plot.ipynb`, `Analysis.ipynb` | Data từ HF Hub |

### ⚠️ Cần thêm để reproduce từ đầu:

| Bước | Thiếu gì | Giải pháp |
|---|---|---|
| 1. Tạo queries từ Re-DocRED | Cần data từ `hf://datasets/Retriever-Contextualization/` | Clone dataset từ HF Hub, cần HF token |
| 2. Chạy retrieval trên full corpus | Cần GPU mạnh + thời gian | Mỗi model cần encode ~105K documents |
| 3. DecompX analysis | **Thư mục `DecompX/` rỗng** | Cần clone [DecompX repo](https://github.com/mohsenfayyaz/DecompX) vào đây |
| 4. RAG experiments | Cần **OpenAI API key** (GPT-4o) | Tạo poison documents + evaluation dùng GPT-4o |
| 5. Intermediate data (`.pkl` files) | Bị gitignore (quá lớn) | Chạy lại từ bước 2, hoặc download từ HF Hub |

### ❌ Chưa đủ / Thiếu:

1. **DecompX source code**: Folder `DecompX/` rỗng → cần clone riêng
2. **Intermediate pickle files**: Bị `.gitignore` → Data giữa các bước (retrieval scores cho từng model) không có trong repo
3. **RAG evaluation results**: Các file `rag/*.pkl` không có trong repo
4. **`.env` file**: Cần tạo riêng với HF_TOKEN và CUDA config

---

## 6. Hướng dẫn nhanh – Muốn chạy thì làm gì?

### Kịch bản A: Chỉ muốn benchmark model mới

Đây là cách nhanh nhất, **không cần data intermediate**:

```python
# 1. Implement get_model_score() cho model của bạn
def get_model_score(query, document):
    # Encode query và document, trả về similarity score
    ...

# 2. Load dataset
import pandas as pd
df_foil = pd.read_json("hf://datasets/mohsenfayyaz/ColDeR/test/foil.jsonl", lines=True)
# Hoặc dùng local: pd.read_json("src/notebooks/dataset/foil.jsonl", lines=True)

# 3. Chạy scoring
for row in df_foil.to_dict(orient="records"):
    score_1 = get_model_score(row["query"], row["document_1"])
    score_2 = get_model_score(row["query"], row["document_2"])

# 4. Tính paired t-test + accuracy
from scipy import stats
ttest = stats.ttest_rel(scores_d2, scores_d1)
accuracy = (scores_d2 > scores_d1).mean()
```

### Kịch bản B: Reproduce toàn bộ paper

```
Bước 1: Setup environment
    pip install -r requirements.txt
    cp .env_sample .env  # Điền HF_TOKEN
    git clone <DecompX_repo> DecompX/

Bước 2: Tạo queries từ Re-DocRED
    → Chạy Re_DocRED_to_Queries.ipynb

Bước 3: Chạy retrieval (cần GPU)
    cd src/ && bash beir_save_results.sh

Bước 4: Tạo document pairs cho từng bias
    → Chạy Repalced_ReDocRED.ipynb

Bước 5: Phân tích bias
    → Chạy Analysis_*.ipynb

Bước 6: RAG experiments (cần OpenAI API)
    → Chạy RAG.ipynb

Bước 7: DecompX visualization
    → Chạy save_decompx.py hoặc Save_DecompX.ipynb
```

---

## 7. Dependencies chính

Từ `requirements.txt`:

| Package | Version | Dùng để |
|---|---|---|
| `torch` | 2.4.0 | Backbone cho model |
| `transformers` | 4.44.0 | Load pre-trained models |
| `beir` | 2.0.0 | Framework đánh giá retrieval |
| `sentence-transformers` | 3.0.1 | Embedding models |
| `scipy` | 1.14.0 | Paired t-test |
| `pandas` | 2.2.2 | Data manipulation |
| `huggingface-hub` | 0.24.5 | Download/upload data |
| `python-dotenv` | 1.0.1 | Đọc `.env` config |
| `plotly` | (implicit) | Visualization |
| `matplotlib`, `seaborn` | 3.9.2, 0.13.2 | Charts |
| `faiss-cpu` | 1.8.0 | Vector search (optional) |

> [!WARNING]
> Requirements có **NVIDIA CUDA packages** (nvidia-cublas-cu12, nvidia-cudnn-cu12, v.v.) → Cần NVIDIA GPU. Nếu bạn chỉ có CPU, cần loại bỏ các packages nvidia-* và cài torch phiên bản CPU.

---

## 8. Tóm tắt

| Câu hỏi | Trả lời |
|---|---|
| Data trong `dataset/` đủ không? | ✅ Đủ cho benchmark evaluation (7 subsets × 250 samples) |
| Data đó là final hay intermediate? | Là **final dataset** (đã được tạo từ Re-DocRED + xử lý) |
| Code đủ reproduce paper không? | ⚠️ Đủ logic nhưng thiếu `DecompX/`, intermediate `.pkl`, và `.env` |
| Cách nhanh nhất để chạy? | Dùng `Benchmark_Eval.ipynb` với model của bạn |
| Cần GPU không? | ✅ Cần cho retrieval + encoding. Benchmark eval cũng cần GPU |
| Cần API key không? | ⚠️ HF Token (bắt buộc), OpenAI API key (chỉ cho RAG experiments) |
