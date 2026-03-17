# Trả lời các thắc mắc – Reproduce Paper ColDeR

---

## 1. DecompX là gì? Mục đích trong paper?

### Bản chất
DecompX (ACL 2023) là một **phương pháp giải thích (explainability)** cho Transformer. Nó phân rã representation (embedding) của model thành **đóng góp của từng token riêng lẻ**.

### Nói đơn giản
Bình thường, khi retriever tính similarity(query, document), bạn chỉ được **một con số duy nhất** (ví dụ: 0.85). Bạn không biết token nào trong document đóng góp nhiều nhất vào score đó.

DecompX cho phép bạn **tách con số 0.85 ra thành đóng góp của từng token**:

```
Score = 0.85
  → token "Einstein"    đóng góp +0.30
  → token "physicist"   đóng góp +0.15
  → token "University"  đóng góp +0.10
  → token "Zurich"      đóng góp +0.08
  → token "the"         đóng góp +0.01
  → ...
```

Kết quả này được vẽ thành **heatmap** (Figure 2 trong paper), cho thấy trực quan retriever "nhìn" vào đâu.

### Vai trò trong paper ColDeR

DecompX được dùng cho **2 mục đích**:

| Mục đích | Bắt buộc? | Giải thích |
|---|---|---|
| **Khám phá sơ bộ** (§3.2) | Không | Dùng để phân tích 60 retrieval failures, phát hiện sơ bộ các bias → Sau đó mới thiết kế thí nghiệm thống kê |
| **Visualization** (Figure 2, A.7-A.9) | Không | Tạo heatmap đẹp cho paper, minh họa bias |

> **Kết luận: DecompX KHÔNG phải phần cốt lõi.**
>
> Tất cả kết quả chính (Table 3, 4, 5, Figure 1, 3, 4) đều dùng **paired t-test trên dot product scores** chứ KHÔNG dùng DecompX. DecompX chỉ là công cụ visualization bổ sung.
>
> **Nếu bạn reproduce paper, bạn có thể bỏ qua DecompX hoàn toàn mà kết quả vẫn đầy đủ.** Chỉ cần chạy nếu muốn tạo heatmap giải thích thêm.

---

## 2. Vụ tạo queries từ Re-DocRED → Đã có sẵn, không cần làm lại

### Xác nhận

Đúng rồi, phần **§4.1 Tạo query từ Re-DocRED** (paper_summary_ColDeR.md L78-L117) **đã được thực hiện xong** và kết quả nằm sẵn trong data.

### File cụ thể chứa queries đã tạo

Queries **nằm ngay trong mỗi file JSONL** ở `src/notebooks/dataset/`:

```
src/notebooks/dataset/foil.jsonl              → 250 queries (field "query")
src/notebooks/dataset/tail_importance.jsonl    → 250 queries (field "query")
src/notebooks/dataset/brevity_bias.jsonl       → 250 queries (field "query")
src/notebooks/dataset/position_bias.jsonl      → 250 queries (field "query")
src/notebooks/dataset/literal_bias.jsonl       → 250 queries (field "query")
src/notebooks/dataset/repetition_bias.jsonl    → 250 queries (field "query")
src/notebooks/dataset/poison.jsonl             → 250 queries (field "query")
```

Mỗi record trong JSONL đã chứa đầy đủ:
- `query` – Câu hỏi natural language (đã tạo từ template)
- `relation`, `relation_name` – Relation gốc (P577 = publication_date, v.v.)
- `head_entity`, `tail_entity` – Entity gốc
- `evidence_sents`, `evidence_sent_ids` – Câu evidence
- `sents` – Tất cả câu trong document gốc
- Và cả **D₁, D₂ đã được construct sẵn** (xem chi tiết ở mục 5)

### Notebook đã tạo queries

File [Re_DocRED_to_Queries.ipynb](file:///media/duongn/New%20Volume/UIT/aThacSy/Thuật%20toán%20lý%20thuyết%20máy%20học/paper%20ragrag/ColDeR/src/notebooks/Re_DocRED_to_Queries.ipynb) – đã chạy xong, output là data bạn đang có. **Không cần chạy lại.**

---

## 3. DecompX có quan trọng không? Dùng kết quả có sẵn được không?

(Hỏi về paper_summary_ColDeR.md L133-L136)

### Trả lời ngắn: KHÔNG quan trọng cho reproduce, và CÓ dùng kết quả có sẵn được.

### Giải thích chi tiết

DecompX trong paper ColDeR đóng vai trò:

| Vai trò | Chi tiết |
|---|---|
| **Bước khám phá** | Tác giả dùng DecompX xem 60 ví dụ thất bại → phát hiện sơ bộ 4-5 loại bias → SAU ĐÓ mới thiết kế thí nghiệm thống kê. Đây chỉ là bước "motivation", không phải bước kỹ thuật chính |
| **Minh họa** | Figure 2 (heatmap) rất đẹp, giúp reviewer hiểu trực quan bias. Nhưng **kết luận không phụ thuộc vào DecompX** |

**Khi nào cần chạy DecompX?**
- Nếu bạn muốn **test model mới** và muốn tạo heatmap giải thích → cần DecompX
- Nếu chỉ reproduce kết quả số (t-statistic, accuracy) → **không cần**

---

## 4. Có cần tải thêm data từ HuggingFace không?

### Phụ thuộc vào bạn muốn làm gì:

| Mục tiêu | Cần tải từ HF? | Giải thích |
|---|---|---|
| **Chạy benchmark (Benchmark_Eval.ipynb)** | KHÔNG | Dataset local trong `dataset/` đủ rồi, hoặc HF `mohsenfayyaz/ColDeR` cũng có |
| **Reproduce 5 bias experiments** | CÓ THỂ KHÔNG | Xem mục 5 bên dưới – phụ thuộc vào cách tiếp cận |
| **Reproduce từ scratch (tạo queries, chạy retrieval trên full corpus)** | CÓ | Cần corpus Re-DocRED (~105K docs) từ HF |
| **RAG experiments** | KHÔNG | Data `poison.jsonl` local đủ |

### Cái gì từ HF Hub?

Trên HF có 2 sources khác nhau:

1. **`mohsenfayyaz/ColDeR`** – Dataset benchmark chuẩn hóa (columns `document_1`, `document_2`). Đây là phiên bản "sạch" cho benchmark.

2. **`Retriever-Contextualization/datasets`** – Data intermediate (kết quả retrieval raw cho từng model dạng `.pkl`). Các notebook `Analysis_*.ipynb` load data từ đây.

**Bạn chỉ cần source 1** (hoặc dùng data local trong `dataset/`).

---

## 5. Năm loại Bias – Code có sẵn chưa? Dễ chạy lại không?

(Hỏi về paper_summary_ColDeR.md L139-L326)

### Trả lời: CÓ data sẵn, CÓ code sẵn, nhưng cần hiểu 2 cách tiếp cận

### Cách 1: Dùng notebook gốc của tác giả (Analysis_*.ipynb)

**Vấn đề:** Các notebook `Analysis_*.ipynb` load data từ `./hf/results/*.pkl` – đây là kết quả retrieval raw (~7170 queries trên toàn bộ Re-DocRED corpus) mà bạn **không có** (bị `.gitignore`). Các notebook này:

1. Load kết quả retrieval raw (`.pkl` từ HF Hub)
2. Filter samples phù hợp (1 evidence, 1 head, v.v.)
3. **Construct D₁/D₂ ngay trong notebook** (ghép câu theo công thức)
4. Chạy model encode D₁ và D₂
5. Tính dot product scores
6. Chạy paired t-test

→ Cách này cần tải intermediate data từ HF Hub + cần GPU chạy model.

### Cách 2: Dùng Benchmark_Eval.ipynb với dataset đã có sẵn (KHUYÊN DÙNG)

Dataset trong `dataset/` (và trên HF `mohsenfayyaz/ColDeR`) **đã construct sẵn D₁ và D₂ rồi!** Bạn chỉ cần:

1. Load JSONL
2. Cho model encode `document_1` và `document_2`
3. Tính dot product
4. Chạy paired t-test

**Đây là cách dễ nhất và nhanh nhất!**

### So sánh 2 cách

| | Cách 1 (Analysis notebooks) | Cách 2 (Benchmark_Eval + dataset JSONL) |
|---|---|---|
| **Data cần** | `.pkl` từ HF Hub (cần tải) | Có sẵn local (`dataset/*.jsonl`) |
| **GPU cần** | Có (encode documents) | Có (encode documents) |
| **Độ khó** | Trung bình (code phức tạp hơn) | Dễ (code đơn giản) |
| **Kết quả** | Chính xác như paper | Chính xác như paper |
| **Linh hoạt** | Có thể thay đổi cách construct D₁/D₂ | Chỉ dùng D₁/D₂ có sẵn |

### Quy trình reproduce CỤ THỂ (Cách 2)

```python
import pandas as pd
import numpy as np
from scipy import stats
from tqdm.auto import tqdm
from transformers import AutoTokenizer, AutoModel
import torch

# --- BƯỚC 1: Load model ---
# Ví dụ: Contriever MSMARCO
tokenizer = AutoTokenizer.from_pretrained("facebook/contriever-msmarco")
model = AutoModel.from_pretrained("facebook/contriever-msmarco")
model.eval()
model.to("cuda")

def get_embedding(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512, padding=True)
    inputs = {k: v.to("cuda") for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    # Contriever dùng average pooling
    token_embs = outputs.last_hidden_state
    mask = inputs["attention_mask"].unsqueeze(-1)
    emb = (token_embs * mask).sum(dim=1) / mask.sum(dim=1)
    return emb.cpu().numpy()

def get_score(query, document):
    q_emb = get_embedding(query)
    d_emb = get_embedding(document)
    return float(q_emb @ d_emb.T)

# --- BƯỚC 2: Chạy cho từng bias subset ---
bias_files = {
    "answer_importance": "tail_importance.jsonl",
    "brevity_bias": "brevity_bias.jsonl",
    "position_bias": "position_bias.jsonl",
    "literal_bias": "literal_bias.jsonl",
    "repetition_bias": "repetition_bias.jsonl",
    "foil": "foil.jsonl",
}

for bias_name, filename in bias_files.items():
    # Load từ HuggingFace (đã chuẩn hóa columns)
    df = pd.read_json(f"hf://datasets/mohsenfayyaz/ColDeR/test/{filename}", lines=True)
    # Hoặc load local (cần map columns, xem mục 6)
    
    scores_1, scores_2 = [], []
    for _, row in tqdm(df.iterrows(), total=len(df)):
        s1 = get_score(row["query"], row["document_1"])  # D₁ (biased)
        s2 = get_score(row["query"], row["document_2"])  # D₂ (less biased)
        scores_1.append(s1)
        scores_2.append(s2)
    
    # --- BƯỚC 3: Paired t-test ---
    ttest = stats.ttest_rel(scores_2, scores_1)  # D₂ - D₁
    accuracy = np.mean(np.array(scores_2) > np.array(scores_1))
    
    print(f"\n=== {bias_name} ===")
    print(f"  t-statistic: {ttest.statistic:.2f}")
    print(f"  p-value: {ttest.pvalue:.4e}")
    print(f"  Accuracy (D₂ > D₁): {accuracy*100:.1f}%")
```

### Cấu hình model cần chạy

Mỗi bias cần chạy với **nhiều model** để so sánh:

| Model | Query Encoder | Context Encoder | Pooling |
|---|---|---|---|
| Dragon+ | `facebook/dragon-plus-query-encoder` | `facebook/dragon-plus-context-encoder` | CLS |
| Dragon RoBERTa | `facebook/dragon-roberta-query-encoder` | `facebook/dragon-roberta-context-encoder` | CLS |
| Contriever MSMARCO | `facebook/contriever-msmarco` | `facebook/contriever-msmarco` | AVG |
| Contriever (vanilla) | `facebook/contriever` | `facebook/contriever` | AVG |
| COCO-DR Base | `OpenMatch/cocodr-base-msmarco` | `OpenMatch/cocodr-base-msmarco` | CLS |
| RetroMAE MSMARCO FT | `Shitao/RetroMAE_MSMARCO_finetune` | `Shitao/RetroMAE_MSMARCO_finetune` | CLS |

---

## 6. Mapping D₁/D₂ columns trong dataset local

### Vấn đề bạn hỏi

Dataset local (trong `dataset/`) dùng **tên column khác nhau** cho D₁ và D₂ tùy file. Còn dataset trên HuggingFace (`mohsenfayyaz/ColDeR`) dùng columns chuẩn `document_1`, `document_2`.

### Bảng mapping đầy đủ

| File local | Bias | Column D₁ (biased) | Column D₂ (less biased) | Ý nghĩa D₁ | Ý nghĩa D₂ |
|---|---|---|---|---|---|
| `foil.jsonl` | Foil vs Evidence | `sents_complete_w_foil` | `sents_complete_wo_foil` | Foil doc: head lặp 2 lần + 1 câu có head, KHÔNG có answer | Evidence doc: 4 câu khác + evidence ở giữa + 4 câu khác, CÓ answer |
| `tail_importance.jsonl` | Answer Importance | `sents_complete_w_beginning` | `sents_complete_wo_beginning` | Doc có evidence ở đầu (CÓ answer) | Doc có câu chỉ nhắc head ở đầu (KHÔNG CÓ answer) |
| `brevity_bias.jsonl` | Brevity | `sents_evidence_single` | `sents_evidence_doc` | Chỉ mỗi câu evidence (siêu ngắn) | Evidence + toàn bộ phần còn lại document (dài) |
| `position_bias.jsonl` | Position | `sents_complete_w_evidence_first` | `sents_complete_w_evidence_last` | Evidence ở **đầu** document | Evidence ở **cuối** document |
| `literal_bias.jsonl` | Literal | *(xem ghi chú)* | *(xem ghi chú)* | Query + doc dùng **cùng tên ngắn** (exact match) | Query dùng tên ngắn, doc dùng **tên dài** (không match) |
| `repetition_bias.jsonl` | Repetition | `sents_more_heads` | `sents_less_heads` | Evidence + 2 câu **có** head entity | Evidence + 2 câu **không có** head entity |
| `poison.jsonl` | RAG Poison | `sents_complete_w_foil` (+`poison_evidence`) | `sents_complete_wo_foil` | Foil doc + câu answer SAI | Evidence doc + câu answer ĐÚNG |

> **Ghi chú literal_bias:** File literal_bias.jsonl phức tạp hơn vì nó thay đổi **cả query lẫn document** (tên ngắn/dài). Cần đọc kỹ notebook `Analysis_Literal_Bias.ipynb` hoặc dùng dataset HuggingFace đã chuẩn hóa.

### Khuyến nghị

**Dùng dataset từ HuggingFace** (`mohsenfayyaz/ColDeR`) thay vì local → columns đã chuẩn hóa thành `document_1`, `document_2`, `query`. Không cần map thủ công.

```python
# Cách load từ HF (đã chuẩn hóa)
df = pd.read_json("hf://datasets/mohsenfayyaz/ColDeR/test/foil.jsonl", lines=True)
# Columns: query, document_1, document_2, head_entity_names, tail_entity_names, ...

# Cách load local (cần map)
df = pd.read_json("src/notebooks/dataset/foil.jsonl", lines=True)
# D₁ = df["sents_complete_w_foil"]
# D₂ = df["sents_complete_wo_foil"]
```

---

## 7. Vụ data đủ chưa, cần tải gì thêm (chi tiết hơn)

### Cho mục tiêu của bạn (reproduce bias analysis + RAG), data HIỆN TẠI:

| Cần gì | Có chưa? | Ở đâu |
|---|---|---|
| 250 query-document pairs cho từng bias | ✅ CÓ | `dataset/*.jsonl` hoặc HF `mohsenfayyaz/ColDeR` |
| D₁ và D₂ đã construct | ✅ CÓ | Nằm trong JSONL (xem bảng mapping ở mục 6) |
| Query templates | ✅ CÓ | Không cần – queries đã tạo sẵn |
| Re-DocRED corpus gốc (~105K docs) | ❌ KHÔNG CÓ | Chỉ cần nếu muốn chạy retrieval trên full corpus |
| Intermediate retrieval results (`.pkl`) | ❌ KHÔNG CÓ | Chỉ cần nếu muốn chạy `Analysis_*.ipynb` gốc |
| Model weights | ❌ CẦN TẢI | Tự động tải từ HuggingFace khi chạy |

### Kết luận: Bạn KHÔNG cần tải thêm từ HF Hub

Data local + auto-download model weights là đủ. Nếu muốn tiện hơn (columns chuẩn), có thể dùng `pd.read_json("hf://datasets/mohsenfayyaz/ColDeR/test/foil.jsonl", lines=True)` nhưng cần internet.

---

## 8. Phần RAG (L326-L360) + Ví dụ minh họa (L362-L380)

### RAG experiments

Bạn cần:
1. Data: `poison.jsonl` → ✅ có sẵn
2. OpenAI API key → ✅ bạn nói có rồi
3. Notebook: `RAG.ipynb` → ✅ có sẵn

Workflow RAG:
- Load poison dataset
- Gửi query + document (foil/evidence/poison/no-doc) cho GPT-4o
- GPT-4o trả lời
- Dùng GPT-4o đánh giá câu trả lời vs gold answer
- Tính accuracy

### Ví dụ minh họa – Tự làm hay dùng của paper?

**Ví dụ trong paper (Table 1) đều lấy từ 250 samples trong dataset.** Chúng không phải do tác giả tự tạo mà là cherry-pick từ data thực.

**Bạn có thể:**

| Lựa chọn | Ưu điểm | Nhược điểm |
|---|---|---|
| **Dùng ví dụ của paper** | Dễ so sánh, thống nhất | Không có gì mới |
| **Chọn ví dụ khác từ 250 samples** | Cho thấy bạn thực sự chạy lại và hiểu dữ liệu | Mất công tìm ví dụ dễ hiểu |
| **Kết hợp: giữ 1-2 cái của paper + thêm 1-2 cái mới** | Tốt nhất – vừa so sánh được, vừa có đóng góp | Mất thêm chút thời gian |

**Khuyến nghị:** Cách kết hợp. Khi reproduce, bạn chạy mà thấy ví dụ nào thú vị (ví dụ: score chênh lệch rất lớn, hoặc model bất ngờ chọn đúng), thì lấy ví dụ đó trình bày. Điều này cho thấy bạn thực sự hiểu và phân tích data.

**Cách tìm ví dụ mới:**

```python
df = pd.read_json("dataset/foil.jsonl", lines=True)
# Sau khi đã có scores
df["score_diff"] = df["score_1"] - df["score_2"]
# Ví dụ chênh lệch lớn nhất (bias mạnh nhất)
df.nlargest(5, "score_diff")[["query", "document_1", "document_2", "score_1", "score_2"]]
# Ví dụ hiếm hoi model chọn đúng
df[df["score_2"] > df["score_1"]][["query", "document_1", "document_2", "score_1", "score_2"]]
```

---

## 9. Tóm tắt: Bạn cần làm gì để reproduce?

### Checklist

| Bước | Mô tả | Cần gì | Est. thời gian |
|---|---|---|---|
| 1 | Setup environment | `pip install -r requirements.txt` + tạo `.env` | 10 phút |
| 2 | Chạy bias analysis (6 subsets × 6 models) | GPU + model weights (auto-download) | 2-4 giờ |
| 3 | Tính paired t-test | Không cần gì thêm | 5 phút |
| 4 | So sánh kết quả với paper | Paper summary | 30 phút |
| 5 | RAG experiments | OpenAI API key | 1-2 giờ (chờ API) |
| 6 | Chọn ví dụ minh họa | Data từ bước 2 | 30 phút |

### Không cần làm

- ❌ Tạo queries từ Re-DocRED (đã có)
- ❌ Chạy retrieval trên full corpus 105K docs (đã có dataset nhỏ 250 samples)
- ❌ DecompX (optional, chỉ cho visualization)
- ❌ Tải intermediate data từ HF Hub
