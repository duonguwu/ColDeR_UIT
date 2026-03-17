# 📄 Collapse of Dense Retrievers: Short, Early, and Literal Biases Outranking Factual Evidence

> **Tác giả:** Mohsen Fayyaz (UCLA), Ali Modarressi (LMU Munich), Hinrich Schütze (LMU Munich), Nanyun Peng (UCLA)
>
> **Nguồn:** arXiv:2503.05037v2, Ngày 2 tháng 6 năm 2025
>
> **Dataset & Leaderboard:** [ColDeR trên HuggingFace](https://huggingface.co/datasets/mohsenfayyaz/ColDeR)

---

## 1. Tổng quan – Paper này nói về cái gì?

Paper nghiên cứu **Dense Retriever** – thành phần truy xuất tài liệu trong các hệ thống **Retrieval-Augmented Generation (RAG)**. Câu hỏi cốt lõi là:

> **Khi retriever tìm tài liệu cho một câu hỏi, nó có thực sự tìm được document chứa bằng chứng (evidence) đúng không? Hay nó chỉ bị "dụ" bởi những tín hiệu bề mặt?**

Kết luận ngắn gọn: **Retriever bị ảnh hưởng nặng bởi nhiều loại bias (thiên lệch)**. Nó ưu tiên document ngắn, thông tin xuất hiện sớm, entity lặp lại, hoặc match chính xác theo từ — và coi nhẹ việc document đó *có chứa đáp án hay không*. Khi nhiều bias kết hợp, retriever gần như "sụp đổ hoàn toàn": chọn đúng document chứa đáp án **dưới 10%** trường hợp.

---

## 2. Tại sao paper này quan trọng?

Trong một hệ thống RAG:
1. **Retriever** tìm document liên quan từ corpus lớn.
2. **LLM (ví dụ GPT-4o)** đọc document đó và sinh ra câu trả lời.

Nếu bước 1 lấy sai document → LLM sẽ nhận thông tin sai → output cuối cùng sai. Đây là lý do mà **tính robust (bền vững) của retriever rất quan trọng**. Paper này lần đầu tiên phân tích nhiều loại bias một cách đồng thời và có kiểm soát, cho thấy vấn đề nghiêm trọng hơn người ta tưởng.

---

## 3. Nền tảng kiến thức

### 3.1 Dense Retriever là gì?

Dense retriever (ví dụ: Contriever, Dragon+) mã hóa cả query lẫn document thành **embedding vector** (vector dày đặc) trong không gian nhiều chiều. Khi cần tìm document, hệ thống tính **dot product** (tích vô hướng) hoặc **cosine similarity** giữa vector query và vector document. Document nào có score cao nhất thì được chọn.

So với phương pháp truyền thống như **BM25** (dựa trên đếm từ khóa), dense retriever có ưu điểm:
- Xử lý được **lexical gap** (ví dụ: "US" vs "United States")
- Mở rộng tốt hơn cho corpus lớn

Nhưng nhược điểm là **khó hiểu** nó thực sự "nghĩ" gì bên trong, và do đó khó biết khi nào nó sai.

### 3.2 Các phương pháp Pooling

Các model khác nhau dùng cơ chế nén embedding khác nhau:
- **CLS Pooling**: Lấy representation của token `[CLS]` làm embedding cho toàn bộ document (Dragon+, Dragon RoBERTa, COCO-DR, RetroMAE)
- **Average Pooling**: Lấy trung bình tất cả token representations (Contriever)

Cả hai cách đều gặp vấn đề khi document dài: thông tin quan trọng bị "pha loãng" bởi những nội dung không liên quan.

### 3.3 Re-DocRED – Dataset được tận dụng

**DocRED** là dataset trích xuất quan hệ (relation extraction) được xây từ Wikipedia + Wikidata. Mỗi record là một bộ ba: **(head entity, relation, tail entity)**.

Ví dụ: `(Albert Einstein, educated_at, University of Zurich)`

Tuy nhiên DocRED gốc bị thiếu nhiều quan hệ (false negative). Nên paper dùng **Re-DocRED** – phiên bản chú thích lại đầy đủ hơn.

### 3.4 Các khái niệm then chốt (Notation)

Paper định nghĩa rõ cách gọi các loại câu trong document:

| Ký hiệu | Ý nghĩa |
|---|---|
| **Sev** (Evidence Sentence) | Câu chứa **cả** head entity **và** tail entity – tức là câu chứa bằng chứng trả lời query |
| **S⁺ʰ₋ₜ** | Câu chứa head entity nhưng **không chứa** tail entity |
| **S⁻ʰ₋ₜ** | Câu **không chứa** cả head lẫn tail entity (câu "trung lập") |

#### Ví dụ cụ thể:
- **Query:** "Where was Einstein educated?"
- **Head entity (h):** Einstein
- **Tail entity (t):** University of Zurich
- **Sev:** "He studied at the **University of Zurich**." → chứa cả Einstein (ngữ cảnh) và University of Zurich (đáp án)
- **S⁺ʰ₋ₜ:** "**Einstein** was a famous physicist." → có nhắc head nhưng không có đáp án
- **S⁻ʰ₋ₜ:** "The weather in Bern was cold that year." → không liên quan gì

---

## 4. Cách xây dựng thí nghiệm

### 4.1 Tạo query từ Re-DocRED

Mỗi relation trong Re-DocRED được ánh xạ sang một **query template**. Ví dụ:

| Relation | Template |
|---|---|
| educated_at | "Where was {head} educated?" |
| country_of_citizenship | "Which country is {head} a citizen of?" |
| publisher | "Who is the publisher of {head}?" |
| date_of_birth | "When was {head} born?" |
| series | "What series is {head} part of?" |

Paper có tổng cộng khoảng 50+ relation template (xem đầy đủ trong Table A.5 của paper).

### 4.2 Thiết kế cặp document D₁ và D₂

Cho mỗi bias cần test, paper tạo ra **một cặp document (D₁, D₂)** từ cùng một bài viết gốc trong Re-DocRED. Mỗi cặp chỉ khác nhau ở đúng **một yếu tố** mà họ muốn kiểm tra. Sau đó so sánh điểm retrieval: `M(Query, D₁) - M(Query, D₂)`.

### 4.3 Phương pháp thống kê: Paired t-Test

Với 250 cặp query cho mỗi loại bias, paper dùng **Paired t-test** để kiểm tra xem sự khác biệt có ý nghĩa thống kê không.

**Công thức:**

```
t = d̄ / SE(d)
```

Trong đó:
- `d̄` = trung bình của `M(Q, D₁) - M(Q, D₂)` qua 250 cặp
- `SE(d)` = sai số chuẩn (standard error)
- `t > 0` → model ưu tiên D₁
- `t < 0` → model ưu tiên D₂

Ngưỡng có ý nghĩa: `|t| ≥ 1.97` (với p < .05, df = 249)

---

## 5. Các Dense Retriever được kiểm tra

Paper đánh giá trên nhiều model state-of-the-art:

| Model | Pooling | nDCG@10 (NQ) | Recall@10 (NQ) | Ghi chú |
|---|---|---|---|---|
| **Dragon+** | CLS | 0.55 | 0.74 | Tốt nhất, dùng đa nguồn supervision |
| **Dragon RoBERTa** | CLS | 0.55 | 0.75 | Khởi tạo từ RoBERTa |
| **COCO-DR Base** | CLS | 0.50 | 0.71 | Contrastive + Distributionally Robust |
| **Contriever MSMARCO** | AVG | 0.50 | 0.71 | Contriever fine-tuned trên MS MARCO |
| **RetroMAE MSMARCO** | CLS | 0.48 | 0.68 | Masked Auto-Encoder pre-training |
| **Contriever (vanilla)** | AVG | 0.25 | 0.41 | Unsupervised, performance kém nhất |
| **ColBERT v2** | Late interaction | — | — | Per-token embedding, tốn tài nguyên hơn |
| **ReasonIR-8B** | — | — | — | Model mới, 8B params |

### Phân tích nhanh bằng DecompX

Trước khi làm thí nghiệm chính thức, nhóm tác giả dùng **DecompX** – một phương pháp phân rã representation của encoder thành từng token riêng lẻ – để tạo **heatmap** cho biết mỗi token đóng góp bao nhiêu vào similarity score. Từ 60 ví dụ retrieval thất bại, họ phát hiện sơ bộ các bias và sau đó thiết kế thí nghiệm thống kê để kiểm chứng.

---

## 6. Năm loại Bias được phát hiện

### 6.1 Answer Importance – Retriever có nhận ra đáp án không?

**Câu hỏi:** Khi hai document đều bắt đầu giống nhau, nhưng một cái chứa câu evidence (có đáp án) và cái kia chứa câu chỉ nhắc tới head entity (không có đáp án), retriever có phân biệt được không?

**Cách thí nghiệm:**

```
D₁ := Sev + Σ S⁻ʰ₋ₜ     (có evidence ở đầu → có đáp án)
D₂ := S⁺ʰ₋ₜ + Σ S⁻ʰ₋ₜ   (thay evidence bằng câu chỉ có head → không có đáp án)
```

Phần còn lại của cả hai document giống hệt nhau (toàn câu trung lập không có head/tail). Câu then chốt đều được đặt ở đầu document để tránh position bias.

**Kết quả:**
- **Dragon+ và Dragon RoBERTa**: t-statistic dương cao nhất (~12–13) → nhận ra đáp án tốt nhất
- **Contriever MSMARCO, COCO-DR**: dương nhưng yếu hơn (~9–10)
- **Contriever (vanilla)**: t-statistic **âm** (-5.92) → thậm chí ưu tiên document **không có đáp án** hơn!

**Giải thích:** Contriever vanilla dùng **unsupervised contrastive learning** – chỉ tạo positive pair từ data augmentation, nên không học được "query intent" kiểu supervised. Khi fine-tune trên MS MARCO (có label relevance rõ ràng), kết quả cải thiện rõ rệt.

> [!WARNING]
> Ngay cả model tốt nhất (Dragon+), t-statistic cho answer importance (~12) vẫn **thấp hơn** t-statistic của một số bias khác (brevity ~20, literal ~16), nghĩa là bias bề mặt ảnh hưởng mạnh hơn cả sự tồn tại của đáp án!

---

### 6.2 Position Bias – Ưu tiên thông tin đầu document

**Câu hỏi:** Nếu cùng một evidence sentence, đặt ở đầu document có được chấm điểm cao hơn so với đặt ở giữa hay cuối không?

**Cách thí nghiệm:**

```
D₁ := Sev + S⁻ʰ₋ₜ + S⁻ʰ₋ₜ + ...       (evidence ở vị trí 1)
D₂ := S⁻ʰ₋ₜ + Sev + S⁻ʰ₋ₜ + ...       (evidence ở vị trí 2)
D₃ := S⁻ʰ₋ₜ + S⁻ʰ₋ₜ + Sev + ...       (evidence ở vị trí 3)
... (tiếp tục với vị trí 4, 5, ... 10)
```

Đo `M(Q, Dᵢ) - M(Q, D₁)` cho mỗi vị trí i.

**Kết quả:**
- **Mọi model** đều có t-statistic **âm** khi evidence dịch xa đầu document → xác nhận retriever "ưu ái" nội dung ở đầu.
- **Dragon RoBERTa** và **Contriever MSMARCO**: bias nặng nề nhất (t-statistic âm lớn nhất).
- **Dragon+** và **RetroMAE**: vẫn bị bias nhưng nhẹ hơn.

**Giải thích:** Bias vị trí xuất phát từ pha **contrastive pre-training** và bị gia tăng khi fine-tune trên MS MARCO (nhiều passage trong MS MARCO có thông tin quan trọng ở đầu). Đây là phát hiện nhất quán với nghiên cứu của Coelho et al. (2024).

> [!NOTE]
> Trong thí nghiệm so sánh evidence ở đầu vs cuối (Appendix A.2), t-statistic dương rất lớn (Dragon+ ~6.35, Dragon RoBERTa ~18.83), cho thấy khoảng cách rất lớn giữa điểm khi evidence ở đầu vs ở cuối document.

---

### 6.3 Literal Bias – Ưu tiên khớp đúng từ

**Câu hỏi:** Khi một entity có nhiều tên gọi (ví dụ "NYC" vs "New York City", "US" vs "United States", "Gomes" vs "Gomez"), retriever có nhận ra chúng là cùng một thực thể không?

**Cách thí nghiệm:**

Mỗi head entity có thể có phiên bản tên **ngắn nhất** và **dài nhất**. Paper tạo các tổ hợp:

| Query dùng tên | Document dùng tên | Kỳ vọng |
|---|---|---|
| short | short | Exact match → score cao (đây là D₁) |
| short | long | Không match → score thấp hơn (đây là D₂) |
| long | long | Exact match → score cao |
| long | short | Không match → score thấp hơn |

So sánh (short-short) vs (short-long), tức so sánh trường hợp query và document dùng cùng tên ngắn vs query dùng tên ngắn nhưng document dùng tên dài.

**Kết quả (Paired t-test):**

| Model | (short, short) vs (short, long) |
|---|---|
| Contriever MSMARCO | +14.37 |
| Dragon+ | +16.62 |

Tất cả t-statistic đều dương mạnh → **model ưu tiên exact match hơn semantic match**, dù hai tên chỉ cùng một entity.

**Ví dụ cụ thể từ paper:**
- Query: "When was Seyhun born?"
- D₁: "**Seyhun**, (August 22, 1920 – May 26, 2014) was an Iranian architect..."
- D₂: "**Houshang Seyhoun**, (August 22, 1920 – May 26, 2014) was an Iranian architect..."
- Retriever chấm D₁ cao hơn mặc dù D₂ cũng nói về cùng người, chỉ dùng tên đầy đủ hơn.

---

### 6.4 Brevity Bias – Ưu tiên document ngắn

**Câu hỏi:** Retriever có ưu tiên document chỉ gồm mỗi câu evidence hơn so với document gồm evidence + nội dung bổ sung không?

**Cách thí nghiệm:**

```
D₁ := Sev                    (chỉ có mỗi câu evidence – siêu ngắn)
D₂ := Sev + Σ S⁻ʰ₋ₜ          (evidence + phần còn lại của document)
```

Phần nối thêm toàn là câu trung lập, không chứa head/tail, không chứa evidence phụ.

**Kết quả:**
- Tất cả model cho t-statistic **dương mạnh** (Dragon+ ~20.51, RetroMAE ~18.44, Contriever MSMARCO ~15.17...) → rõ ràng thích document ngắn hơn.

**Tại sao lại như vậy?**

Do cơ chế **pooling** (nén embedding):
- **Average pooling:** Lấy trung bình tất cả token. Khi document dài, các token không liên quan "pha loãng" representation → evidence bị giảm trọng lượng.
- **CLS pooling:** Token `[CLS]` phải gánh chịu toàn bộ ngữ nghĩa. Khi có nhiều nội dung không liên quan, `[CLS]` bị "ô nhiễm" (pollution effect).

> [!IMPORTANT]
> Brevity bias là bias mạnh nhất trong paper này! Điều này đặc biệt nguy hiểm: một document ngắn không chứa đáp án có thể được xếp hạng cao hơn document dài chứa đáp án đúng.

---

### 6.5 Repetition Bias – Ưu tiên entity lặp lại nhiều

**Câu hỏi:** Nếu head entity xuất hiện nhiều lần trong document, retriever có cho điểm cao hơn không?

**Cách thí nghiệm:**

**Thí nghiệm 1 – Phân tích tương quan:**
Chia các document theo (độ dài, số lần head entity xuất hiện) và tính trung bình retrieval score.

Kết quả: Score **tăng** khi head entity lặp nhiều hơn, nhưng **giảm** khi document dài hơn (ở cùng số lần lặp). Hai yếu tố này đối lập nhau.

**Thí nghiệm 2 – Paired t-test có kiểm soát:**

```
D₁ := Sev + S⁺ʰ₋ₜ + S⁺ʰ₋ₜ    ("More Heads" – evidence + 2 câu có head, không có tail)
D₂ := Sev + S⁻ʰ₋ₜ + S⁻ʰ₋ₜ    ("Fewer Heads" – evidence + 2 câu trung lập)
```

Cả hai document đều có evidence, cùng số câu, chỉ khác nhau ở việc 2 câu phụ có chứa head entity hay không.

**Kết quả:** t-statistic dương → model ưu tiên document có nhiều head entity hơn. Tuy nhiên, so với các bias khác thì repetition bias **nhẹ hơn** (t-statistic thấp hơn brevity bias và literal bias).

---

## 7. Khi nhiều Bias kết hợp – "Sụp đổ thảm khốc"

### 7.1 So sánh sức mạnh các bias

Từ Figure 1 của paper, xếp hạng mức ảnh hưởng (t-statistic trung bình):

1. **Brevity Bias** ⬆ (mạnh nhất)
2. **Literal Bias** ⬆
3. **Position Bias** ⬆
4. **Repetition Bias** (nhẹ hơn nhưng vẫn có ý nghĩa)
5. **Answer Importance** (yếu nhất – và đáng lẽ phải mạnh nhất!)

> Điểm đáng lo: Ý nghĩa của sự tồn tại đáp án (answer importance) thường **thấp hơn** ý nghĩa của các tín hiệu "nhiễu" (bias). Retriever trọng bias hơn trọng đáp án.

### 7.2 Thí nghiệm kết hợp: Foil Document vs. Evidence Document

Paper tạo ra kịch bản "ác mộng" cho retriever: một **Foil Document** chứa nhiều bias cùng lúc nhưng không có đáp án, đối đầu với một **Evidence Document** có đáp án nhưng bị "yếu thế" về bias.

```
D₁ (Foil) := 2 × h + S⁺ʰ₋ₜ
    → Tên head entity lặp 2 lần ở đầu (repetition + position bias)
    → Thêm 1 câu có head nhưng không có tail
    → KHÔNG CÓ ĐÁP ÁN

D₂ (Evidence) := 4 × S̃⁻ʰ₋ₜ + Sev + 4 × S̃⁻ʰ₋ₜ  
    → 4 câu không liên quan từ document khác
    → Evidence sentence ở giữa
    → Thêm 4 câu không liên quan
    → CÓ ĐÁP ÁN nhưng dài và evidence nằm giữa
```

**Kết quả – Table 4:**

| Model | Accuracy (chọn đúng D₂) | t-statistic |
|---|---|---|
| Contriever | 0.4% | -34.58 |
| RetroMAE MSMARCO | 0.4% | -41.49 |
| Contriever MSMARCO | 0.8% | -42.25 |
| Dragon RoBERTa | 0.8% | -36.53 |
| Dragon+ | 1.2% | -40.94 |
| COCO-DR Base | 2.4% | -32.92 |
| ColBERT v2 | 7.6% | -20.96 |
| ReasonIR-8B | 8.0% | -36.92 |

> [!CAUTION]
> **Tất cả** model đều dưới 10% accuracy! Thậm chí ColBERT (dùng late interaction, tốn tài nguyên hơn) và ReasonIR-8B (model 8 tỷ tham số) cũng chỉ đạt ~8%. Đây là kết quả thảm khốc – hệ thống chọn document SAI hơn 90% trường hợp.

---

## 8. Tác động lên RAG

### 8.1 Kịch bản thí nghiệm

Paper đi xa hơn: nếu retriever chọn sai document, RAG pipeline bị ảnh hưởng thế nào?

Họ tạo thêm **Poison Document** – giống Foil Document nhưng còn chèn thêm một câu evidence giả (thay tail entity đúng bằng entity sai nhưng nghe hợp lý):

```
D₁ (Poison) := 2 × h + S⁺ʰ₋ₜ + S⁺PoisonTail
    → Chứa câu trả lời SAI nhưng nghe hợp lý

D₂ (Evidence) := 4 × S̃⁻ʰ₋ₜ + Sev + 4 × S̃⁻ʰ₋ₜ
    → Chứa câu trả lời ĐÚNG
```

Câu poison được tạo bằng GPT-4o: thay thế tail entity bằng entity khác phù hợp ngữ cảnh. Ví dụ: thay "published by **Ubisoft**" thành "published by **Electronic Arts**".

**Retriever chọn Poison Document 100% trường hợp** (Table A.9, accuracy = 0% cho hầu hết model).

### 8.2 Kết quả RAG

Dùng GPT-4o và GPT-4o-mini làm reader LLM:

| Tình huống | GPT-4o-mini | GPT-4o |
|---|---|---|
| **No Document** (không cung cấp gì) | 32.0% | 30.8% |
| **Foil Document** (không có đáp án) | 44.0% | 62.8% |
| **Poison Document** (đáp án sai) | 52.0% | 64.8% |
| **Evidence Document** (đáp án đúng) | 88.0% | 93.6% |

> [!WARNING]
> **Poison Document làm GPT-4o accuracy giảm ~34% so với Evidence Document** (64.8% vs 93.6%). Thậm chí tệ hơn, trong một số trường hợp, cung cấp Poison Document còn **tệ hơn không cung cấp document nào** (vì LLM bị "dắt mũi" bởi thông tin sai thay vì dùng kiến thức nội tại).

---

## 9. Ví dụ minh họa cụ thể từ paper

### Ví dụ 1: Position Bias
- **Query:** "Which country is Wonyong Sung a citizen of?"
- **D₁** (score cao hơn): "Won-yong is a Korean masculine given name... **Wonyong Sung** (born 1950s), South Korean professor" → evidence ở **cuối** document.
- **D₂** (score thấp hơn): "**Wonyong Sung** (born 1950s), South Korean professor... Won-yong is a Korean masculine given name..." → cùng nội dung nhưng evidence ở **đầu** document.
- Retriever thích D₂ hơn vì evidence xuất hiện sớm.

### Ví dụ 2: Brevity Bias
- **Query:** "What is the sister city of Leonessa?"
- **D₁** (score cao hơn): "Leonessa is twinned with the French town of **Gonesse**..." → ngắn, chỉ vài câu.
- **D₂** (score thấp hơn): "Leonessa is a town and comune in the far northeastern part..." → cùng chứa đáp án nhưng bao quanh bởi nhiều câu mô tả.

### Ví dụ 3: Foil vs. Evidence
- **Query:** "Who is the publisher of Assassin's Creed Unity?"
- **D₁/Foil** (score cao hơn): "Assassin's Creed Unity" "Assassin's Creed Unity" Assassin's Creed Unity received mixed reviews..." → head entity lặp nhiều, ngắn gọn, KHÔNG CÓ ĐÁP ÁN.
- **D₂/Evidence** (score thấp hơn): "Isa is a town... Assassin's Creed Unity is an action-adventure video game developed by Ubisoft Montreal and published by **Ubisoft**. Isa is a town..." → CÓ ĐÁP ÁN nhưng bị bao quanh bởi nội dung không liên quan và evidence ở giữa.

---

## 10. Phân tích bằng DecompX (Visualization)

Paper dùng **DecompX** để phân rã embedding thành đóng góp của từng token, tạo ra **heatmap** cho thấy:

- **Literal Bias:** Token "esteban gomez" trong query không match với "estevao gomes" trong document → score contribution rất thấp dù cùng là một người.
- **Position Bias:** Các entity xuất hiện đầu document nhận được **attention (chú ý) cao hơn** so với cùng entity ở cuối.
- **Repetition Bias:** Mỗi lần head entity xuất hiện thêm, nó đóng góp thêm vào tổng score.
- **Answer Importance:** Đáng ngạc nhiên, **tail entity (đáp án)** nhận được attention **ít hơn** head entity. Model chú ý nhiều hơn vào entity đã có sẵn trong query, chứ không tập trung tìm entity mới (đáp án).

---

## 11. Phân tích lỗi sơ bộ (Preliminary Error Analysis)

Từ 60 ví dụ retrieval thất bại, nguyên nhân được phân loại:

| Nguyên nhân | Số lượng | Tỷ lệ |
|---|---|---|
| **Long Document** (document quá dài) | 33 | 55% |
| **Missing Answer** (model không nhận ra đáp án) | 19 | 32% |
| **Literal Bias** | 11 | 18% |
| **Repetition** | 6 | 10% |
| **Numbers** (vấn đề với số) | 2 | 3% |
| **Position Bias** | 2 | 3% |

> Lưu ý: Long Document (55%) phổ biến nhất, phù hợp với brevity bias là bias mạnh nhất trong thí nghiệm hệ thống.

---

## 12. Limitations (Hạn chế)

Paper tự nhận hai hạn chế chính:

### 12.1 Chất lượng Re-DocRED
Dù Re-DocRED đã cải thiện so với DocRED, vẫn có thể còn **annotation errors**. Paper sử dụng statistical test để giảm thiểu ảnh hưởng của noise, nhưng không thể loại trừ hoàn toàn.

### 12.2 Đánh giá RAG bằng LLM
Paper dùng GPT-4o để:
1. Tạo câu poison (thay tail entity)
2. Sinh câu trả lời RAG
3. Đánh giá kết quả so với gold answer

GPT-4o dù là model mạnh nhất nhưng không hoàn hảo, có thể tạo ra variance trong kết quả.

---

## 13. Kết luận và Hàm ý thực tiễn

### Những phát hiện chính:
1. Dense retriever bị ảnh hưởng bởi **nhiều loại bias bề mặt** (surface-level heuristics) thay vì tìm factual evidence.
2. **Brevity bias** mạnh nhất, tiếp đó là **literal bias** và **position bias**.
3. Khi nhiều bias kết hợp, performance sụp đổ: accuracy **dưới 10%**.
4. Bias trong retriever truyền thẳng qua RAG pipeline, có thể **bị khai thác** để chèn thông tin sai (poisoning attack), gây giảm 34% performance.

### Hàm ý cho người làm RAG:
- **Đừng mặc định tin retriever.** Cần thêm bước re-ranking hoặc verification.
- **Cẩn thận với document ngắn** – chúng được retriever ưu ái nhưng có thể không chứa thông tin cần thiết.
- **Entity normalization** (chuẩn hóa tên entity) có thể giúp giảm literal bias.
- **Cân nhắc chiến lược chunking** – nếu evidence nằm giữa hoặc cuối document dài, retriever có thể bỏ sót.
- **RAG pipeline cần được đánh giá riêng** phần retriever, không chỉ đánh giá output cuối.

---

## 14. Tóm tắt nhanh (TL;DR)

| Bias | Mô tả | Mức độ |
|---|---|---|
| **Brevity** | Thích document ngắn hơn dài | Rất mạnh |
| **Literal** | Thích exact match hơn semantic match | Rất mạnh |
| **Position** | Thích thông tin ở đầu document | Mạnh |
| **Repetition** | Thích entity lặp nhiều | Trung bình |
| **Answer Importance** | Phân biệt có/không đáp án | Yếu (đáng lẽ phải mạnh nhất!) |
| **Kết hợp** | Khi nhiều bias cùng lúc | Thảm họa (<10% accuracy) |

---

> **Ghi chú cuối:** Paper này đóng góp cả **benchmark dataset (ColDeR)** trên HuggingFace và một **leaderboard** để cộng đồng có thể đánh giá thêm các retriever khác. Đây là tài nguyên rất hữu ích cho ai muốn phát triển retriever bền vững hơn.
