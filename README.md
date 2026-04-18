<p align="center">
  <a href="https://www.uit.edu.vn/" title="Trường Đại học Công nghệ Thông tin" style="border: none;">
    <img src="https://i.imgur.com/WmMnSRt.png" alt="Trường Đại học Công nghệ Thông tin | University of Information Technology">
  </a>
</p>

<h1 align="center"><b>Thuật toán và lý thuyết máy học - CS2229.CH202 - UIT</b></h1>

## Giới thiệu môn
-    **Tên môn học:** Thuật toán và lý thuyết máy học 
-    **Mã môn học:** CS2229
-    **Mã lớp:** CS2229.CH202
-    **Năm học:** 2025 - 2026
-    **Giảng viên:** Lương Ngọc Hoàng
-    **Email Giảng viên:** hoangln@uit.edu.vn

## Thông tin nhóm 04
| STT | MSSV     | Họ và Tên         | GitHub                           | Email                  |
| :-- | :------- | :---------------- | :------------------------------- | :--------------------- |
| 1   | 250101084 | Nguyễn Dương      | https://github.com/duonguwu      | 250101084@grad.uit.edu.vn |
| 2   | 250101080 | Nguyễn Minh Chiến   |      | 250101080@grad.uit.edu.vn |
| 3   | 250201047 | Nguyễn Hải Đăng   |      | 250201047@grad.uit.edu.vn |
| 4   | 250101049 | Trần Thảo Nguyên   |      | 250101049@grad.uit.edu.vn |


## Đề tài: Nghiên cứu và Reproduce Paper "Collapse of Dense Retrievers"

### Giới thiệu

Đề tài nghiên cứu paper **"Collapse of Dense Retrievers: Short, Early, and Literal Biases Outranking Factual Evidence"** (ACL 2025) của Mohsen Fayyaz et al. Paper phân tích các **bias (thiên lệch)** trong Dense Retriever – thành phần truy xuất tài liệu trong hệ thống **Retrieval-Augmented Generation (RAG)**.

> **Link paper gốc:** [arXiv:2503.05037](https://arxiv.org/abs/2503.05037)
>
> **Link repo nhóm:** [duonguwu/ColDeR_UIT](https://github.com/duonguwu/ColDeR_UIT)

### Nội dung nghiên cứu

Nhóm thực hiện:
1. **Nghiên cứu paper** – Phân tích và hiểu phương pháp luận, thiết kế thí nghiệm, kết quả của paper gốc
2. **Xây dựng dataset** – Tạo bộ dữ liệu thí nghiệm có kiểm soát từ Re-DocRED, thiết kế các cặp document (D₁, D₂) để kiểm tra từng loại bias
3. **Reproduce kết quả** – Chạy lại các thí nghiệm trên 6 dense retriever models (Contriever, Dragon+, Dragon RoBERTa, COCO-DR, RetroMAE, Contriever MSMARCO) và 3 model bổ sung
4. **Phân tích 5 loại bias** – Answer Importance, Position Bias, Literal Bias, Brevity Bias, Repetition Bias
5. **Thí nghiệm RAG** – Đánh giá tác động của retriever bias lên RAG pipeline sử dụng GPT-4o hoặc Gemini Flash 3.0

### Kết quả chính của paper

Paper phát hiện dense retriever bị ảnh hưởng nặng bởi các bias bề mặt:

| Bias | Mô tả | Mức độ |
|---|---|---|
| **Brevity** | Thích document ngắn hơn dài | Rất mạnh |
| **Literal** | Thích exact match hơn semantic match | Rất mạnh |
| **Position** | Thích thông tin ở đầu document | Mạnh |
| **Repetition** | Thích entity lặp nhiều | Trung bình |
| **Answer Importance** | Phân biệt có/không đáp án | Yếu |
| **Kết hợp** | Khi nhiều bias cùng lúc | Thảm họa (<10% accuracy) |

### Cấu trúc Repository

```
.
├── README.md                        # File này
├── Documents/                       # Tài liệu nghiên cứu
│   ├── Paper_Summary_ColDeR.md      # Tóm tắt chi tiết paper
│   ├── ColDeR_SourceCode.md         # Phân tích source code gốc
│   └── QA_Reproduce.md              # Q&A hướng dẫn reproduce
├── ColDeR_dataset/                  # Dataset đã tải từ HuggingFace (7 subsets × 250 samples)
├── ColDeR/                          # Source code gốc của paper
└── download_ColDeR_dataset.py       # Script tải dataset
```

### Tài liệu chi tiết

| Tài liệu | Mô tả |
|---|---|
| [Paper_Summary_ColDeR.md](Documents/Paper_Summary_ColDeR.md) | Tóm tắt paper đầy đủ: phương pháp, 5 loại bias, kết quả, ví dụ minh họa |
| [ColDeR_SourceCode.md](Documents/ColDeR_SourceCode.md) | Phân tích cấu trúc source code, dataset, hướng dẫn chạy |
| [QA_Reproduce.md](Documents/QA_Reproduce.md) | Hướng dẫn reproduce: code mẫu, phân công, DecompX giải thích |
