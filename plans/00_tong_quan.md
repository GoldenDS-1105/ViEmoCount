# 00. Tổng quan

## Bối cảnh

ViGoEmotions (EACL 2026) đưa bộ nhãn 27 cảm xúc + neutral của GoEmotions sang bình luận mạng xã hội tiếng Việt. Mô hình tốt nhất trong bài là ViSoBERT, đạt macro-F1 61,50 trên test.

Đọc bài, phụ lục và code của tác giả, có 5 điểm chưa được làm hoặc làm chưa kỹ:

| # | Điểm | Nguồn |
|---|---|---|
| 1 | Mô hình đoán thiếu nhãn. Với câu có 5 nhãn, 85,7% bị đoán thiếu | Bài, Bảng 6 |
| 2 | Ngưỡng cố định 0,5 cho mọi nhãn, không tinh chỉnh | Notebook `ViSoBERT.ipynb` của tác giả |
| 3 | Không có phân tích theo nền tảng, dù tác giả nhận "nguồn còn ít nền tảng" là hạn chế | Bài, mục Limitations |
| 4 | Không thử LLM cho bước phân loại | Bài, mục 3 và 5 |
| 5 | Mỗi cấu hình chỉ chạy 1 lần. Kết luận về emoji mâu thuẫn với Bảng 3 (PhoBERT tăng từ 57,0 lên 60,1 khi đổi emoji thành chữ) | Bài, mục 5.4 và Bảng 3 |

## Mục tiêu

Xây dựng và đánh giá mô hình nhận diện cảm xúc đa nhãn cho bình luận tiếng Việt, tập trung vào **sửa lỗi đoán thiếu nhãn** và **kiểm tra độ bền khi đổi nền tảng**.

## Câu hỏi nghiên cứu

| RQ | Câu hỏi | Bắt buộc? |
|---|---|---|
| RQ1 | Vì sao số nhãn dự đoán không theo kịp số nhãn thật (ngưỡng, loss, hay bản chất dữ liệu)? Cách sửa nào tăng macro-F1 và độ khớp số nhãn nhiều nhất? Kết quả TF-IDF sơ bộ (02/12) cho thấy mô hình đoán thừa ở câu 1 nhãn và đoán thiếu ở câu 4–5 nhãn, và chỉnh ngưỡng không sửa được, xem `reports/bao_cao_so_bo.md` | Có |
| RQ2 | Mô hình học trên Facebook giảm bao nhiêu khi áp lên TikTok, YouTube, X? Nhãn nào giảm mạnh nhất? | Có |
| RQ3 | LLM mở (zero-shot, few-shot) so với mô hình fine-tune thế nào về chất lượng, tốc độ, chi phí? | Nên có |
| RQ4 | Mô hình hay sai ở đâu: các cặp cảm xúc gần nghĩa, emoji, câu mỉa mai, nhãn nhiễu? | Có (mức phân tích) |

## Ba phương án quy mô

| | A. Tối thiểu | B. Chuẩn (khuyến nghị) | C. Đầy đủ |
|---|---|---|---|
| Baseline | TF-IDF + LR, ViSoBERT | TF-IDF + LR, PhoBERT, ViSoBERT | Như B + CafeBERT |
| Sửa đoán thiếu nhãn | Ngưỡng riêng, ASL | Ngưỡng riêng, đầu đếm nhãn, ASL | Như B + đầu nhóm cảm xúc (đa nhiệm) |
| Chuyển nền tảng (RQ2) | Không | Có, một chiều (FB → nền tảng khác) | Hai chiều + học trộn |
| LLM (RQ3) | Không | Qwen2.5-7B zero-shot và few-shot | Như B + 1 LLM khác |
| Kiểm lại emoji (3 seed) | Không | Không | Có |
| Gán tay câu mỉa mai | Không | Không | 200 câu |
| Demo | Có | Có | Có + tab thống kê |
| Ước tính GPU (T4) | khoảng 4 giờ | khoảng 10 giờ | khoảng 18 giờ |
| Thời gian | khoảng 2–3 tuần | khoảng 3–4 tuần | khoảng 5–6 tuần |

## Khớp với môn DS310

| Slide | Phần trong đồ án |
|---|---|
| 02 NLP cơ bản | Chuẩn hóa teencode, tách từ cho PhoBERT |
| 04 Phân lớp văn bản | TF-IDF + Logistic Regression, P/R/F1, micro và macro. Slide có cả phần cảm xúc |
| 05 Biểu diễn nghĩa của từ | Embedding, so TF-IDF với biểu diễn ngữ cảnh |
| 07 Neural Network và LM | Fine-tune, hàm loss, LLM |
| 08 RNN và Transformers | PhoBERT, ViSoBERT |

## Ngoài phạm vi

- Không gán lại toàn bộ dữ liệu. Chỉ gắn cờ nhãn nhiễu để phân tích.
- Không phân phối lại dữ liệu, kể cả bản đã làm sạch.
- Không thu thập thêm bình luận mới.
