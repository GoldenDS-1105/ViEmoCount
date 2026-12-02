# 02. Phương pháp

## 1. Bài toán

- **Đầu vào:** một bình luận.
- **Đầu ra:** véc-tơ 28 giá trị 0/1, mỗi giá trị cho biết câu có cảm xúc đó hay không.

Đây là phân loại **đa nhãn** (multi-label): một câu có thể mang nhiều nhãn cùng lúc. Khác với đa lớp (multi-class) trong slide 04, ở đây mỗi câu được chọn một tập con nhãn, chứ không phải đúng một lớp.

## 2. Baseline

| Mã | Mô hình | Ghi chú |
|---|---|---|
| B0 | TF-IDF (n-gram từ 1–2 và ký tự 2–5) + Logistic Regression one-vs-rest | Đúng slide 04. Chạy trên Mac vài phút |
| B1 | PhoBERT-base-v2 | Cần tách từ. Bài báo: 56,33 macro-F1 |
| B2 | ViSoBERT | Học trên văn bản mạng xã hội. Bài báo: 61,50. **Mô hình chính** |
| B3 (phương án C) | CafeBERT | Bài báo: 61,17. Lớn, nặng trên T4 |

Thiết lập theo bài để tái lập:
- BCE-with-logits có `pos_weight` theo từng nhãn;
- AdamW, lr 5e-5, có warmup;
- max_len 200 (theo notebook tác giả);
- ngưỡng 0,5.

Mỗi cấu hình chạy **3 seed**, báo trung bình ± độ lệch chuẩn. Bài gốc chỉ chạy 1 lần.

## 3. Sửa lỗi đoán thiếu nhãn (RQ1)

| Mã | Cách | Ý tưởng | Chi phí |
|---|---|---|---|
| F0 | Ngưỡng 0,5 | Như bài gốc, làm mốc | 0 |
| F1 | Ngưỡng riêng từng nhãn | Tìm trên dev, mỗi nhãn chọn ngưỡng cho F1 cao nhất (lưới 0,05–0,95). Không cần train lại | Vài giây |
| F2 | Đầu đếm nhãn | Thêm một đầu phân loại dự đoán câu có 1, 2, 3 hay từ 4 nhãn trở lên, train cùng mô hình. Khi suy luận, lấy top-k nhãn theo xác suất, với k là số dự đoán | 1 lần train mới |
| F3 | Asymmetric Loss (ASL) | Loss cho đa nhãn mất cân bằng: giảm trọng số mẫu âm dễ. Thay cho BCE | 1 lần train mới |
| F4 (phương án C) | Đầu nhóm cảm xúc | Thêm đầu dự đoán 3 nhóm tích cực / mơ hồ / tiêu cực (cách chia trong bài), học đa nhiệm | 1 lần train mới |
| Luật phụ | Ít nhất 1 nhãn | Nếu không nhãn nào vượt ngưỡng, lấy nhãn có xác suất cao nhất | 0 |

F1 kết hợp được với F2, F3, F4: ngưỡng được tìm lại cho từng mô hình.

ASL theo Ridnik và cộng sự (ICCV 2021). Tên bài và venue ghi theo trí nhớ, sẽ kiểm lại khi viết tài liệu tham khảo.

## 4. Chuyển nền tảng (RQ2)

- Train ViSoBERT (cấu hình tốt nhất của RQ1) trên Train FB, đánh giá trên các tập test ở mục 4.2 của file 01.
- So với mô hình đối chứng train trên mẫu trộn cùng cỡ.
- Báo macro-F1 theo nền tảng, F1 theo nhãn, và nhãn nào giảm mạnh nhất.

## 5. LLM (RQ3)

- **Mô hình:** Qwen2.5-7B-Instruct, chạy trên Kaggle (4-bit nếu thiếu bộ nhớ). Có thể thêm Llama-3.1-8B-Instruct ở phương án C.
- **Prompt:** dùng định nghĩa 28 nhãn bằng tiếng Việt trong `annotation/llm_guideline_official.md` của tác giả. Yêu cầu trả về danh sách nhãn dạng JSON.
- **Zero-shot**, và **few-shot** với khoảng 10–20 ví dụ lấy từ train, phủ đều các nhãn.
- Chạy trên toàn bộ test (2.067 câu). Đo macro-F1, tỉ lệ trả sai định dạng, thời gian mỗi câu.
- **Lưu ý khi diễn giải:** nhãn gốc được tạo bằng cách người sửa lại đề xuất của 3 LLM khác (Gemini, Llama-3-70B, Gemma 3). Nhãn có thể thiên về "cách nghĩ của LLM", và điều này cần ghi rõ trong thảo luận.

## 6. Độ đo

| Độ đo | Dùng cho |
|---|---|
| **Macro-F1** (chính) | So với bài gốc |
| Weighted-F1, micro-F1 | Bổ sung, bài gốc có weighted-F1 |
| F1 từng nhãn | Phân tích |
| **Sai số số nhãn**: trung bình (số nhãn đoán − số nhãn thật), và tỉ lệ đoán đúng số nhãn | RQ1 |
| **F1 theo nhóm số nhãn thật** (1, 2, 3, 4–5) | RQ1, cùng cách chia với Bảng 6 của bài |
| Subset accuracy (khớp toàn bộ tập nhãn), Hamming loss | Bổ sung |

Kiểm định: so ViSoBERT F0 với cấu hình tốt nhất bằng bootstrap trên test (1.000 lần lấy mẫu lại), báo khoảng tin cậy 95% của chênh lệch macro-F1.

## 7. Phân tích lỗi (RQ4)

- Ma trận nhầm theo cặp nhãn: các cặp gần nghĩa như anger/annoyance/disapproval, sadness/disappointment/grief.
- Câu có emoji so với không có emoji.
- Câu có đại từ "tao", "mày" (bài đã nêu là hay sai).
- Câu bị gắn cờ nhãn nhiễu (neutral đi kèm nhãn khác, câu chỉ có tag): mô hình đoán gì?
- **Phương án C:** gán tay 200 câu "có mỉa mai hay không" (2 người, tính kappa), so F1 trên câu mỉa mai với câu thường.
