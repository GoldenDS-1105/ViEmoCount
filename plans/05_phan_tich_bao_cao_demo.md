# 05. Phân tích, báo cáo và demo

## 1. Bảng chính

| Bảng | Nội dung | RQ |
|---|---|---|
| B1 | Thống kê dữ liệu: số câu, số nhãn mỗi câu, phân bố nhãn, theo nền tảng; số câu bị gắn cờ nhãn nhiễu | |
| B2 | Baseline: TF-IDF, PhoBERT, ViSoBERT (3 seed), đặt cạnh số của bài gốc | |
| B3 | Sửa đoán thiếu nhãn: F0–F3 (F4) × {ngưỡng 0,5, ngưỡng riêng}; macro-F1, sai số số nhãn, khoảng tin cậy bootstrap | RQ1 |
| B4 | F1 theo nhóm số nhãn thật (1/2/3/4–5), trước và sau khi sửa. Đặt cạnh Bảng 6 của bài | RQ1 |
| B5 | Chuyển nền tảng: macro-F1 theo từng tập test, FB so với mẫu trộn | RQ2 |
| B6 | LLM và fine-tune: macro-F1, tốc độ, tỉ lệ trả sai định dạng | RQ3 |

## 2. Biểu đồ chính

1. Phân bố nhãn, và heatmap đồng xuất hiện giữa các nhãn.
2. Cột "số nhãn đoán so với số nhãn thật" trước và sau khi sửa. Đây là hình chính của đồ án.
3. Ngưỡng tối ưu của từng nhãn so với tần suất nhãn (nhãn hiếm có cần ngưỡng thấp hơn không?).
4. F1 từng nhãn theo nền tảng (heatmap nhãn × nền tảng).
5. Ma trận nhầm cho các cặp cảm xúc gần nghĩa.
6. Ví dụ định tính: 10 câu đoán đúng, 10 câu sai, 5 câu nghi nhãn nhiễu (đã xóa @username).

## 3. Dàn ý báo cáo

1. **Giới thiệu:** nhận diện cảm xúc chi tiết, khoảng trống của ViGoEmotions, đóng góp.
2. **Cơ sở lý thuyết:** phân loại đa nhãn, TF-IDF + LR, Transformer (PhoBERT, ViSoBERT), chọn ngưỡng, ASL, LLM in-context learning.
3. **Công trình liên quan:** GoEmotions, UIT-VSMEC, ViGoEmotions, các phương pháp xử lý mất cân bằng nhãn trong đa nhãn.
4. **Dữ liệu:** thống kê, làm sạch, các vấn đề nhãn phát hiện được, cách chia theo nền tảng.
5. **Phương pháp và thiết lập thí nghiệm.**
6. **Kết quả:** RQ1 đến RQ3.
7. **Phân tích lỗi (RQ4) và thảo luận:** hạn chế (nhãn từ LLM + người, mã nền tảng là suy luận), đạo đức (dữ liệu mạng xã hội, @username).
8. **Kết luận và hướng phát triển:** cảm xúc trên văn bản phương ngữ (nối với nhóm NCKH).

## 4. Slide (khoảng 15 slide)

1. Vấn đề và ví dụ bình luận.
2. Dữ liệu.
3. Phát hiện "đoán thiếu nhãn" (hình 2).
4. Ba cách sửa và kết quả.
5. Chuyển nền tảng.
6. LLM.
7. Lỗi hay gặp.
8. Demo.
9. Kết luận.

## 5. Demo

- **Streamlit, một trang:** gõ bình luận → thanh xác suất 28 cảm xúc, đánh dấu các nhãn vượt ngưỡng; hiện cả "số nhãn dự đoán".
- Có nút chuyển giữa "ngưỡng 0,5" và "ngưỡng riêng", để thấy ngay khác biệt.
- Chạy cục bộ trên Mac với ViSoBERT. Không lưu văn bản người dùng nhập.

## 6. Định dạng báo cáo (DECISIONS D10)

LaTeX trên Overleaf theo mẫu ACL (khuyến nghị), hoặc Word theo mẫu khoa.
