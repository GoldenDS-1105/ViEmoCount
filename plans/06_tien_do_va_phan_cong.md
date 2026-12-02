# 06. Tiến độ, cổng duyệt và phân công

Chưa có hạn nộp, nên chia theo giai đoạn. Khi có hạn nộp sẽ gắn tuần cụ thể. Mỗi **cổng duyệt** (G) là chỗ dừng lại chờ bạn đồng ý mới đi tiếp.

## Các giai đoạn (phương án B)

| Giai đoạn | Việc | Kết quả | Thời lượng ước tính |
|---|---|---|---|
| **G0. Duyệt kế hoạch** | Bạn duyệt `DECISIONS.md`, hỏi giảng viên, tạo repo | Kế hoạch chốt | |
| 1. Dữ liệu và baseline nhanh | Làm sạch, gắn cờ nhãn nhiễu, chia theo nền tảng, EDA, TF-IDF + LR | B1, E0a, notebook EDA | 2–3 ngày |
| 2. Baseline transformer | Notebook Kaggle; chạy PhoBERT, ViSoBERT 3 seed; tìm ngưỡng riêng | B2, E1a | 3–4 ngày |
| **G1. Duyệt tái lập** | Xem ViSoBERT có đạt khoảng 61 không; xem ngưỡng riêng tăng bao nhiêu | | |
| 3. Sửa đoán thiếu nhãn và LLM | F2, F3 (F2 + F3); thử prompt LLM trên 100 câu rồi chạy đủ | B3, B4, B6 | 1 tuần |
| 4. Chuyển nền tảng | E2a, E2b | B5 | 2–3 ngày |
| **G2. Duyệt kết quả** | Quyết định có làm phần mở rộng (phương án C) không | | |
| 5. Phân tích lỗi và demo | E4, Streamlit | Biểu đồ, demo | 3–4 ngày |
| 6. Viết | Báo cáo, slide, dọn repo | Bản nộp | 1 tuần |
| **G3. Duyệt bản nộp** | | | |

Tổng khoảng 3–4 tuần cho phương án B, khoảng 2–3 tuần cho A.

## Phân công đề xuất (nhóm 3 người, sửa khi biết số người)

| Vai trò | Phụ trách | Gợi ý |
|---|---|---|
| Trưởng nhóm, mô hình | Baseline transformer, F2/F3, chuyển nền tảng | Golden |
| Dữ liệu và LLM | Làm sạch, EDA, TF-IDF, LLM, phân tích nhãn nhiễu | |
| Phân tích, demo, báo cáo | Tìm ngưỡng, phân tích lỗi, biểu đồ, Streamlit, khung báo cáo, slide | |

Nhóm 2 người: gộp vai trò 2 và 3, chọn phương án A hoặc B bỏ E2b.

## Claude làm gì trong từng giai đoạn

- **Giai đoạn 1:** script làm sạch, chia tập, EDA, TF-IDF + LR (chạy được trên Mac).
- **Giai đoạn 2:** notebook Kaggle cho PhoBERT/ViSoBERT, script tìm ngưỡng, script tổng hợp kết quả.
- **Giai đoạn 3–4:** code F2, F3, F4; prompt và code LLM; code chia theo nền tảng.
- **Giai đoạn 5–6:** notebook phân tích, demo, khung báo cáo, góp ý bản viết.
- **Claude không làm:**
  - không tự chạy GPU;
  - không commit, không push;
  - không đưa dữ liệu lên bất kỳ đâu.
