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

## Phân công (nhóm 2 người, cập nhật 03/12/2026)

Hai vai trò. "Bạn B" là thành viên còn lại; điền tên vào khi chốt.

| Vai trò | Người | Phụ trách chính |
|---|---|---|
| **A. Mô hình** (trưởng nhóm) | Golden | Tái lập ViSoBERT, sửa lỗi số nhãn (RQ1), demo |
| **B. Dữ liệu, LLM, phân tích** | Bạn B | PhoBERT, chuyển nền tảng (RQ2), LLM (RQ3), phân tích lỗi (RQ4) |

Cả hai cùng viết báo cáo và làm slide. Mỗi người chạy Kaggle trên tài khoản của mình, nên có tổng khoảng 60 giờ GPU mỗi tuần.

Chưa có hạn nộp, nên lịch dưới đây tính theo tuần từ 03/12. Khi biết hạn thì dồn hoặc giãn lại.

### Tuần 1 (03–09/12): baseline transformer

| Golden | Bạn B |
|---|---|
| Chạy **gói A** trên Kaggle: E0c ViSoBERT theo công thức bài gốc, E1b đầu đếm nhãn, E1c ASL | Chạy **gói B**: E0b PhoBERT, E2a train chỉ Facebook, E2b train trộn |
| Chạy `scripts/summarize_runs.py`, kiểm tra ViSoBERT có đạt khoảng 61 không | Đọc notebook EDA, viết nháp mục Dữ liệu của báo cáo |
| Mời bạn B vào repo GitHub và dataset Kaggle `vigo-kaggle` | Đọc prompt gán nhãn của tác giả (`resources/llm_guideline_official.md`) để chuẩn bị phần LLM |

**Cổng G1 (cuối tuần 1):** ViSoBERT lệch quá 2 điểm so với 61,5 thì dừng lại xem tiền xử lý trước khi đi tiếp.

### Tuần 2 (10–16/12): sửa lỗi số nhãn, nền tảng, LLM

| Golden | Bạn B |
|---|---|
| E1d: đầu đếm + ASL, chỉ chạy nếu cả hai cùng có ích ở tuần 1 | LLM: thử prompt Qwen2.5-7B trên 100 câu, rồi chạy zero-shot và few-shot trên toàn bộ test (E3a, E3b) |
| Chọn cấu hình tốt nhất cho RQ1; bảng và biểu đồ số nhãn đoán theo số nhãn thật | Phân tích E2: nhãn nào giảm mạnh nhất khi chuyển từ Facebook sang TikTok, YouTube |

**Cổng G2 (cuối tuần 2):** quyết định có làm thêm phần mở rộng (phương án C) hay không.

### Tuần 3 (17–23/12): phân tích lỗi và demo

| Golden | Bạn B |
|---|---|
| Demo Streamlit: nhập bình luận, hiện cảm xúc và số nhãn dự đoán | Phân tích lỗi: các cặp nhãn hay nhầm, câu có emoji, câu dùng "tao/mày", câu bị gắn cờ nhãn nhiễu |
| Phân tích lỗi số nhãn: câu nào bị đoán thừa, câu nào bị đoán thiếu | Biểu đồ cho RQ2 và RQ3 |

### Tuần 4 (24–30/12): viết và nộp

| Golden | Bạn B |
|---|---|
| Báo cáo: Phương pháp, Thí nghiệm, Kết quả RQ1 | Báo cáo: Giới thiệu, Dữ liệu, Kết quả RQ2–RQ4 |
| Slide phần phương pháp và kết quả RQ1, quay demo | Slide phần dữ liệu và RQ2–RQ4 |
| Cả hai đọc chéo bản của nhau, dọn repo | |

**Cổng G3:** duyệt bản nộp.

### Cách làm việc chung

- **Git:** mỗi người làm trên nhánh riêng (ví dụ `golden/rq1`, `b/llm`), rồi merge vào `main` qua Pull Request.
- **Kết quả Kaggle:** giải nén vào `results/runs/`. Thư mục này không được đẩy lên Git, nên chia nhau qua Drive riêng của nhóm.
- **Dữ liệu:** dataset Kaggle phải để Private, không đẩy `data/` lên GitHub.

## Claude làm gì trong từng giai đoạn

- **Giai đoạn 1:** script làm sạch, chia tập, EDA, TF-IDF + LR (chạy được trên Mac).
- **Giai đoạn 2:** notebook Kaggle cho PhoBERT/ViSoBERT, script tìm ngưỡng, script tổng hợp kết quả.
- **Giai đoạn 3–4:** code F2, F3, F4; prompt và code LLM; code chia theo nền tảng.
- **Giai đoạn 5–6:** notebook phân tích, demo, khung báo cáo, góp ý bản viết.
- **Claude không làm:**
  - không tự chạy GPU;
  - không commit, không push;
  - không đưa dữ liệu lên bất kỳ đâu.
