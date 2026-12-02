# ViEmoCount

Đồ án môn DS310 – Xử lý ngôn ngữ tự nhiên (UIT): nhận diện cảm xúc đa nhãn trên bình luận mạng xã hội tiếng Việt.

> Trạng thái: **Giai đoạn 1**. Đã làm sạch dữ liệu, EDA, baseline TF-IDF (xem `reports/bao_cao_so_bo.md`). Script train ViSoBERT đã sẵn sàng; chạy trên Kaggle theo `docs/huong_dan_kaggle.md` (hoặc Vast.ai theo `docs/huong_dan_vast.md`).

**Tên đề xuất:** *Nhận diện cảm xúc đa nhãn trên bình luận mạng xã hội tiếng Việt: khắc phục dự đoán thiếu nhãn và đánh giá khả năng tổng quát giữa các nền tảng.*

**Dữ liệu nền:** ViGoEmotions (Hung, Nam, Luu, Nguyen; EACL 2026). Gồm 20.664 bình luận, 27 cảm xúc + neutral, mỗi câu có thể mang nhiều nhãn.

**Bài toán trong một câu:** đọc một bình luận, đoán tất cả cảm xúc trong đó. Ví dụ "Mặt tớ to nên khi chụp hình cùng bạn tớ, tớ tự ti lắm" → sadness, embarrassment.

## Đóng góp chính

Mỗi đóng góp nhắm vào một chỗ bài gốc chưa làm:

1. **Chẩn đoán và sửa lỗi đoán thiếu nhãn.** Bài gốc dùng một ngưỡng 0,5 cho cả 28 nhãn (theo notebook của tác giả). Kết quả là câu càng nhiều cảm xúc, mô hình càng bỏ sót. Đồ án so sánh 3 cách sửa: ngưỡng riêng từng nhãn, dự đoán số nhãn, và loss cho đa nhãn mất cân bằng.
2. **Đánh giá chuyển nền tảng.** Học trên bình luận Facebook, kiểm tra trên TikTok, YouTube, X. Bài gốc không có phân tích nào theo nền tảng.
3. **So sánh với LLM.** Bài gốc chỉ dùng LLM để gán nhãn, chưa thử LLM cho bước phân loại.
4. **Phân tích lỗi và demo.** Phân tích các cặp cảm xúc gần nghĩa, emoji, nhãn nhiễu; demo Streamlit.

## Đọc theo thứ tự

| File | Nội dung |
|---|---|
| [plans/00_tong_quan.md](plans/00_tong_quan.md) | Mục tiêu, câu hỏi nghiên cứu, 3 phương án quy mô |
| [plans/01_du_lieu.md](plans/01_du_lieu.md) | Dữ liệu, điều khoản, thống kê đã kiểm, làm sạch, cách chia cho thí nghiệm nền tảng |
| [plans/02_phuong_phap.md](plans/02_phuong_phap.md) | Baseline, các cách sửa đoán thiếu nhãn, LLM, độ đo |
| [plans/03_thi_nghiem.md](plans/03_thi_nghiem.md) | Ma trận thí nghiệm, ước tính giờ GPU |
| [plans/04_ha_tang_code.md](plans/04_ha_tang_code.md) | Cấu trúc thư mục, nơi chạy, git |
| [plans/05_phan_tich_bao_cao_demo.md](plans/05_phan_tich_bao_cao_demo.md) | Bảng, biểu đồ, dàn ý báo cáo, slide, demo |
| [plans/06_tien_do_va_phan_cong.md](plans/06_tien_do_va_phan_cong.md) | Các giai đoạn, cổng duyệt, phân công |
| [plans/07_rui_ro.md](plans/07_rui_ro.md) | Rủi ro và dự phòng |
| [plans/DECISIONS.md](plans/DECISIONS.md) | Các quyết định của nhóm |
| [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb) | EDA chạy sẵn, có biểu đồ và nhận xét |
| [reports/bao_cao_so_bo.md](reports/bao_cao_so_bo.md) | Kết quả sơ bộ TF-IDF và khó khăn |
| [docs/huong_dan_kaggle.md](docs/huong_dan_kaggle.md) | Chạy ViSoBERT, PhoBERT (`notebooks/kaggle_visobert.ipynb`) và LLM (`notebooks/kaggle_llm.ipynb`) trên Kaggle |
| [docs/huong_dan_vast.md](docs/huong_dan_vast.md) | Chạy ViSoBERT trên Vast.ai, từng lệnh |

## Cài đặt và chạy lại

1. Tải dữ liệu từ [ricardo-tran/ViGoEmotions](https://github.com/ricardo-tran/ViGoEmotions). Đặt các file `train.csv`, `val.csv`, `test.csv`, `label_dict.json` và thư mục `resources/` (có `teencode4.txt`) vào `data/raw/ViGoEmotions/`.
2. Cài thư viện và chạy các bước trên CPU:
   ```bash
   pip install -r requirements.txt
   python scripts/prepare_data.py   # làm sạch, gắn cờ, chia tập -> data/processed, data/splits
   python scripts/eda.py            # thống kê và hình EDA
   python scripts/run_tfidf.py      # baseline TF-IDF + Logistic Regression (khoảng 5 phút)
   python scripts/plot_results.py   # hình kết quả -> reports/figures
   ```
3. Train transformer (ViSoBERT, PhoBERT) trên GPU: xem `docs/huong_dan_kaggle.md`. Có kết quả trong `results/runs/` thì chạy `python scripts/summarize_runs.py` để ra bảng so sánh `results/comparison.md`.

## Ghi chú

- **Dữ liệu ViGoEmotions không được phân phối lại.** Thư mục `data/` nằm trong `.gitignore`; repo chỉ chứa code, kết quả tổng hợp và hình. Mọi sử dụng dữ liệu cần trích dẫn bài báo ViGoEmotions (EACL 2026).
- Mã nền tảng (Facebook, TikTok, YouTube, X, Reddit, Threads) được suy ra từ tiền tố `id`, chưa được tác giả bộ dữ liệu xác nhận.
