# Báo cáo sơ bộ đồ án DS310

**Đề tài:** Nhận diện cảm xúc đa nhãn trên bình luận mạng xã hội tiếng Việt: khắc phục dự đoán thiếu nhãn và đánh giá khả năng tổng quát giữa các nền tảng.

**Ngày:** 02/12/2026. **Trạng thái:** đã xong làm sạch dữ liệu, EDA và baseline TF-IDF trên CPU. Chưa chạy mô hình transformer (cần GPU Kaggle).

---

## 1. Bài toán và dữ liệu

- **Input:** một bình luận tiếng Việt. **Output:** tập con của 28 nhãn (27 cảm xúc + neutral). Một câu có thể mang nhiều nhãn.
  - Ví dụ: "Mặt tớ to nên khi chụp hình cùng bạn tớ, tớ tự ti lắm" → sadness, embarrassment.
- **Dữ liệu:** ViGoEmotions (Hung và cộng sự, EACL 2026).
  - 20.664 bình luận từ Facebook, TikTok, YouTube, X, Reddit, Threads.
  - Chia sẵn train 16.531 / val 2.066 / test 2.067.
  - Chỉ dùng cho nghiên cứu, học tập; không phân phối lại.
- **Kết quả tốt nhất của bài gốc:** ViSoBERT, macro-F1 61,50 trên test.

## 2. Đã làm

1. Làm sạch:
   - chuẩn hóa Unicode;
   - thay @username bằng `@user`;
   - chuẩn hóa teencode bằng từ điển của tác giả;
   - bỏ 1 câu ở train trùng với câu ở test.
2. Gắn cờ nhãn nhiễu (không xóa, để phân tích).
3. Tạo cách chia theo nền tảng (suy từ tiền tố id).
4. EDA: hình 01–03 trong `reports/figures/`.
5. Baseline TF-IDF (n-gram từ 1–2 và ký tự 2–5) + Logistic Regression one-vs-rest.
   - Chọn tham số trên dev.
   - So 4 cách chọn ngưỡng.
   - Thử chuyển nền tảng.
   - Chạy khoảng 5 phút trên CPU.

## 3. Kết quả sơ bộ

### 3.1 Baseline TF-IDF gần bằng nhiều mô hình transformer trong bài

| Mô hình | Macro-F1 test | Nguồn |
|---|---|---|
| ViSoBERT | 61,50 | Bài gốc |
| PhoBERT | 56,33 | Bài gốc |
| **TF-IDF + LR (class_weight balanced)** | **53,10** | Nhóm, chạy 1 lần |
| mBERT | 51,54 | Bài gốc |
| BARTpho | 51,49 | Bài gốc |
| viBERT | 51,41 | Bài gốc |

Mô hình tuyến tính đơn giản (slide 04) vượt 3 trong 8 transformer của bài. Bài gốc không có baseline cổ điển nào.

### 3.2 Vấn đề "số nhãn": mô hình không điều chỉnh được số nhãn theo câu

Số nhãn dự đoán trung bình, chia theo số nhãn thật của câu (TF-IDF balanced, test):

| Số nhãn thật | Số câu | Ngưỡng 0,5: đoán TB | Đoán thừa | Đoán thiếu | Ngưỡng riêng: đoán TB |
|---|---|---|---|---|---|
| 1 | 695 | 1,98 | 61,6% | 6,3% | 1,91 |
| 2 | 946 | 2,48 | 45,9% | 19,9% | 2,31 |
| 3 | 360 | 2,85 | 28,9% | 37,8% | 2,65 |
| 4–5 | 66 | 3,47 | 19,7% | 54,5% | 2,98 |

Hình: `reports/figures/04_pred_vs_gold_count.png`.

- Câu ít cảm xúc thì mô hình **đoán thừa**; câu nhiều cảm xúc thì **đoán thiếu**. Số nhãn đoán chỉ dao động quanh 2–3, bất kể câu thật có mấy nhãn.
- Bài gốc thấy hiện tượng "đoán thiếu ở câu nhiều nhãn" với ViSoBERT (Bảng 6). Kết quả này cho thấy đó là một nửa của vấn đề lớn hơn: mô hình bị "kéo về giữa".

### 3.3 Chỉnh ngưỡng có ích hay không tùy vào cách train

| Cấu hình | Ngưỡng 0,5 | Ngưỡng riêng từng nhãn | Chênh lệch (khoảng tin cậy 95%, bootstrap) |
|---|---|---|---|
| LR không cân bằng lớp | 45,83 | 51,98 | **+6,2 (+4,9 đến +7,5)** |
| LR cân bằng lớp (giống `pos_weight` của bài) | 53,10 | 52,35 | −0,8 (−1,6 đến 0,0) |

- Nếu train không bù mất cân bằng, ngưỡng riêng tăng mạnh.
- Nếu đã bù bằng trọng số lớp (như bài gốc làm), ngưỡng riêng không giúp gì thêm.
- **Hệ quả cho kế hoạch:** chỉnh ngưỡng chỉ dời đều số nhãn đoán lên hoặc xuống cho mọi câu, nên không sửa được hiện tượng ở mục 3.2. Cách có triển vọng hơn là để mô hình **dự đoán số nhãn của từng câu** (đầu đếm nhãn) hoặc đổi hàm loss. Cần kiểm lại trên ViSoBERT.

### 3.4 Đổi nền tảng làm giảm mạnh kết quả

Macro-F1 trên test gốc tách theo nền tảng; hai mô hình train cùng cỡ 10.740 câu:

| Test | Số câu | Train chỉ Facebook | Train trộn mọi nền tảng | Chênh lệch |
|---|---|---|---|---|
| Facebook | 1.364 | 44,2 | 45,0 | −0,8 |
| TikTok | 436 | 34,5 | 47,3 | **−12,8** |
| YouTube | 198 | 33,3 | 43,1 | **−9,8** |
| Khác (X, Reddit, Threads) | 69 | 22,7 | 31,8 | không tin cậy (12 nhãn có dưới 3 câu) |

Hình: `reports/figures/07_platform.png`.

Mô hình chỉ học Facebook giảm khoảng 10–13 điểm khi áp sang TikTok, YouTube. Thêm dữ liệu nền tảng khác vào train không làm giảm kết quả trên Facebook.

## 4. Vấn đề và khó khăn phát hiện được

1. **Phân bố nhãn khác hẳn nhau giữa các nền tảng.** Tỉ lệ câu mang nhãn (%):

   | Nhãn | Facebook | TikTok | YouTube | X/Reddit/Threads |
   |---|---|---|---|---|
   | anger | 14,1 | 0,4 | 1,4 | 2,5 |
   | annoyance | 23,8 | 1,6 | 2,3 | 2,8 |
   | embarrassment | 0,7 | 21,4 | 2,6 | 2,8 |
   | gratitude | 2,0 | 2,2 | 27,9 | 6,9 |
   | optimism | 3,0 | 10,7 | 10,3 | 30,1 |

   Lý do có thể là bình luận được lấy từ chỉ 144 bài đăng, mỗi nền tảng vài chủ đề (suy luận). Như vậy kết quả mục 3.4 lẫn hai yếu tố: **văn phong nền tảng** và **chủ đề bài đăng**. Dữ liệu không có id bài đăng, nên chưa tách được hai yếu tố này.
2. **Có thể rò rỉ theo bài đăng.** Train và test chia ngẫu nhiên, nên bình luận của cùng một bài đăng có thể nằm ở cả hai. Mô hình có thể học "chủ đề bài → cảm xúc" thay vì học cảm xúc, làm điểm test cao hơn thực tế (suy luận, chưa kiểm được vì thiếu id bài đăng).
3. **Nhãn nhiễu:**
   - 306 câu có neutral đi kèm nhãn khác, trái với hướng dẫn gán của chính tác giả;
   - 27 câu gần như chỉ có tag tên và emoji nhưng vẫn mang nhiều cảm xúc;
   - kappa giữa người gán ở một số nhãn thấp (disapproval 0,34, theo bài).
4. **Nhãn gần nghĩa đi chung rất nhiều:** 83% câu grief cũng là sadness; 60% câu disappointment cũng là sadness. Ranh giới giữa các nhãn này mờ, và đây cũng là các nhãn có F1 thấp nhất (disapproval 28,5; disappointment 37,5; neutral 23,9 với TF-IDF).
5. **Mã nền tảng là suy luận** từ tiền tố id (`tik`, `you`, `x`…). Id dạng số được giả định là Facebook + UIT-VSMEC, chưa có xác nhận của tác giả.
6. **Hạ tầng:** môi trường của nhóm cần GPU (Kaggle T4) cho PhoBERT, ViSoBERT và LLM. Môi trường của Claude không tải được mô hình từ Hugging Face, nên các lần chạy transformer phải do nhóm chạy trên Kaggle.

## 5. Bước tiếp theo

1. Chạy ViSoBERT và PhoBERT trên Kaggle (3 seed), kiểm tra tái lập 61,5 macro-F1.
2. Kiểm tra hiện tượng "kéo về giữa" trên ViSoBERT. Thử đầu đếm nhãn và Asymmetric Loss.
3. Đánh giá chuyển nền tảng với ViSoBERT. Thử tách ảnh hưởng của chủ đề, ví dụ so sánh trên các nhãn có tỉ lệ tương đương giữa các nền tảng.
4. LLM (Qwen2.5-7B) zero-shot và few-shot.
5. Phân tích lỗi, demo Streamlit, viết báo cáo.

## 6. Câu hỏi xin ý kiến thầy

1. Nhóm dùng dataset có sẵn (ViGoEmotions) và tập trung vào phương pháp và phân tích. Như vậy có đáp ứng yêu cầu đồ án không, hay cần tự thu thập thêm dữ liệu?
2. Trọng tâm nên là "sửa lỗi số nhãn" (phương pháp) hay "chuyển nền tảng" (phân tích)? Nếu thời gian ít, nhóm sẽ giữ phần sửa lỗi số nhãn làm phần chính.

---

Tái lập: chạy trong thư mục `Project/` các lệnh `python scripts/prepare_data.py`, `python scripts/eda.py`, `python scripts/run_tfidf.py`, `python scripts/plot_results.py`. Số liệu chi tiết nằm ở `results/summary.csv`, `results/preliminary_tfidf.json` và `results/eda.json`.
