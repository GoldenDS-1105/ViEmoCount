# 01. Dữ liệu

## 1. Nguồn và điều khoản

- **Nguồn:** GitHub `ricardo-tran/ViGoEmotions`, thư mục `corpus/` (train/val/test.csv, `label_dict.json`). Trên Hugging Face có bản `uitnlp/vigoemotions`, dạng gated.
- **Đã có trên máy:** `Project/data/raw/ViGoEmotions/` (Claude chép từ repo ngày 02/12/2026).
- **Điều khoản trong README của repo:**
  - Chỉ dùng cho nghiên cứu, giáo dục phi lợi nhuận.
  - Không dùng thương mại.
  - **Không phân phối lại**, kể cả bản đã chỉnh sửa.
  - Được công bố thống kê và phân tích, miễn không dựng lại được dữ liệu.
- **Hệ quả cho đồ án:**
  - `data/` nằm trong `.gitignore`.
  - Bài nộp không kèm dữ liệu.
  - Ví dụ trích trong báo cáo chỉ vài câu, đã xóa @username.
  - Trích dẫn bài EACL 2026.

## 2. Thống kê (Claude tự tính trên dữ liệu thật)

| Mục | Giá trị |
|---|---|
| Tổng | 20.664 câu: train 16.531 / val 2.066 / test 2.067 |
| Cột | `id`, `text`, `labels` (danh sách số 0–27) |
| Số nhãn mỗi câu | 1 nhãn: 6.805; 2: 9.596; 3: 3.663; 4: 540; 5: 60. Trung bình 1,91 |
| Nhãn nhiều nhất | amusement 17,3%, sadness 16,9%, annoyance 16,1% |
| Nhãn ít nhất | relief 3,6%, surprise 4,0%, confusion 4,1% |
| Cặp hay đi chung | disappointment + sadness 1.153; anger + annoyance 860; grief + sadness 772; amusement + joy 686 |
| Độ dài | trung vị 11 từ, p95 là 44 từ |
| Có emoji | 24,6% |
| Có ký tự @ | 774 câu |
| Trùng lặp | 1 câu trùng, nằm ở cả train và test |
| neutral đi kèm nhãn khác | **306 câu**, trái với quy tắc trong hướng dẫn gán ("đã gán neutral thì không gán nhãn khác"). neutral đứng riêng: 725 câu |

### Nguồn theo mã id

Mã nguồn được suy ra từ tiền tố của `id`; **chưa xác nhận với tác giả**.

| Tiền tố | Nền tảng (suy luận) | train | val | test | Tổng |
|---|---|---|---|---|---|
| (số thuần) | Facebook + UIT-VSMEC | 10.741 | 1.339 | 1.364 | 13.444 |
| `tik` | TikTok | 3.609 | 463 | 436 | 4.508 |
| `you` | YouTube | 1.563 | 199 | 198 | 1.960 |
| `x` | X | 430 | 48 | 46 | 524 |
| `red` | Reddit | 140 | 13 | 14 | 167 |
| `thr` | Threads | 48 | 4 | 9 | 61 |

Độ dài trung vị theo nền tảng: TikTok 10 từ, Facebook 11, X 13, YouTube 17, Threads 21, Reddit 25.

## 3. Làm sạch

Làm sạch tạo một bản riêng trong `data/processed/`, không sửa file gốc.

1. Chuẩn hóa Unicode NFC. Thay @username bằng token `@user`.
2. Xóa câu trùng nằm ở cả train và test (1 câu).
3. Gắn cờ, không xóa:
   - câu có neutral đi kèm nhãn khác;
   - câu gần như chỉ có tag tên và emoji;
   - câu rỗng sau khi bỏ tag.
   Các câu này dùng cho phân tích nhãn nhiễu (RQ4). Kết quả chính vẫn báo trên test gốc để so được với bài.
4. **Tiền xử lý cho mô hình:** dùng lại tài nguyên trong repo tác giả (`model/docs/teencode4.txt`, `emojis.json`). Có 2 chế độ (xem DECISIONS D4):
   - **P1**, giống S1 của bài: giữ emoji, chuẩn hóa teencode bằng từ điển, rút gọn ký tự lặp ("cườiiii" → "cười").
   - **P2**, giống S2: đổi emoji thành chữ, cộng các bước của P1.
5. **Tách từ:** PhoBERT cần tách từ (RDRSegmenter trong VnCoreNLP hoặc pyvi). ViSoBERT và XLM-R dùng âm tiết.

## 4. Chia tập

### 4.1 Chia chuẩn (cho RQ1, RQ3, RQ4)

Dùng đúng train/val/test của tác giả để so được với bài.

### 4.2 Chia theo nền tảng (cho RQ2)

| Tập | Gồm |
|---|---|
| Train FB | Câu số thuần trong train gốc (10.740 sau khi bỏ câu rò rỉ) |
| Dev FB | Câu số thuần trong val gốc (1.339) |
| Train trộn (đối chứng) | Mẫu ngẫu nhiên 10.740 câu từ train gốc, mọi nền tảng, cùng cỡ với Train FB |
| Test theo nền tảng | Test gốc tách theo nền tảng: Facebook 1.364, TikTok 436, YouTube 198, nhóm khác (`x` + `red` + `thr`) 69 |
| Test lớn hơn (chỉ cho mô hình FB) | Toàn bộ câu không phải Facebook: TikTok 4.508, YouTube 1.960, nhóm khác 752 |

- Cả hai mô hình (FB và trộn) được đánh giá trên **cùng** các tập test gốc tách theo nền tảng. Chênh lệch giữa hai mô hình cho biết phần giảm do đổi nền tảng, tách khỏi phần giảm do ít dữ liệu.
- Mô hình trộn không được đánh giá trên "test lớn hơn", vì đã thấy các câu đó khi train.

## 5. Quy tắc chung

- Seed cố định (`seed=42`) cho mọi lần lấy mẫu. Lưu danh sách id của từng tập ra `data/splits/`.
- `data/README.md` ghi lại thống kê sau làm sạch.
