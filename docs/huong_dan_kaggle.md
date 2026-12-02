# Chạy ViSoBERT trên Kaggle

Kaggle miễn phí, cho khoảng 30 giờ GPU mỗi tuần, mỗi lần chạy tối đa 12 giờ. Notebook đã viết sẵn: `notebooks/kaggle_visobert.ipynb`.

## 0. Chuẩn bị tài khoản (một lần)

Vào **Settings** của tài khoản Kaggle và **xác minh số điện thoại**. Chưa xác minh thì không bật được GPU và Internet.

## 1. Đóng gói code và dữ liệu (trên máy bạn)

Mở Terminal trong thư mục `Project`:

```bash
zip -r vigo_kaggle.zip src scripts data/processed data/splits data/raw/ViGoEmotions/label_dict.json data/raw/ViGoEmotions/resources -x "*__pycache__*"
```

File ra khoảng 1,5 MB. Hai file `label_dict.json` và `resources/` dùng cho notebook LLM. Đã tạo dataset bằng file zip cũ thì vào dataset → **New Version** và tải file zip mới lên.

## 2. Tạo dataset riêng tư trên Kaggle

1. Vào kaggle.com, chọn **Create → New Dataset**.
2. Kéo `vigo_kaggle.zip` vào. Kaggle tự giải nén.
3. Đặt tên `vigo-kaggle`.
4. Để chế độ **Private**.
5. Bấm **Create**.

> **Bắt buộc để Private.** Dữ liệu ViGoEmotions cấm phân phối lại. Muốn bạn cùng nhóm dùng chung thì vào dataset → **Settings → Sharing**, mời từng người.

## 3. Mở notebook

1. Chọn **Create → New Notebook**, rồi **File → Import Notebook** và chọn file `notebooks/kaggle_visobert.ipynb` trên máy bạn.
2. Ở cột bên phải:
   - **Accelerator:** chọn **GPU T4 x2**. Đừng chọn P100, vì PyTorch bản mới không còn hỗ trợ GPU này.
   - **Internet:** bật **On**, để tải mô hình `uitnlp/visobert` từ Hugging Face.
   - **Add Input:** tìm dataset `vigo-kaggle` của bạn và thêm vào.

## 4. Chạy thử trong phiên tương tác

Bấm chạy lần lượt các ô đến hết ô **"Chạy thử nhanh"**. Thấy dòng `XONG quick_test ...` là mọi thứ chạy được.

Nếu báo lỗi không tải được `uitnlp/visobert` vì cần đăng nhập Hugging Face:

1. Vào trang mô hình trên Hugging Face, bấm đồng ý.
2. Trên Kaggle, vào **Add-ons → Secrets**, thêm secret tên `HF_TOKEN` với token của bạn.
3. Thêm một ô ở đầu notebook:
   ```python
   from kaggle_secrets import UserSecretsClient
   import os
   os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
   ```

Chạy thử xong thì bấm **Stop session**, để khỏi tốn giờ GPU trong lúc chờ.

## 5. Chạy thật ở chế độ nền

Ở ô **Cấu hình**, chọn `PACK`. Mỗi gói gồm 3 cấu hình × 3 seed. Hai người chạy song song trên 2 tài khoản Kaggle, nên tổng quota là 60 giờ GPU mỗi tuần.

| Gói | Ai chạy | Thí nghiệm |
|---|---|---|
| `A` | Golden | E0c tái lập ViSoBERT theo công thức bài gốc; E1b đầu đếm nhãn; E1c Asymmetric Loss |
| `B` | Bạn còn lại | E0b PhoBERT theo công thức bài gốc; E2a train chỉ Facebook; E2b train trộn cùng cỡ |

`--paper_recipe` dùng đúng thiết lập trong notebook của tác giả:
- BCE có `pos_weight`;
- lr 5e-5, 12 epoch, warmup 1 epoch;
- dropout 0,2, vector pooler;
- văn bản viết thường và chuẩn hoá teencode.

Ước tính khoảng 40–60 phút mỗi seed trên T4, chưa đo thật. Nếu sợ vượt 12 giờ, đặt `SEEDS = "42 43"`.

Bạn cùng nhóm cần được mời vào dataset `vigo-kaggle` (vào dataset → **Settings → Sharing**) thì mới Add Input được.

Bấm **Save Version → Save & Run All (Commit) → Save**. Notebook sẽ chạy trên máy Kaggle, tắt trình duyệt hay máy tính cũng không sao. Muốn xem tiến độ thì vào notebook → **Versions → Logs**.

## 6. Lấy kết quả

1. Khi version chạy xong (trạng thái *Successful*), mở version đó và vào tab **Output**.
2. Tải `results_runs.zip` về.
3. Giải nén vào `Project/results/` để có `results/runs/E0b_visobert_bce/...`.

Gửi lại thư mục đó, hoặc chỉ các file `summary_seeds.json`, để làm bảng so với TF-IDF và cập nhật slide.

Gộp kết quả của cả 2 gói vào cùng `results/runs/`, rồi chạy:

```bash
python scripts/summarize_runs.py
```

Lệnh này ra `results/comparison.md`: một bảng so mọi lần chạy (macro-F1, số nhãn đoán, F1 theo nền tảng), kèm kiểm định bootstrap so với E0c.

## 7. LLM (E3, bạn B phụ trách)

Notebook `notebooks/kaggle_llm.ipynb` chạy Qwen2.5-7B-Instruct, zero-shot và few-shot với 28 ví dụ (mỗi nhãn 1 câu). Prompt dùng đúng định nghĩa 28 nhãn trong hướng dẫn gán nhãn của tác giả. Cài đặt Kaggle giống bước 3 (GPU T4 x2, Internet, Add Input `vigo-kaggle`).

1. Chạy đến hết ô **"Thử prompt trên 100 câu"**, đọc 15 câu trả lời mẫu. Phần lớn phải có dạng `["joy", "love"]`.
2. Ổn thì **Save & Run All**.
3. Tải `results_llm.zip`, giải nén vào `Project/results/`, rồi chạy `python scripts/summarize_runs.py`. Kết quả LLM hiện thành dòng "LLM sinh nhãn".

Ước tính khoảng 1–2 giờ cho cả hai chế độ trên toàn bộ test, chưa đo thật. Nếu báo hết bộ nhớ GPU, đặt `LOAD_4BIT = True` hoặc `BATCH = 4`.

## Sự cố hay gặp

| Lỗi | Cách xử lý |
|---|---|
| `Không thấy src/viemo/data.py` | Chưa Add Input dataset, hoặc zip sai thư mục. Phải zip từ bên trong `Project`. |
| `CUDA out of memory` | Ở ô Cấu hình, đặt `EXTRA = "--batch_size 16"`. |
| `no kernel image is available` | Đang dùng P100. Đổi sang GPU T4 x2. |
| Không tải được mô hình | Chưa bật Internet, hoặc cần `HF_TOKEN` (xem bước 4). |
| Hết 12 giờ giữa chừng | Bớt thí nghiệm trong `RUNS`, hoặc giảm `SEEDS = "42 43"`. Các thí nghiệm đã xong có thể vẫn còn trong `results/` của Output, nhưng đừng trông vào điều đó. |
