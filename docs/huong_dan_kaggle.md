# Chạy ViSoBERT trên Kaggle

Kaggle miễn phí, cho khoảng 30 giờ GPU mỗi tuần, mỗi lần chạy tối đa 12 giờ. Notebook đã viết sẵn: `notebooks/kaggle_visobert.ipynb`.

## 0. Chuẩn bị tài khoản (một lần)

Vào **Settings** của tài khoản Kaggle và **xác minh số điện thoại**. Chưa xác minh thì không bật được GPU và Internet.

## 1. Đóng gói code và dữ liệu (trên máy bạn)

Mở Terminal trong thư mục `Project`:

```bash
zip -r vigo_kaggle.zip src scripts data/processed data/splits -x "*__pycache__*"
```

File ra khoảng 1,5 MB.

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

Ở ô **Cấu hình**, danh sách `RUNS` mặc định chạy 2 thí nghiệm trên chia chuẩn, mỗi cái 3 seed:

| Version | Bỏ dấu `#` ở dòng | Thí nghiệm |
|---|---|---|
| 1 (mặc định) | `E0b_visobert_bce`, `E3_visobert_asl` | Tái lập ViSoBERT; Asymmetric Loss |
| 2 | `E2_platform_fb`, `E2_platform_mix` (thêm `#` vào 2 dòng E0b và E3) | Chuyển nền tảng |

Chia làm 2 lần chạy vì 4 thí nghiệm × 3 seed có thể vượt giới hạn 12 giờ. Ước tính khoảng 30–60 phút mỗi seed trên T4, chưa đo thật. Lần đầu chạy xong, xem cột `phút` trong bảng tóm tắt để biết thời gian thật.

Bấm **Save Version → Save & Run All (Commit) → Save**. Notebook sẽ chạy trên máy Kaggle, tắt trình duyệt hay máy tính cũng không sao. Muốn xem tiến độ thì vào notebook → **Versions → Logs**.

## 6. Lấy kết quả

1. Khi version chạy xong (trạng thái *Successful*), mở version đó và vào tab **Output**.
2. Tải `results_runs.zip` về.
3. Giải nén vào `Project/results/` để có `results/runs/E0b_visobert_bce/...`.

Gửi lại thư mục đó, hoặc chỉ các file `summary_seeds.json`, để làm bảng so với TF-IDF và cập nhật slide.

## Sự cố hay gặp

| Lỗi | Cách xử lý |
|---|---|
| `Không thấy src/viemo/data.py` | Chưa Add Input dataset, hoặc zip sai thư mục. Phải zip từ bên trong `Project`. |
| `CUDA out of memory` | Ở ô Cấu hình, đặt `EXTRA = "--batch_size 16"`. |
| `no kernel image is available` | Đang dùng P100. Đổi sang GPU T4 x2. |
| Không tải được mô hình | Chưa bật Internet, hoặc cần `HF_TOKEN` (xem bước 4). |
| Hết 12 giờ giữa chừng | Bớt thí nghiệm trong `RUNS`, hoặc giảm `SEEDS = "42 43"`. Các thí nghiệm đã xong có thể vẫn còn trong `results/` của Output, nhưng đừng trông vào điều đó. |
