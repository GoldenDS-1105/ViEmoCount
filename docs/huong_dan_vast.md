# Chạy ViSoBERT trên Vast.ai

Máy bạn chỉ đóng vai điều khiển. Việc train chạy trên GPU thuê của Vast; xong thì kéo kết quả về và xoá máy thuê.

Mọi lệnh dưới đây gõ trong thư mục `Project`, trừ khi ghi "trên máy Vast".

## 0. Chuẩn bị một lần

1. Tạo tài khoản ở vast.ai và nạp khoảng 5–10 USD. Đây là ước tính cho cả 4 thí nghiệm × 3 seed trên một RTX 3090/4090, chưa đo thật.
2. Tạo SSH key trên máy bạn, nếu chưa có:
   ```bash
   ssh-keygen -t ed25519
   cat ~/.ssh/id_ed25519.pub
   ```
   Copy dòng in ra, dán vào Vast: **Account → SSH Keys → Add**.

## 1. Thuê máy

Vào **Templates**, chọn template **PyTorch** (có sẵn CUDA và torch), rồi bấm **Search** để lọc máy:

- **GPU:** RTX 3090 hoặc RTX 4090, 1 GPU (24 GB là dư cho ViSoBERT).
- **Disk:** 30 GB.
- **Reliability:** trên 98%.
- **Kiểu thuê:** On-demand. Đừng chọn Interruptible, vì máy có thể bị lấy lại giữa chừng.

Bấm **Rent**. Khi máy chạy, bấm **Connect** để thấy lệnh SSH, dạng:

```
ssh -p 12345 root@1.2.3.4
```

Ghi lại `PORT` (12345) và `IP` (1.2.3.4). Các lệnh dưới dùng hai giá trị này.

## 2. Đưa code và dữ liệu lên

Trên máy bạn, chỉ đóng gói phần cần thiết, gồm code và dữ liệu đã xử lý:

```bash
tar czf vigo_vast.tgz src scripts requirements-gpu.txt data/processed data/splits
scp -P PORT vigo_vast.tgz root@IP:~/
```

> Dữ liệu ViGoEmotions cấm phân phối lại. Máy thuê riêng thì được, nhưng đừng đẩy file này lên GitHub, Drive công khai hay bất kỳ chỗ công khai nào.

## 3. Cài đặt và chạy thử (trên máy Vast)

```bash
ssh -p PORT root@IP
mkdir -p vigo && tar xzf vigo_vast.tgz -C vigo && cd vigo
pip install -r requirements-gpu.txt
nvidia-smi                                   # phải thấy GPU

# Thử code: 300 câu, 1 epoch, khoảng 1 phút
python scripts/train_transformer.py --limit 300 --epochs 1 --seeds 42
```

Nếu dòng cuối in ra `XONG ...` là code chạy được.

Nếu báo lỗi không tải được `uitnlp/visobert` vì mô hình yêu cầu đăng nhập Hugging Face:

1. Vào trang mô hình trên Hugging Face, bấm đồng ý.
2. Chạy `hf auth login` (hoặc `huggingface-cli login` nếu là bản cũ) và dán token của bạn.

## 4. Chạy thật

Chạy trong `tmux` để lỡ mất kết nối SSH thì máy vẫn train tiếp:

```bash
tmux new -s train
bash scripts/vast_run_all.sh 2>&1 | tee results/vast_log.txt
```

- Thoát tmux mà máy vẫn chạy: bấm `Ctrl+B` rồi `D`.
- Vào xem lại: `ssh` lại, rồi `tmux attach -t train`.

Script chạy 4 cấu hình, mỗi cấu hình 3 seed:

| Thí nghiệm | Lệnh tương đương | Để làm gì |
|---|---|---|
| E0b | `--split standard --loss bce` | Tái lập ViSoBERT, so với 61,5 của bài gốc |
| E3 | `--split standard --loss asl` | Xem Asymmetric Loss có giảm lỗi đếm số nhãn không |
| E2 | `--split platform_fb` | Train chỉ Facebook, thử trên TikTok, YouTube |
| E2 | `--split platform_mix` | Train trộn cùng cỡ, để so với dòng trên |

Muốn chạy riêng từng cái thì gõ thẳng lệnh, ví dụ:

```bash
python scripts/train_transformer.py --split standard --loss bce --seeds 42 43 44
```

Xem lệnh `python scripts/train_transformer.py -h` để biết các tham số khác: `--lr`, `--epochs`, `--max_len`, `--text_col`, `--model uitnlp/phobert-base`...

## 5. Kéo kết quả về và xoá máy

Trên máy bạn:

```bash
scp -P PORT -r root@IP:~/vigo/results/runs ./results/
scp -P PORT root@IP:~/vigo/results/vast_log.txt ./results/
```

Kiểm tra đã có các thư mục `results/runs/visobert_*`, rồi vào Vast bấm **Destroy** instance.

> Chỉ bấm Stop thì Vast vẫn tính tiền ổ đĩa. Destroy mới hết tính tiền.

## Kết quả nằm ở đâu

```
results/runs/visobert_standard_bce/
    summary_seeds.json      # macro-F1 trung bình ± độ lệch chuẩn qua 3 seed, theo nền tảng
    seed42/metrics.json     # cùng định dạng với TF-IDF: 4 cách chọn ngưỡng, số nhãn đoán, F1 từng nhãn
    seed42/probs_dev.npy    # xác suất, dùng lại để phân tích không cần train lại
    seed42/probs_test.npy
    seed42/log.json         # loss và macro-F1 dev theo từng epoch
```

Gửi lại các file `summary_seeds.json` và `metrics.json` (hoặc cả thư mục `results/runs`) để làm bảng và biểu đồ so với baseline TF-IDF.

## Mẹo

- **Dùng VS Code thay cho gõ lệnh scp:** cài extension Remote-SSH, rồi Add New SSH Host bằng lệnh `ssh -p PORT root@IP`. Mở thư mục `~/vigo` là làm như trên máy mình, kéo thả file được luôn.
- **Hết bộ nhớ GPU (CUDA out of memory):** thêm `--batch_size 16`.
- **Chạy thử trên Mac trước khi thuê máy:** `pip install torch transformers sentencepiece` rồi chạy lệnh thử ở bước 3. Script tự dùng GPU của Mac (MPS); chạy thật trên Mac thì rất chậm.
