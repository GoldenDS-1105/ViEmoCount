#!/usr/bin/env bash
# Chạy toàn bộ thí nghiệm transformer giai đoạn 1 trên một GPU, mỗi cấu hình 3 seed.
# Dùng trong tmux để mất kết nối SSH không làm dừng việc train:
#     tmux new -s train
#     bash scripts/vast_run_all.sh 2>&1 | tee results/vast_log.txt
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${MODEL:-uitnlp/visobert}
SEEDS=${SEEDS:-"42 43 44"}

# E0b: tái lập ViSoBERT trên chia chuẩn (mốc so với 61,5 của bài gốc)
python scripts/train_transformer.py --model "$MODEL" --split standard --loss bce --seeds $SEEDS
# E3: Asymmetric Loss, xem có giảm lỗi đếm số nhãn không
python scripts/train_transformer.py --model "$MODEL" --split standard --loss asl --seeds $SEEDS
# E2: chuyển nền tảng (train chỉ Facebook so với train trộn cùng cỡ)
python scripts/train_transformer.py --model "$MODEL" --split platform_fb  --loss bce --seeds $SEEDS
python scripts/train_transformer.py --model "$MODEL" --split platform_mix --loss bce --seeds $SEEDS

echo "Đã chạy xong tất cả. Kết quả trong results/runs/"
