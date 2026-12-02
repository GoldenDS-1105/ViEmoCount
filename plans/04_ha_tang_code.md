# 04. Hạ tầng code

## 1. Cấu trúc thư mục dự kiến

```
Project/
├── README.md
├── plans/
├── configs/                   # mỗi thí nghiệm một file YAML
├── src/viemo/
│   ├── data.py                # đọc, làm sạch, chia theo nền tảng
│   ├── preprocess.py          # teencode, emoji (P1/P2), tách từ
│   ├── models.py              # TF-IDF+LR, transformer + đầu đếm nhãn, đầu nhóm
│   ├── losses.py              # BCE pos_weight, ASL
│   ├── thresholds.py          # tìm ngưỡng riêng trên dev
│   ├── metrics.py             # macro/weighted/micro-F1, sai số số nhãn, F1 theo nhóm, bootstrap
│   └── llm.py                 # prompt, gọi LLM, đọc JSON
├── scripts/
│   ├── prepare_data.py
│   ├── train_tfidf.py
│   ├── train_transformer.py
│   ├── tune_thresholds.py
│   ├── run_llm.py
│   └── analyze_errors.py
├── notebooks/
│   ├── eda.ipynb
│   ├── kaggle_runner.ipynb    # chạy train trên Kaggle
│   └── analysis.ipynb
├── app/                       # demo Streamlit
├── data/                      # KHÔNG đưa lên git (điều khoản dữ liệu)
│   ├── raw/ViGoEmotions/
│   ├── processed/
│   └── splits/
├── results/
│   ├── runs/<run_id>/         # metrics.json, probs_dev.npy, probs_test.npy
│   └── summary.csv
├── reports/
└── _luu_tru_vietjobs_bias/    # kế hoạch cũ, chỉ để tham khảo
```

## 2. Chạy ở đâu

| Nơi | Dùng cho |
|---|---|
| Mac | Làm sạch, EDA, TF-IDF, tìm ngưỡng, phân tích, demo |
| Kaggle Notebook (T4) | Train PhoBERT, ViSoBERT; chạy LLM |
| Colab | Dự phòng |

Dữ liệu đưa lên Kaggle phải để ở chế độ **Private dataset** (không public, theo điều khoản).

Claude viết code và chạy thử trên CPU với vài trăm câu. Claude **không chạy được các lần train GPU**; các lần chạy thật do bạn bấm trên Kaggle.

## 3. Git

- **Repo:** chưa có repo phù hợp. `VietJobs_Bias` mang tên đề tài cũ. Xem DECISIONS D9: tạo repo mới hay đổi tên repo cũ.
- **Claude không commit và không push.** Claude chỉ sửa file trong `DS310 - NLP/Project/` trên máy bạn; bạn xem, commit và push dưới tên mình.
- Mỗi giai đoạn một nhánh, merge vào `main` qua Pull Request.
- `.gitignore` gồm: `data/`, `results/runs/`, checkpoint, `*.pt`, `*.bin`, `*.npy`.

## 4. Tái lập kết quả

- Seed cố định cho chia tập, train, lấy ví dụ few-shot.
- Lưu prompt LLM, tên và phiên bản mô hình, nhiệt độ, ngày chạy.
- `requirements.txt`: pandas, scikit-learn, transformers, torch, pyvi hoặc py_vncorenlp, emoji, streamlit, vllm hoặc bitsandbytes (cho LLM trên Kaggle).
