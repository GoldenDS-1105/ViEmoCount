# 03. Ma trận thí nghiệm

Mọi con số giờ GPU là **ước tính**, sẽ đo lại ở lần chạy đầu tiên.

Giả định: T4 trên Kaggle, khoảng 16,5k câu train, max_len 200, khoảng 30 phút mỗi lần train ViSoBERT hoặc PhoBERT với early stopping.

## Lưu cho MỌI lần chạy

- Macro-F1, weighted-F1, micro-F1 trên dev và test; F1 từng nhãn; sai số số nhãn.
- Xác suất dự đoán của từng câu trên dev và test, lưu ra file `.npy`, để tìm ngưỡng và phân tích lỗi mà không phải chạy lại.
- Cấu hình, seed, commit git, thời gian chạy.

## E0. Baseline (tái lập bài gốc)

| | Mô hình | Seed | Số lần chạy | GPU |
|---|---|---|---|---|
| E0a | TF-IDF + LR | — | 1 | 0 (chạy trên Mac) |
| E0b | PhoBERT, F0 | 3 | 3 | khoảng 1,5 giờ |
| E0c | ViSoBERT, F0 | 3 | 3 | khoảng 1,5 giờ |

Kiểm tra: ViSoBERT phải đạt khoảng 61 macro-F1. Nếu lệch quá 2 điểm, xem lại tiền xử lý trước khi đi tiếp.

## E1. Sửa đoán thiếu nhãn (RQ1)

| | Cách | Áp lên | Lần chạy mới | GPU |
|---|---|---|---|---|
| E1a | F1 ngưỡng riêng | Xác suất đã lưu của E0b, E0c (và E0a) | 0 | 0 |
| E1b | F2 đầu đếm nhãn | ViSoBERT | 3 | khoảng 1,5 giờ |
| E1c | F3 ASL | ViSoBERT | 3 | khoảng 1,5 giờ |
| E1d | F2 + F3 | ViSoBERT (chỉ khi cả hai cùng có ích) | 3 | khoảng 1,5 giờ |
| E1e (C) | F4 nhóm cảm xúc | ViSoBERT | 3 | khoảng 1,5 giờ |

Mọi cấu hình đều báo hai dạng: ngưỡng 0,5 và ngưỡng riêng.

## E2. Chuyển nền tảng (RQ2)

| | Train | Seed | GPU |
|---|---|---|---|
| E2a | Train FB (10.741) | 3 | khoảng 1,2 giờ |
| E2b | Mẫu trộn cùng cỡ (đối chứng) | 3 | khoảng 1,2 giờ |
| E2c (C) | Chiều ngược: train trên các nền tảng không phải FB, test trên FB | 3 | khoảng 1 giờ |

Dùng cấu hình tốt nhất của E1.

## E3. LLM (RQ3)

| | Cấu hình | GPU |
|---|---|---|
| E3a | Qwen2.5-7B zero-shot, 2.067 câu test | khoảng 1 giờ |
| E3b | Qwen2.5-7B few-shot | khoảng 1,5 giờ (prompt dài hơn) |
| E3c (C) | LLM thứ hai, cấu hình tốt hơn của E3a/E3b | khoảng 1,5 giờ |

Nên thử trước trên 100 câu để chỉnh prompt và cách đọc kết quả.

## E4. Phân tích lỗi và demo

Không cần GPU: dùng các file xác suất đã lưu. Demo chạy ViSoBERT trên Mac (CPU).

## Tổng hợp

| | A | B (khuyến nghị) | C |
|---|---|---|---|
| GPU T4 | khoảng 4 giờ | khoảng 10 giờ | khoảng 18 giờ |
| Mac | khoảng 1 giờ | khoảng 2 giờ | khoảng 3 giờ |
| Công gán tay | 0 | 0 | khoảng 4 giờ (200 câu mỉa mai × 2 người) |

Kaggle cho khoảng 30 giờ GPU mỗi tuần, nên phương án B vừa trong 1 tuần chạy.

## Thứ tự chạy

1. E0a ngay sau khi làm sạch, để có mốc sớm.
2. E0b, E0c, rồi E1a (chỉ tốn vài giây).
3. E1b, E1c, rồi E1d nếu cần.
4. E2 với cấu hình tốt nhất.
5. E3, có thể song song từ giai đoạn 3.
6. E4 và demo.
