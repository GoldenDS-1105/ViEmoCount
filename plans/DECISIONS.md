# Các quyết định cần duyệt

Với mỗi mục, đánh dấu `[x]` vào lựa chọn của bạn, hoặc trả lời trong chat (ví dụ "D1: B, còn lại theo khuyến nghị"). ⭐ là khuyến nghị.

## Thông tin cần bạn cung cấp

- [ ] Số thành viên nhóm: ___
- [ ] Hạn nộp đồ án (và hạn báo cáo giữa kỳ nếu có): ___
- [ ] Định dạng nộp (báo cáo, slide, code, demo): ___
- [ ] Đã hỏi giảng viên: được dùng dataset có sẵn không, có cần tự thu thập không: ___

## D1. Quy mô (00_tong_quan.md)

- [ ] A. Tối thiểu: TF-IDF + ViSoBERT, ngưỡng riêng + ASL, demo
- [ ] B. Chuẩn ⭐: thêm PhoBERT, đầu đếm nhãn, chuyển nền tảng, LLM
- [ ] C. Đầy đủ: thêm CafeBERT, đầu nhóm cảm xúc, chuyển nền tảng hai chiều, LLM thứ hai, 200 câu mỉa mai

## D2. Mô hình chính (02)

- [ ] ViSoBERT ⭐ (tốt nhất trong bài, nhẹ)
- [ ] PhoBERT (quen thuộc hơn, nhưng cần tách từ)

## D3. Các cách sửa đoán thiếu nhãn (02)

- [ ] F1 ngưỡng riêng + F3 ASL (gọn)
- [ ] F1 + F2 đầu đếm nhãn + F3 ASL ⭐
- [ ] Thêm F4 đầu nhóm cảm xúc

## D4. Tiền xử lý emoji (01)

- [ ] P1 giữ emoji ⭐ (tốt nhất cho ViSoBERT theo bài)
- [ ] P2 đổi emoji thành chữ
- [ ] Chạy cả hai với 3 seed để kiểm lại tranh cãi của bài (chỉ ở phương án C)

## D5. Chuyển nền tảng (01, 03)

- [ ] Một chiều FB → khác, có đối chứng mẫu trộn ⭐
- [ ] Thêm chiều ngược
- [ ] Không làm

## D6. LLM (02)

- [ ] Qwen2.5-7B-Instruct trên Kaggle, zero-shot + few-shot ⭐
- [ ] Một API trả phí (ghi tên): ___
- [ ] Không làm

## D7. Gán tay câu mỉa mai (02)

- [ ] Không ⭐
- [ ] Có, 200 câu, 2 người

## D8. Demo (05)

- [ ] Streamlit một trang, có nút chuyển ngưỡng ⭐
- [ ] Không làm demo

## D9. Git (04)

- [ ] Tạo repo mới, ví dụ `GoldenDS-1105/ViEmotion-MultiLabel` ⭐ (tên gợi ý, bạn tự đặt)
- [ ] Đổi tên repo `VietJobs_Bias` rồi dùng tiếp
- Cách làm việc: [ ] Mỗi giai đoạn một nhánh, merge qua Pull Request ⭐ [ ] Làm thẳng trên `main`
- [x] **Claude không commit, không push** (chốt 25/11/2026)

## D10. Định dạng báo cáo (05)

- [ ] LaTeX trên Overleaf, mẫu ACL ⭐
- [ ] Word theo mẫu khoa

## Sau khi duyệt

Claude làm Giai đoạn 1: làm sạch, gắn cờ nhãn nhiễu, chia theo nền tảng, EDA, TF-IDF + LR. Claude dừng ở cổng G1 sau khi bạn chạy baseline transformer trên Kaggle.
