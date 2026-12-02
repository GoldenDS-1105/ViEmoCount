# 07. Rủi ro và dự phòng

| Rủi ro | Khả năng | Ảnh hưởng | Cách xử lý |
|---|---|---|---|
| Không tái lập được 61,5 macro-F1 | Trung bình | Trung bình | Dùng đúng notebook và tiền xử lý của tác giả làm mốc. Nếu vẫn lệch, báo số tự chạy và ghi rõ, vì mọi so sánh nội bộ vẫn công bằng |
| Các cách sửa chỉ tăng rất ít | Trung bình | Trung bình | Ngưỡng riêng gần như chắc chắn cải thiện độ khớp số nhãn. Kể cả khi macro-F1 tăng ít, phân tích "vì sao đoán thiếu" vẫn là kết quả có giá trị |
| Mã nền tảng suy từ id không đúng | Thấp–trung bình | Cao cho RQ2 | Kiểm tay khoảng 50 câu mỗi tiền tố (văn phong, @tag). Nếu nghi ngờ, ghi rõ là "suy luận" và cân nhắc gửi email hỏi tác giả |
| Test X/Reddit/Threads quá ít | Cao | Thấp | Gộp thành một nhóm. Báo khoảng tin cậy bootstrap |
| LLM trả sai định dạng, chạy chậm | Trung bình | Thấp | Thử trước trên 100 câu; dùng JSON mode hoặc ràng buộc đầu ra; 4-bit trên T4 |
| Hết quota GPU Kaggle | Thấp | Trung bình | Lưu xác suất để không phải chạy lại; Colab dự phòng; giảm seed còn 2 nếu cần |
| Nhãn nhiễu (neutral đi kèm nhãn khác, câu chỉ có tag) | Đã thấy | Thấp | Gắn cờ, phân tích riêng. Test gốc giữ nguyên để so với bài |
| Vi phạm điều khoản dữ liệu | Thấp | Cao | `data/` trong `.gitignore`; Kaggle dataset để private; chỉ trích vài câu ví dụ, đã xóa @username |
| Giảng viên yêu cầu tự thu thập dữ liệu | Thấp | Cao | Hỏi ở G0. Dự phòng: thu thập và gán nhỏ khoảng 300 câu TikTok mới làm tập test ngoài miền |
| Trùng hướng với nhóm tác giả | Thấp | Thấp | Đây là đồ án môn; ghi rõ phần nào là tái lập, phần nào là mới |
