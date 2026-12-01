# Dữ liệu

- `raw/earbuds_raw.csv`: dữ liệu gốc chuyển từ thư mục gốc dự án, giữ nguyên nội dung.
- Biến mục tiêu dự kiến: `Price (USD)` (USD).
- Các cột mô tả gồm `Brand`, `Model`, `Type`, `Connectivity`, thông số âm thanh, pin và các thuộc tính khác.
- Nguồn thu thập, thời điểm thu thập và quyền sử dụng: cần bổ sung theo nguồn thực tế của bộ dữ liệu.

Giữ dữ liệu gốc trong `raw/`. Khi có kết quả xử lý, lưu thành file mới trong `data/`, ví dụ `earbuds_clean.csv` và `abt_gia.csv`; không ghi đè file thô. Các file kết quả này chưa được tạo.

Nếu dùng `Avg Rating` và `Review Count`, cần xác định chúng có sẵn ở thời điểm dự đoán hay không. Cách chia train/test và chọn đặc trưng sẽ được quyết định sau khi kiểm tra dữ liệu hiện tại.
