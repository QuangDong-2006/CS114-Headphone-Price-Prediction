- Hiện tại việc giá đang có phân phối lệch trái ở cả 2 nên mình sẽ thử dùng log để đưa về phân phối chuẩn xem có học tốt hơn không

- M3: Log cho price - hướng này có valid, và test đều tốt hơn hẳn nên ta sẽ giữ log

- Trọng lượng phân biệt In-Ear, On-Ear và Over-Ear khá rõ, nhưng trong từng kiểu dáng, đường xu hướng với log giá đều gần ngang. Từ đó, Na có lý do để chưa ưu tiên tạo feature tương tác weight_g × form_factor

- M4 – Thử loại weight_g: EDA cho thấy trọng lượng khác biệt rõ theo kiểu dáng tai nghe. Vì mô hình đã sử dụng form_factor, nhóm thử bỏ weight_g ở từng nhánh và ở cả hai nhánh để đánh giá giá trị dự đoán bổ sung của trọng lượng. 
- Khi bỏ ở cả hai nhánh (M4.3), MAE trung bình 5 fold thay đổi dưới 0,04 USD ở từng nhánh. Nhóm chọn M4.3 để giảm một đầu vào cho người dùng trong khi duy trì mức sai số gần tương đương M3. -> cân nhắc bỏ weight vf khôg đóng góp nhiều

-M5: thử gom in-ear và

