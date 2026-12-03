I. Data Understanding:
- Daataset có feature (1 label - 29 Features)
- Có khoảng 3000 sample - sô sluuongwj khá lớn nên có thể dùng cácc thuật toán esemble hện đại (XGBoost)
- 1 số feeature xác định bỏ vì không có ý nghĩa: ID-Chỉ dùng để đếm số sample, Model-tên của mãu tai nghe
- Các feture bị thiếu dữ liệu: Cable Length, Charging Port, Codecs, BT Version <-> Không phải do thiếu mà do các sample thiếu là tai nghe có dây nên nó không có các tham số này.
- Water Rating thiếu ở cả 2 nên ta se chọn cấch xử lý sau
- Dataset khoong có dư liệu bị trùng lặp

II. Data Cleaning
- sau khi kiểm tra sơ min-max của tai nghe thì nhận thấy chênh lệch giữa min-max củ weight khá lớn nên có kiểm tra thêm thì nhận thấy nếu xét trên loại kiểu dáng thì phân phối này trên thực tế không có nghi ngờ để bỏ feature này
- Feature Water Rating: có các giá trị thiếu dudwocj điền trong dấtet là None- tức là không có. Nên ta sẽ xem None này lầ 1 giá trị và điền vò None
Brand hiện tại đang có 80 hãng, nên ta sẽ tìm cách để phân cụm chúng (Có thể là theo giá)
- Chuẩn hóa tên thương hiệu HiFiMAN thành HIFIMAN để tránh trùng lặp về ý nghĩa.
- Kiểm tra tính nhất quán của đơn vị đo: tất cả feature đã sử dụng đơn vị thống nhất nên giữ nguyên.
- Chuẩn hóa tên các feature theo quy tắc snake_case, đồng thời giữ lại thông tin về đơn vị đo.
- Kiểm tra phạm vi Min–Max của các feature định lượng.
- Kiểm tra tính nhất quán giữa các feature liên quan.Chưa phát hiện giá trị bất hợp lý hoặc sample cần loại bỏ theo các quy tắc đã kiểm tra.
- Phát hiện type và connectivity cung cấp thông tin trùng lặp -> loại bỏ connectivity và giữ lại type.

Giữ nguyên các feature và sample còn lại.
- Sau khi EDA thì nhận thaasya việc phân tích wire và wireless lầ không hợp lý vì không thể điền phần dữ liệu mầ wire không có trong wireless vì sẽ bị lệch phân phối rất là nặng nên ta, lựa chọn rút gọnlại chhỉ sử type = wireless


