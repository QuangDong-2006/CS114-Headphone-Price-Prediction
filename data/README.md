# Dữ liệu

- `raw/earbuds_raw.csv`: dữ liệu gốc chuyển từ thư mục gốc dự án, giữ nguyên nội dung.
- Biến mục tiêu: `Price (USD)` (USD).
- Các cột mô tả gồm `Brand`, `Model`, `Type`, `Connectivity`, thông số âm thanh, pin và các thuộc tính khác.
- Nguồn thu thập, thời điểm thu thập và quyền sử dụng: cần bổ sung theo nguồn thực tế của bộ dữ liệu.

Giữ nguyên dữ liệu gốc trong `raw/`. Chạy `notebooks/00_lam_sach_du_lieu.ipynb` để tạo dữ liệu sạch và bằng chứng xử lý; tiếp theo chạy `notebooks/01_chuan_bi_du_lieu.ipynb` để kiểm tra đầu vào sạch rồi tạo phân hoạch/ABT. Notebook `notebooks/01a_eda.ipynb` chỉ đọc phân hoạch đã có và phân tích train.

| File | Nội dung |
|---|---|
| `raw/earbuds_raw.csv` | 3.000 dòng × 30 cột; không sửa |
| `earbuds_clean.csv` | 3.000 dòng × 31 cột; chuẩn hóa và thêm `product_group_id`, chưa impute/scale |
| `clean_manifest.json` | Notebook 00 ghi hash dữ liệu thô/file sạch/mã xử lý, schema và thông tin nguồn; notebook 01 kiểm tra trước khi dùng file sạch |
| `abt_gia.csv` | 3.000 dòng × 33 cột; thêm `split` và `fold` |
| `split_manifest.json` | Giao thức, seed, hash, phiên bản và ánh xạ từng ID → nhóm/split/fold |

Khi dữ liệu thô hoặc quy tắc làm sạch thay đổi, chạy lại **00 → 01 → 01a** để các hash, phân hoạch và kết quả đồng bộ. EDA không tự tạo file sạch, ABT hay phân hoạch mới; có thể chạy riêng sau khi ABT và manifest đã hợp lệ.

Nhóm từ Brand + Model chuẩn hóa NFC/khoảng trắng/casefold, mã hóa thành một cặp JSON. Có 2.948 nhóm, 51 nhóm lặp gồm 103 dòng; không xóa/gộp chúng chỉ theo tên. Phân hoạch cố định seed 42 có 2.404 train và 596 test; train dùng fold 0–4, test dùng fold -1. Không giao nhóm giữa các tập/fold. Test chưa được chấm điểm.

Đọc lại ABT và sử dụng phân hoạch đã lưu:

```python
import pandas as pd
import chung

abt = pd.read_csv(chung.ABT_DATA_PATH, keep_default_na=False, na_values=[""],
                  dtype={"ID": "string", "product_group_id": "string"})
p = chung.doc_phan_hoach(abt)
# Dùng p["X_train"], p["y_train"], p["cv"] để tìm tham số.
```

Chuỗi `Water Rating="None"` là một mức danh mục, không đổi thành NaN. Wired không áp dụng pin/BT/codecs/cổng sạc; Wireless không áp dụng chiều dài dây. `tao_preprocessor()` xử lý các trường hợp này, tách multipoint/codec và fit imputer/scaler/encoder trong fold khi đặt bên trong Pipeline của mô hình.

ABT vẫn giữ các cột gốc để kiểm tra nhưng `doc_phan_hoach()` chỉ đưa các cột được phép vào X. Loại ID, Model, Connectivity, giá, Avg Rating, Review Count và Primary Use khỏi mô hình chính; nhóm/split/fold cũng không là đặc trưng. Rating/review có sau khi nhận đánh giá; Primary Use chưa rõ cách gán và có nhãn liên quan phân khúc giá.

Notebook 00 lưu nhật ký làm sạch và nhóm cần xác minh trong `bao_cao/`. Notebook 01 lưu quyết định cột, bảng CV/OOF và baseline; notebook 01a lưu thống kê/biểu đồ EDA chỉ trên train. Các hình giữ trong `bao_cao/hinh_01/`: 01–04 thuộc EDA, 05–06 thuộc baseline. Metadata và baseline chỉ fit train được lưu trong `models/`; chưa có mô hình cuối được đánh giá trên test.
