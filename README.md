# CS114 – Dự đoán giá tai nghe

Khung dự án tham khảo [CS114-Lazada-Headphone-Price-Prediction](https://github.com/QuangDong-2006/CS114-Lazada-Headphone-Price-Prediction), điều chỉnh cho dữ liệu `earbuds_raw.csv` hiện có.

Xem [pipeline đồ án chi tiết](PIPELINE_DO_AN_ML.md) để theo dõi quy trình xử lý 3.000 dòng dữ liệu, cách chia theo nhóm thương hiệu–model, ba họ mô hình, kế hoạch thực nghiệm và điều kiện hoàn thành.

## Cấu trúc thư mục

```text
CS114/
├── bao_cao/                         # Báo cáo, hình ảnh và slide
├── data/
│   ├── raw/
│   │   └── earbuds_raw.csv          # Dữ liệu gốc
│   └── README.md                    # Mô tả dữ liệu và quy ước lưu
├── models/                          # Mô hình đã huấn luyện và metadata
├── notebooks/
│   ├── 00_lam_sach_du_lieu.ipynb
│   ├── 01_chuan_bi_du_lieu.ipynb
│   ├── 01a_eda.ipynb
│   ├── 02a_linear.ipynb
│   ├── 02b_tree_ensemble.ipynb
│   ├── 02c_svr_knn.ipynb
│   └── 03_so_sanh_va_ensemble.ipynb
├── .gitignore
├── app.py                           # Khung demo dự đoán
├── chung.py                         # Đọc/làm sạch, chia nhóm, tiền xử lý, đánh giá CV
├── PIPELINE_DO_AN_ML.md
├── README.md
└── requirements.txt
```

## Bắt đầu

Chạy từ thư mục gốc dự án:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

Phần làm sạch và EDA được tách thành notebook riêng. Mở từng notebook và chọn **Restart Kernel & Run All** theo thứ tự:

1. [00 · Làm sạch dữ liệu](notebooks/00_lam_sach_du_lieu.ipynb): đọc dữ liệu thô, kiểm tra schema, chuẩn hóa và xuất `earbuds_clean.csv`, nhật ký chất lượng, nhóm cần xác minh cùng `clean_manifest.json`.
2. [01 · Chuẩn bị dữ liệu và baseline](notebooks/01_chuan_bi_du_lieu.ipynb): kiểm tra file sạch/manifest đã có, chia theo nhóm `Brand + Model`, lưu ABT/fold, thiết kế tiền xử lý trong Pipeline và chạy 4 baseline.
3. [01a · EDA](notebooks/01a_eda.ipynb): đọc ABT và phân hoạch đã lưu, phân tích/biểu đồ chỉ trên train; không làm sạch lại, chia lại hoặc huấn luyện mô hình.

Có thể mở Jupyter từ thư mục gốc hoặc `notebooks/`. Khi đã có ABT/manifest hợp lệ, notebook EDA có thể chạy độc lập. Nếu đổi dữ liệu thô hoặc quy tắc làm sạch, chạy lại 00 → 01 → 01a trước các notebook mô hình 02.

Kết quả hiện tại: 3.000 dòng được giữ nguyên; **2.404 train / 596 test**, 5 fold không giao nhóm. Linear baseline có RMSE CV **110,65 ± 4,37 USD**, so với Dummy mean **131,17 ± 4,39 USD**. Test chưa được chấm điểm; các notebook mô hình 02, notebook 03 và `app.py` vẫn cần triển khai.

Các đầu ra được lưu trong `data/` (file sạch, ABT, manifest làm sạch/phân hoạch), `bao_cao/` (nhật ký chất lượng, EDA, bảng fold/OOF/baseline, hình) và `models/B_*.joblib` kèm JSON (baseline chỉ fit train). Biểu đồ EDA 01–04 và biểu đồ baseline 05–06 vẫn nằm trong `bao_cao/hinh_01/`. Xem [mô tả dữ liệu](data/README.md) để đọc lại ABT đúng kiểu và giữ chuỗi `None`.

Môi trường đã chạy: Python **3.14.4**; phiên bản thư viện trong `requirements.txt`, thông tin môi trường trong `bao_cao/moi_truong_01.json`. Kiểm tra các quy tắc xử lý và chống rò rỉ bằng:

```powershell
python -m unittest discover -s tests -v
```

Biến mục tiêu là `Price (USD)`. Nguồn gốc, thời điểm và quyền sử dụng dữ liệu vẫn cần bổ sung trước khi kết luận về giá thị trường; dữ liệu hiện tại có schema khác dữ liệu Lazada của repo tham khảo.
