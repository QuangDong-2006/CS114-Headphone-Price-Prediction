# CS114 – Dự đoán giá tai nghe

Khung dự án tham khảo [CS114-Lazada-Headphone-Price-Prediction](https://github.com/QuangDong-2006/CS114-Lazada-Headphone-Price-Prediction), điều chỉnh cho dữ liệu `earbuds_raw.csv` hiện có.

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
│   ├── 01_chuan_bi_du_lieu.ipynb
│   ├── 02a_linear.ipynb
│   ├── 02b_tree_ensemble.ipynb
│   ├── 02c_svr_knn.ipynb
│   └── 03_so_sanh_va_ensemble.ipynb
├── .gitignore
├── app.py                           # Khung demo dự đoán
├── chung.py                         # Đường dẫn và hằng số dùng chung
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

Mở `notebooks/01_chuan_bi_du_lieu.ipynb` để đọc dữ liệu. Các notebook còn lại và `app.py` là khung để triển khai tiếp; chưa có mô hình được huấn luyện.

Biến mục tiêu dự kiến là `Price (USD)`, đơn vị USD. Nguồn gốc dữ liệu cần được bổ sung trước khi viết báo cáo; dữ liệu hiện tại có schema khác dữ liệu Lazada của repo tham khảo.
