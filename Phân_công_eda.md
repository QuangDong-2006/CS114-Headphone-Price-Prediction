# PHÂN CÔNG CÔNG VIỆC EDA

**Đồ án:** Headphone Price Prediction – Dự đoán giá tai nghe  
**Dữ liệu đầu vào:** `dataset_cleaned.csv`  
**Biến mục tiêu:** `price_usd`  
**Số thành viên:** 2

## 1. Mục tiêu

- Hiểu đặc điểm, phân phối và các vấn đề còn tồn tại trong dữ liệu sau Cleaning.
- Phân tích mối quan hệ giữa các đặc trưng và giá tai nghe.
- Phát hiện ngoại lệ, đặc trưng dư thừa và các tương tác có ý nghĩa.
- Đề xuất Feature Selection, Feature Engineering và Encoding cho giai đoạn Modeling.

## 2. Quy trình EDA

| Bước | Nội dung | Kết quả cần đạt |
|---|---|---|
| 1 | Data Understanding | Hiểu kiểu dữ liệu, ý nghĩa và chất lượng các biến |
| 2 | Target Analysis | Hiểu phân phối giá và đánh giá khả năng biến đổi target |
| 3 | Univariate Analysis | Hiểu phân phối của từng đặc trưng |
| 4 | Bivariate Analysis | Đánh giá mối quan hệ giữa từng feature và target |
| 5 | Multivariate Analysis | Phát hiện tương tác, phụ thuộc và yếu tố gây nhiễu |
| 6 | Outlier Analysis | Phân biệt ngoại lệ hợp lệ và lỗi dữ liệu |
| 7 | Feature Evaluation | Đánh giá tiềm năng, hạn chế và hướng xử lý từng feature |
| 8 | EDA Conclusion | Tổng hợp nhận xét và quyết định đề xuất |

## 3. Tổng quan phân công

| Thành viên | Phạm vi | Số cột phụ trách | Notebook đầu ra |
|---|---|---:|---|
| Thành viên 1 | Numerical Features & Target | 12 feature + 1 target | `01_eda_numerical_target.ipynb` |
| Thành viên 2 | Categorical & Boolean Features | 11 categorical + 3 boolean | `02_eda_categorical_boolean.ipynb` |
| Cả hai | Tổng hợp EDA và thống nhất quyết định | 26 feature đầu vào | `03_eda_summary.ipynb` |

Hai thành viên thực hiện phân tích đơn biến, hai biến và các tổ hợp đa biến thuộc phạm vi phụ trách của mình. Không chia riêng một người làm đơn biến và một người làm đa biến để tránh phụ thuộc công việc.

## 4. Thành viên 1 – Numerical Features & Target

### 4.1. Danh sách cột

| STT | Tên cột |
|---:|---|
| 1 | `freq_low_hz` |
| 2 | `freq_high_hz` |
| 3 | `impedance_ohm` |
| 4 | `sensitivity_db` |
| 5 | `thd_percent` |
| 6 | `cable_length_m` |
| 7 | `weight_g` |
| 8 | `battery_hrs` |
| 9 | `release_year` |
| 10 | `warranty_yrs` |
| 11 | `avg_rating` |
| 12 | `review_count` |
| 13 | `price_usd` (Target) |

### 4.2. Checklist công việc

#### A. Tổng quan và phân tích target

- [ ] Kiểm tra kích thước, kiểu dữ liệu, giá trị thiếu và dòng trùng lặp.
- [ ] Thống kê `price_usd`: min, max, mean, median, std, quartiles, skewness và kurtosis.
- [ ] Vẽ Histogram, KDE và Boxplot cho giá.
- [ ] Kiểm tra các mức giá ngoại lệ bằng IQR; phân biệt giá cao hợp lệ và lỗi dữ liệu.
- [ ] So sánh phân phối `price_usd` với `log1p(price_usd)` và đề xuất có nên thử biến đổi target.

#### B. Phân tích đơn biến

- [ ] Thống kê mô tả toàn bộ 12 numerical feature.
- [ ] Vẽ Histogram, KDE (khi phù hợp) và Boxplot; dùng biểu đồ tần suất cho biến rời rạc như năm phát hành.
- [ ] Kiểm tra phân phối lệch, giá trị bất thường và ngoại lệ.
- [ ] Xác định structural zero của `battery_hrs` và `cable_length_m` theo `type`.

#### C. Phân tích hai biến

- [ ] Phân tích từng numerical feature với `price_usd` bằng Scatter Plot hoặc biểu đồ phù hợp.
- [ ] Tính Pearson và Spearman Correlation với target.
- [ ] Phân tích riêng thời lượng pin trong nhóm Wireless và chiều dài dây trong nhóm Wired.
- [ ] Nhận xét các quan hệ tuyến tính, phi tuyến, xu hướng và điểm bất thường.

#### D. Phân tích đa biến

- [ ] Vẽ Correlation Heatmap cho các numerical feature.
- [ ] Kiểm tra các cặp numerical feature có khả năng dư thừa thông tin.
- [ ] Thực hiện các tổ hợp đa biến được giao tại mục 6.

#### E. Đánh giá và đề xuất

- [ ] Đề xuất Feature Engineering: log transformation, product age hoặc đặc trưng kết hợp nếu có căn cứ.
- [ ] Đề xuất cách xử lý ngoại lệ, structural zero và scaling khi phù hợp với mô hình.
- [ ] Tổng hợp nhận xét và quyết định đề xuất cho từng feature được giao.

**Đầu ra:** `notebooks/01_eda_numerical_target.ipynb`, biểu đồ trong `reports/figures/numerical/` và nhận xét cho 12 feature số cùng biến mục tiêu.

## 5. Thành viên 2 – Categorical & Boolean Features

### 5.1. Danh sách cột

| STT | Tên cột | Nhóm |
|---:|---|---|
| 1 | `brand` | Categorical |
| 2 | `type` | Categorical |
| 3 | `driver_type` | Categorical |
| 4 | `bt_version` | Categorical |
| 5 | `codecs` | Categorical |
| 6 | `charging_port` | Categorical |
| 7 | `water_rating` | Categorical |
| 8 | `color` | Categorical |
| 9 | `primary_use` | Categorical |
| 10 | `form_factor` | Categorical |
| 11 | `open_closed` | Categorical |
| 12 | `microphone` | Boolean |
| 13 | `noise_cancellation` | Boolean |
| 14 | `foldable` | Boolean |

### 5.2. Checklist công việc

#### A. Phân tích đơn biến

- [ ] Kiểm tra cardinality của từng feature.
- [ ] Thống kê tần suất, số lượng và tỷ lệ các nhóm.
- [ ] Vẽ Countplot hoặc Bar Chart cho từng feature.
- [ ] Kiểm tra nhóm hiếm và hiện tượng mất cân bằng.
- [ ] Xác minh ý nghĩa của `none`, `0` và các giá trị không áp dụng trong `bt_version`, `codecs`, `charging_port`, `water_rating`.

#### B. Phân tích hai biến

- [ ] Phân tích từng categorical feature với `price_usd`.
- [ ] Phân tích từng boolean feature với `price_usd`.
- [ ] So sánh số mẫu, Mean Price và Median Price giữa các nhóm.
- [ ] Vẽ Boxplot, Violin Plot hoặc Bar Chart phù hợp.
- [ ] Đánh giá khác biệt về giá giữa các nhóm; có thể bổ sung Kruskal–Wallis hoặc ANOVA khi phù hợp, kèm effect size nếu thực hiện kiểm định.
- [ ] Phân tích riêng các đặc trưng Bluetooth, codec và cổng sạc trong nhóm Wireless.

#### C. Phân tích đa biến

- [ ] Kiểm tra sự phụ thuộc giữa các categorical feature bằng Crosstab hoặc Cramér's V khi phù hợp.
- [ ] Phân tích các giá trị không áp dụng theo loại tai nghe.
- [ ] Kiểm tra `water_rating = none` theo Type, Form Factor, Brand, Release Year và Price.
- [ ] Thực hiện các tổ hợp đa biến được giao tại mục 6.

#### D. Đánh giá và đề xuất

- [ ] Đề xuất Encoding cho từng feature: One-hot, Multi-hot, Ordinal hoặc phương pháp phù hợp.
- [ ] Đề xuất cách xử lý các nhóm hiếm, đặc biệt đối với `brand`.
- [ ] Đánh giá khả năng khai thác danh sách codec bằng Feature Engineering.
- [ ] Tổng hợp nhận xét và quyết định đề xuất cho toàn bộ 14 feature.

**Đầu ra:** `notebooks/02_eda_categorical_boolean.ipynb`, biểu đồ trong `reports/figures/categorical/` và nhận xét cho 14 feature được giao.

## 6. Phân chia phân tích đa biến

| Thành viên 1 | Thành viên 2 |
|---|---|
| Type × Battery Hours × Price | Type × Brand × Price |
| Type × Cable Length × Price | Brand × Driver Type × Price |
| Driver Type × Impedance × Price | BT Version × Codecs × Price |
| Driver Type × Sensitivity × Price | Release Year × BT Version × Price |
| Form Factor × Weight × Price | Water Rating × Type × Price |
| Review Count × Average Rating × Price | Form Factor × Noise Cancellation × Price |

Mỗi tổ hợp cần có câu hỏi phân tích, biểu đồ hoặc bảng thống kê, nhận xét và ý nghĩa đối với bài toán dự đoán giá. Không cần phân tích mọi tổ hợp có thể có.

## 7. Công việc chung

- [ ] Thống nhất cách chia Train/Test và sử dụng chung tập Train trước khi EDA phục vụ Modeling.
- [ ] Review notebook và kết quả phân tích của nhau.
- [ ] Tổng hợp các phát hiện quan trọng trong `03_eda_summary.ipynb`.
- [ ] Kiểm tra các feature có quan hệ dư thừa hoặc phụ thuộc lẫn nhau.
- [ ] Kiểm tra khả năng Data Leakage và tính khả dụng của feature tại thời điểm dự đoán.
- [ ] Thống nhất hướng xử lý ngoại lệ, structural zero, Encoding và Feature Engineering.
- [ ] Hoàn thành bảng đánh giá cho 26 feature đầu vào trong `feature_decisions.csv`.
- [ ] Thống nhất danh sách feature ứng viên đưa vào mô hình thử nghiệm.
- [ ] Viết báo cáo tổng kết `eda_summary.md`.

## 8. Quy chuẩn trình bày kết quả

Mỗi feature cần được trình bày theo cùng một cấu trúc:

1. **Ý nghĩa:** Feature biểu thị thông tin gì?
2. **Phân phối:** Thống kê, biểu đồ, giá trị bất thường hoặc nhóm hiếm.
3. **Quan hệ với target:** Mối liên hệ với giá được thể hiện như thế nào?
4. **Vấn đề phát hiện:** Ngoại lệ, dữ liệu không áp dụng, dư thừa, yếu tố gây nhiễu hoặc nguy cơ leakage.
5. **Quyết định đề xuất:** Giữ, xem xét loại, biến đổi, Encoding hoặc Feature Engineering; giải thích căn cứ.

Ví dụ: `battery_hrs` có thể bằng 0 đối với tai nghe có dây theo quy ước dữ liệu. Cần đánh giá mối quan hệ với giá riêng trong nhóm Wireless, thay vì kết luận dựa hoàn toàn vào tương quan trên toàn bộ tập dữ liệu.

### Mẫu bảng quyết định đặc trưng

| Feature | Phát hiện từ EDA | Quan hệ với target | Vấn đề | Quyết định đề xuất | Lý do |
|---|---|---|---|---|---|
| `battery_hrs` | Điền sau EDA | Điền sau EDA | Structural zero cần xác minh | Phân tích riêng Wireless | Tránh ảnh hưởng của nhóm Wired |
| `brand` | Điền sau EDA | Điền sau EDA | Cardinality, nhóm hiếm | So sánh Encoding | Hạn chế overfitting |

Các ví dụ trên là hướng phân tích, chưa phải kết luận Feature Selection chính thức.

## 9. Cấu trúc thư mục đề xuất

```text
project/
├── data/
│   └── dataset_cleaned.csv
├── notebooks/
│   ├── 01_eda_numerical_target.ipynb
│   ├── 02_eda_categorical_boolean.ipynb
│   └── 03_eda_summary.ipynb
└── reports/
    ├── figures/
    │   ├── numerical/
    │   └── categorical/
    ├── feature_decisions.csv
    └── eda_summary.md
```

## 10. Nguyên tắc thực hiện

- Không chỉnh sửa trực tiếp `dataset_cleaned.csv` trong quá trình EDA.
- Giữ Test độc lập; các quyết định đặc trưng và biến đổi dữ liệu phục vụ mô hình phải dựa trên Train. Khi Cross-validation, fit các bước tiền xử lý trong từng fold train.
- Không tự ý xóa ngoại lệ hoặc feature chỉ dựa trên IQR hay correlation thấp.
- Phân biệt dữ liệu thực sự thiếu và giá trị không áp dụng; không tự động thay structural zero bằng mean/median.
- Không diễn giải tương quan thành quan hệ nhân quả.
- Mỗi biểu đồ cần có nhận xét, ý nghĩa và hướng xử lý nếu cần thiết.
- Feature Selection và các biến đổi đề xuất cần được xác nhận bằng Cross-validation hoặc Ablation Study trong giai đoạn Modeling.

## 11. Tiêu chí hoàn thành EDA

- [ ] Hoàn thành phân tích target và toàn bộ 26 feature đầu vào theo phạm vi đã chia.
- [ ] Có biểu đồ, thống kê và nhận xét cho các phân tích quan trọng.
- [ ] Hoàn thành các tổ hợp đa biến đã thống nhất hoặc giải thích lý do nếu không đủ dữ liệu.
- [ ] Có bảng quyết định đặc trưng đầy đủ và kế hoạch Feature Engineering.
- [ ] Hai notebook chạy được trên cùng tập dữ liệu, không sửa file dữ liệu gốc.
- [ ] Hoàn thành báo cáo tổng kết, sẵn sàng chuyển sang giai đoạn tiền xử lý cho Modeling.
