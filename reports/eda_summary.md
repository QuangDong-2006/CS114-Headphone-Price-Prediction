# Báo cáo tổng kết EDA – Dự đoán giá tai nghe (`price_usd`)

**Dữ liệu phân tích:** `data/split/train.csv` (2.400 mẫu; `Wired` = 1.027, `Wireless` = 1.373), tách từ `data/processed/dataset_cleaned.csv` (3.000 mẫu × 27 cột). Tập kiểm tra `data/split/test.csv` (600 mẫu) được giữ độc lập hoàn toàn để tránh Data Leakage.

---

## 1. Tổng quan chất lượng dữ liệu
- **Kích thước:** 3.000 mẫu × 27 cột (26 đặc trưng đầu vào + 1 biến mục tiêu `price_usd`).
- **Cấu trúc biến:** 12 Numerical, 11 Categorical, 3 Boolean.
- **Dữ liệu thiếu & trùng lặp:** Không có giá trị `NaN`, không có dòng trùng lặp hoàn toàn.
- **Giá trị đặc biệt mang nghĩa nghiệp vụ:**
  - `battery_hrs = 0` và `bt_version = '0'`, `codecs = '0'`, `charging_port = '0'` xuất hiện ở **100% mẫu `Wired`** (`1.027/1.027`).
  - `cable_length_m = 0` xuất hiện ở **100% mẫu `Wireless`** (`1.373/1.373`).
  - `water_rating = 'none'` chiếm **46,58%** toàn tập Train (**73,71%** ở `Wired`, trong đó `On-Ear` và `Over-Ear` có dây đạt 100% `'none'`; **26,29%** ở `Wireless`).
  - `noise_cancellation = False` ở **100% `Wired`**; ngược lại `microphone = True` ở **100% `Wireless`**.

---

## 2. Phân tích biến mục tiêu `price_usd`
- **Toàn tập Train (2.400 mẫu):** giá từ **40 – 950 USD**, trung bình **228,00 USD**, trung vị **200,00 USD**, độ lệch phải mạnh (`skewness = 1,948`). Sau biến đổi `log1p`, độ lệch giảm **92,53%** xuống **`0,145`**.
- **Tách theo `type`:**
  - **`Wired` (1.027 mẫu):** mean **261,69 USD**, median **210,00 USD**, std **176,01 USD**, min–max **40–950 USD**, `skewness = 1,422` (sau `log1p` còn **`0,003`**).
  - **`Wireless` (1.373 mẫu):** mean **202,80 USD**, median **190,00 USD**, std **80,28 USD**, min–max **60–520 USD**, `skewness = 0,806` (sau `log1p` còn **`-0,111`**).

---

## 3. Bốn bằng chứng định lượng cho kiến trúc tách 2 nhánh (`TypeRoutedRegressor`)

1. **Structural Zero đối nghịch nhau theo `type`:** `battery_hrs` và `cable_length_m` tạo tương quan âm giả **`-0,7741`** khi gộp chung; `bt_version`, `codecs`, `charging_port` đều thành `'0'` ở `Wired`.
2. **Biến gây nhiễu (`type`):** Khi gộp chung, `battery_hrs` tương quan âm giả **`-0,1816`** với giá (`MI = 0,0601`). Khi xét riêng `Wireless`, tương quan gần như biến mất (`Pearson = 0,0294`, `MI = 0,0000`).
3. **Đảo ngược vai trò các đặc trưng chủ lực:**
   - Ở **`Wired`**, yếu tố quyết định giá là **`driver_type`** (Kruskal–Wallis $\varepsilon^2 = 0,3432$), **`form_factor`** ($\varepsilon^2 = 0,1329$), **`weight_g`** (`MI = 0,1129`), **`cable_length_m`** (`MI = 0,0742`), **`freq_low_hz`** (`MI = 0,0574`) và **`impedance_ohm`** (`MI = 0,0564`, tương quan mạnh trong `Electrostatic` $r = 0,406$ và `Planar` $r = 0,377$).
   - Ở **`Wireless`**, `driver_type` gần như không còn tác động ($\varepsilon^2 = 0,0019$, $p = 0,156$); thay vào đó **`noise_cancellation`** ($\varepsilon^2 = 0,3042$, tăng trung vị giá thêm 80–90 USD trên mọi `form_factor`) và **`codecs`** ($\varepsilon^2 = 0,0804$, đặc biệt `LDAC` +36,12 USD, `aptX HD` +31,21 USD, `aptX Adaptive` +27,03 USD) mới là yếu tố định giá chính.
4. **Phân bổ thương hiệu (`brand`) tách biệt:** Trong 80 hãng ở tập Train, có 44 hãng làm `Wired` và 50 hãng làm `Wireless`, nhưng **chỉ có 14 hãng xuất hiện ở cả hai nhóm** (30 hãng chỉ có dây, 36 hãng chỉ không dây).

---

## 4. Kế hoạch Feature Engineering & Modeling đề xuất
- **Kiến trúc mô hình:** Dùng **`TypeRoutedRegressor`** (kế thừa `BaseEstimator, RegressorMixin` của `scikit-learn`) nhận `X_train` / `X_test` chung nhưng tách 2 pipeline và 2 bộ trọng số độc lập theo `type`.
- **Feature Engineering theo nhánh:**
  - **Nhánh `Wired`:** Loại bỏ `battery_hrs`, `bt_version`, `codecs`, `charging_port`, `noise_cancellation`, `type`; giữ `cable_length_m` và `microphone`.
  - **Nhánh `Wireless`:** Loại bỏ `cable_length_m`, `microphone`, `type`; giữ `battery_hrs`, `noise_cancellation`; tách `bt_version` thành `bt_version_num` + `has_multipoint`; tách `codecs` thành Multi-Hot (`LDAC`, `LHDC`, `aptX Adaptive`, `aptX HD`, `aptX`, `AAC`, `SBC`) + `codec_count`; One-Hot `charging_port`.
  - **Biến dùng chung (fit riêng trong từng fold train):** Out-of-Fold Target Encoding cho `brand`, `log1p(impedance_ohm)` + interaction với `driver_type`, `weight_g` tương đối theo `form_factor`, tách `water_rating` thành `water_level` + `has_dust_protection`, `freq_bandwidth_hz = freq_high_hz - freq_low_hz`, `is_hires_freq`, `product_age = 2024 - release_year`, `log1p(review_count)`.
- **Kiểm chứng bằng Ablation Study & 5-Fold Stratified CV:**
  - Kiểm tra giữ/loại các biến tín hiệu yếu (`color`, `primary_use`, `charging_port`) và các biến sau bán (`avg_rating`, `review_count`).
  - So sánh `TransformedTargetRegressor(log1p)` vs target gốc, và so sánh **1 model chung** vs **`TypeRoutedRegressor` (2 bộ trọng số)** trên cùng `test.csv` (600 mẫu) với các metric `MAE`, `RMSE` (USD) và $R^2$.

Chi tiết quyết định cho từng biến được lưu tại [feature_decisions.csv](file:///c:/Users/Public/Documents/UIT/UIT/Machine%20learning/reports/feature_decisions.csv).

