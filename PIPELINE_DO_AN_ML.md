# Pipeline đồ án CS114 – Dự đoán giá tai nghe

Cập nhật: **01/12/2026**. Áp dụng cho `data/raw/earbuds_raw.csv` trong dự án này.

Tham khảo cách tổ chức công việc từ [pipeline CS114 Lazada](https://github.com/QuangDong-2006/CS114-Lazada-Headphone-Price-Prediction/blob/main/PIPELINE_DO_AN_ML.md). Các quyết định về dữ liệu, đặc trưng, đơn vị giá và đánh giá bên dưới được thiết kế cho bộ dữ liệu hiện tại.

**Trạng thái:** B0–B4 được tách thành notebook 00 (làm sạch), 01 (phân hoạch, tiền xử lý và 4 baseline) và 01a (EDA train). Đã giữ 3.000 dòng, chia 2.404 train / 596 test và 5 fold không giao nhóm. Test chưa được chấm điểm. `chung.py` có các hàm dùng chung; ba notebook mô hình, notebook so sánh cuối và app vẫn là khung. Nguồn/quyền sử dụng dữ liệu còn cần bổ sung.

Ký hiệu: ✅ đã kiểm tra hoặc đã có · ⬜ cần triển khai · ⭐ mở rộng sau phần chính.

## 0. Phạm vi và dữ liệu đã kiểm tra

### 0.1. Quy ước cho dự án này

| Nội dung | Quy ước |
|---|---|
| Phạm vi | Tai nghe có dây và không dây; In-Ear, On-Ear, Over-Ear; tên file không giới hạn bài toán vào earbuds |
| Nguồn | Chưa xác minh; cần bổ sung URL nguồn, tác giả, giấy phép, cách tạo/thu thập và thời điểm vào `data/README.md` |
| Biến mục tiêu | `Price (USD)`, đơn vị USD |
| Bối cảnh | Ước lượng giá từ thương hiệu và thông số biết trước khi có đánh giá của người mua |
| Nhóm chia dữ liệu | Cặp `Brand + Model` sau chuẩn hóa |
| Thang đo chính | RMSE trên giá gốc, đơn vị USD |

Chưa có căn cứ gắn dữ liệu với Lazada, shop cụ thể hoặc giá thị trường hiện tại. Chưa có thông tin dự án dùng chung dữ liệu với môn khác; nếu có, nhóm cần mô tả phần dùng lại theo yêu cầu thực tế của môn học.

### 0.2. Kết quả kiểm tra CSV thô ✅

| Hạng mục | Quan sát trước khi làm sạch/chia tập |
|---|---|
| Kích thước | **3.000 dòng × 30 cột** |
| Giá | **40–950 USD**; Q1 = 140, trung vị = 200, Q3 = 270; không thiếu hoặc ≤ 0 |
| Thương hiệu | 81 cách viết; **80** khi gộp hoa/thường, gồm `HIFIMAN` / `HiFiMAN` |
| Kết nối | **1.284 Wired**, **1.716 Wireless** |
| Model | 1.707 tên; nhiều tên dùng ở nhiều hãng |
| Nhóm hãng–model chuẩn hóa | **2.948 nhóm**; 51 nhóm lặp gồm 103 dòng, lớn nhất 3 dòng |
| Bản sao | Không trùng toàn dòng, kể cả khi bỏ `ID` |
| Cột trùng ý nghĩa | `Type` và `Connectivity` tương ứng 1–1 trong bộ hiện tại |
| Ô trống | Dây: 1.716; pin, BT, codecs, cổng sạc: mỗi cột 1.284; đều theo loại kết nối |
| Giá trị dễ đọc sai | `Water Rating="None"`: **1.402 dòng**; `BT Version="Multipoint 5.3"`: **136 dòng** |
| Năm phát hành | 2016–2024; không phải thời điểm thu thập |

Trong 51 nhóm lặp hãng–model, tất cả khác ít nhất một thông số, 50 nhóm khác giá và 16 nhóm khác `Form Factor`. **Không xóa hoặc lấy trung bình chỉ dựa trên tên hãng–model**. Dùng khóa này để chia tập thận trọng và lập danh sách cần đối chiếu nguồn.

Giá đều là bội của 10 và một số tên model lặp xuyên hãng. Đây là các quan sát cần giải thích bằng nguồn dữ liệu, chưa đủ kết luận dữ liệu giả lập hay được thu thập ngoài thực tế.

## 1. Luồng thực hiện

```mermaid
flowchart TD
    N00["00 · Làm sạch và kiểm tra nguồn (B1)"] --> N01["01 · Bài toán, chia nhóm, tiền xử lý, baseline (B0/B2–B4)"]
    N01 --> N01A["01a · EDA chỉ trên train (phần EDA của B3)"]
    N01A --> L["B5a · Tuyến tính có điều chuẩn"]
    N01A --> T["B5b · Cây và tổ hợp cây"]
    N01A --> K["B5c · SVR và k-NN"]
    L --> B6["B6 · So sánh CV, cân nhắc ensemble"]
    T --> B6
    K --> B6
    B6 --> B7["B7 · Chốt mô hình, đánh giá test, lưu"]
    B7 --> B8["B8 · Giải thích và phân tích lỗi"]
    B8 --> B10["B10 · Báo cáo, slide, tái lập"]
    B8 --> B9["B9 · Demo Streamlit, nếu còn thời gian"]
    B9 --> B10
```

Thứ tự chạy là **00 → 01 → 01a → ba notebook 02 → 03**. Notebook 00 xuất file sạch và manifest làm sạch; notebook 01 đọc/kiểm tra các đầu vào đó rồi tạo ABT/phân hoạch, tiền xử lý và baseline; notebook 01a chỉ đọc ABT/manifest để EDA trên train, không tạo lại phân hoạch hay fit mô hình. B3 được chia thành phần đặc trưng/tiền xử lý ở 01 và phần EDA ở 01a. Các quyết định đặc trưng ban đầu giữ nguyên khi tách file. Ba notebook 02 chạy song song sau nền chung; notebook 03 tổng hợp B6–B8. Báo cáo viết song song; B9 không bắt buộc để hoàn tất phần ML.

## 2. Chi tiết từng bước

### B0. Định nghĩa bài toán và tiêu chí chọn mô hình ✅

- **Bài toán:** hồi quy có giám sát, dự đoán `Price (USD)` từ thương hiệu, loại tai nghe và thông số biết trước khi có đánh giá của người mua.
- **Đơn vị dự đoán:** một bản ghi cấu hình tai nghe; chưa khẳng định mỗi dòng là một sản phẩm thực đã xác minh.
- **Câu hỏi chính:** dự đoán thế nào với nhóm hãng–model chưa xuất hiện trong train, nhưng có thể thuộc thương hiệu đã gặp?
- **Thang đo chọn mô hình:** RMSE USD; phụ là MAE USD, R² và thời gian huấn luyện/dự đoán.
- **Biến mục tiêu mặc định:** giá gốc. Thử thêm `log1p(price)` vì phân phối lệch phải; chọn bằng CV trên train và chấm điểm sau khi đổi dự đoán về USD.
- **Điều kiện thành công:** cải thiện RMSE so với baseline trên cùng fold, kết quả ổn định, chạy lại và giải thích được. Chưa đặt ngưỡng R² khi chưa có baseline của dữ liệu này.

Ghi công thức: `RMSE = sqrt(mean((y - y_pred)^2))`, `MAE = mean(abs(y - y_pred))`. R² có thể âm, không phải độ chính xác phần trăm. Độ lệch chuẩn qua fold mô tả dao động, không phải khoảng tin cậy.

**Đầu ra:** mục B0 trong notebook 01, danh sách đầu vào được phép dùng và quy tắc chọn mô hình trước khi tìm siêu tham số.

### B1. Xác minh nguồn, chuẩn hóa và kiểm tra chất lượng

✅ Đã triển khai xử lý và nhật ký; ⬜ nguồn/quyền sử dụng chưa xác minh.

Giữ nguyên CSV gốc. Đọc chuỗi `None` ở Water Rating như một mức danh mục, tránh pandas tự đổi thành NaN:

```python
raw = pd.read_csv(RAW_DATA_PATH, keep_default_na=False, na_values=[""])
```

1. Bổ sung nguồn vào `data/README.md`; phần chưa xác minh phải được ghi rõ trong báo cáo.
2. Chuẩn hóa Unicode NFC, khoảng trắng và thương hiệu. Tạo khóa nhóm từ Brand/Model đã `strip`, gộp khoảng trắng và `casefold`; giữ tên hiển thị riêng, ghép khóa có cấu trúc để không nhầm dấu phân cách.
3. Kiểm tra ID duy nhất; chỉ dùng truy vết. Nếu nguồn mới không có ID, tạo `row_id` ổn định trước xử lý.
4. Ép kiểu số theo cột; ánh xạ `True`/`False` rõ ràng, tránh `bool("False")` vì kết quả là True.
5. Kiểm tra giá hữu hạn và > 0; không điền khuyết y. Nhật ký phải ghi số dòng không dùng được, dù bộ hiện tại chưa có lỗi giá này.
6. Kiểm tra tần số thấp < tần số cao, đơn vị, giá trị số hợp lệ và năm phát hành. Trường hợp đáng ngờ cần đối chiếu nguồn, không tự sửa bằng phỏng đoán.
7. Kiểm tra bản sao thông tin khi bỏ ID. Hiện không có; nếu dữ liệu mới có, ghi quy tắc xử lý và không để bản sao qua hai tập.
8. Xuất các nhóm cùng hãng–model nhưng khác thông số/giá để xác minh; giữ chúng cùng nhóm, chưa gộp/xóa khi thiếu căn cứ.

**Thiếu do không áp dụng:** Wired trống pin, BT, codecs, cổng sạc; Wireless trống chiều dài dây. Không bỏ các dòng này, không gán pin trung vị của Wireless cho Wired.

**Ngoại lệ:** bộ này có trở kháng 8–600 Ω và cả tai nghe có dây. Không áp ngưỡng 200 Ω hoặc cận giá của dữ liệu khác. Giữ giá trị cao/thấp nếu chưa xác minh là sai. Ngưỡng biến đổi học từ phân phối phải được fit trên train của từng fold; không lọc test để làm điểm đẹp hơn.

**Đầu ra từ notebook 00:** `data/earbuds_clean.csv`, `data/clean_manifest.json`, `bao_cao/kiem_tra_du_lieu.csv`, `bao_cao/nhom_can_xac_minh.csv`; các hàm đọc/làm sạch nằm trong `chung.py`. Manifest làm sạch ghi hash dữ liệu thô/file sạch/mã xử lý, schema và thông tin nguồn để notebook 01 kiểm tra trước khi đọc file sạch. Dữ liệu hiện tại giữ đủ 3.000 dòng, chuẩn hóa còn 80 thương hiệu; 103 dòng thuộc nhóm cần xác minh được giữ lại.

### B2. Khóa test và thống nhất cross-validation ✅

Notebook 01 đọc file sạch và kiểm tra `clean_manifest.json`; không làm sạch lại dữ liệu thô. Chia sau kiểm tra tính hợp lệ và khóa trùng, trước EDA để chọn biến. Sau bước này không dùng test để chọn đặc trưng, log giá, tham số hay ensemble.

| Thành phần | Quy ước |
|---|---|
| Nhóm | `product_group_id` từ Brand + Model chuẩn hóa |
| Holdout | `GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)` |
| Train | Khoảng 80% dòng; ghi số thực tế sau chia |
| CV phát triển | `GroupKFold(n_splits=5)` trên riêng train |
| Lưu phân hoạch | `split`: train/test; `fold`: 0–4 cho train, -1 cho test |
| File dùng chung | `data/abt_gia.csv`, `data/split_manifest.json` |

**Đã chạy:** train 2.404 dòng / 2.358 nhóm; test 596 dòng / 590 nhóm. Kích thước validation của 5 fold lần lượt 481 / 481 / 481 / 481 / 480 dòng. Mọi kiểm tra giao nhóm và đọc lại phân hoạch đều đạt.

GroupShuffleSplit lấy tỷ lệ theo **số nhóm**, không bảo đảm đúng 20% dòng. Nhóm hiện nhỏ, tối đa 3 dòng; vẫn phải ghi tỷ lệ dòng thực và số nhóm. Xem [giao thức chia theo nhóm của scikit-learn](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data).

**Kiểm tra bắt buộc khi triển khai:**

- Không giao nhóm train/test hoặc train/validation của từng fold. Mỗi dòng train có đúng một fold validation; cùng nhóm luôn cùng split và fold.
- ID không trùng giữa các tập; tổng số dòng khớp dữ liệu sau làm sạch.
- Manifest lưu seed 42, phiên bản thư viện, hash CSV, quy tắc nhóm và ánh xạ ID → split/fold. Không thử seed rồi chọn seed cho điểm cao nhất.
- Các notebook dựng cùng danh sách chỉ số CV từ fold đã lưu trên cùng thứ tự ID, không tự chia lại khi đổi mô hình.
- ID, `product_group_id`, split, fold và y không đưa vào X.

**Thử nghiệm phụ:** so KFold ngẫu nhiên với CV theo hãng–model trên riêng train để khảo sát ảnh hưởng của nhóm; chưa kết luận trước mức chênh lệch. ⭐ Chia theo Brand đánh giá hãng chưa gặp, phải trình bày thành giao thức riêng. Chưa có thời điểm thu thập để đánh giá dự báo giá tương lai.

### B3. EDA hướng mô hình, đặc trưng và tiền xử lý ✅

**EDA trên train trong notebook 01a:** đọc ABT và manifest đã lưu, phân tích phân phối giá gốc/log, thống kê theo Type/Form Factor/Brand, tần suất các mức, thiếu theo kết nối, quan hệ thông số–giá và các cấu hình gần trùng. Không làm sạch lại, chia lại hoặc huấn luyện trong notebook EDA. Mỗi biểu đồ cần phục vụ một quyết định hoặc câu hỏi thực nghiệm.

**Danh mục 30 cột và quyết định ban đầu:**

| Cột gốc | Vai trò trong mô hình chính |
|---|---|
| `ID` | Bỏ khỏi X; truy vết |
| `Brand` | Phân loại; chuẩn hóa hoa/thường |
| `Model` | Tạo nhóm; chưa dùng làm đầu vào chính, thử riêng nếu cần |
| `Type` | Giữ phân loại Wired/Wireless |
| `Connectivity` | Bỏ vì trùng thông tin với Type trong bộ hiện tại |
| `Driver Type` | Phân loại |
| `Freq Low (Hz)` | Số, đơn vị Hz |
| `Freq High (Hz)` | Số, đơn vị Hz |
| `Impedance (Ω)` | Số; không tự bỏ giá trị > 200 Ω |
| `Sensitivity (dB)` | Số |
| `THD (%)` | Số; giữ cách biểu diễn phần trăm nhất quán |
| `Cable Length (m)` | Số; xử lý không áp dụng cho Wireless |
| `Weight (g)` | Số |
| `Microphone` | Boolean → 0/1 |
| `Noise Cancellation` | Boolean → 0/1 |
| `Foldable` | Boolean → 0/1 |
| `Battery (hrs)` | Số; xử lý không áp dụng cho Wired |
| `BT Version` | Tách `bt_version_num`, `has_multipoint` |
| `Codecs` | Tách danh sách thành các cờ codec |
| `Charging Port` | Phân loại; mức not_applicable cho Wired |
| `Water Rating` | Phân loại; giữ None, chưa suy diễn thêm ý nghĩa từ nhãn này |
| `Color` | Phân loại; thử bỏ để đo đóng góp |
| `Price (USD)` | y; tuyệt đối không đưa vào X |
| `Release Year` | Số; không phải năm thu thập |
| `Warranty (yrs)` | Số, đơn vị năm |
| `Avg Rating` | Loại vì có sau khi nhận đánh giá người mua |
| `Review Count` | Loại vì có sau khi nhận đánh giá người mua |
| `Primary Use` | Tạm loại: cần xác minh cách gán các mức như Budget/Everyday, Hi-Fi/Reference, có thể chứa thông tin phân khúc giá |
| `Form Factor` | Phân loại In-Ear/On-Ear/Over-Ear |
| `Open/Closed` | Phân loại |

Primary Use chỉ thử sau khi xác minh nhãn biết được lúc dự đoán và không suy ra từ giá. Rating/review chỉ dùng trong một bài toán sau bán hàng riêng, với kết luận và đặc trưng ghi rõ; không thay kết quả mô hình chính bằng điểm của bài toán đó.

**Biến đổi theo từng dòng:**

- Wired: pin/BT có thể gán 0 làm ký hiệu không áp dụng, kèm Type hoặc cờ áp dụng; cổng sạc là not_applicable, các cờ codec là 0. Wireless: chiều dài dây gán 0 làm ký hiệu không áp dụng. Đây không phải phép đo thực tế.
- Nếu thiết bị thuộc loại áp dụng nhưng thiếu thông số, giữ NaN để imputer xử lý và thêm cờ thiếu; không đánh đồng với không áp dụng.
- `Multipoint 5.3` → phiên bản 5.3 và `has_multipoint=1`; chuỗi không đọc được → thiếu có cờ, không ép thành 0.
- Tách codecs theo dấu phẩy rồi chuẩn hóa token. aptX, aptX HD, aptX Adaptive là các token riêng; không dùng kiểm tra chuỗi con khiến gộp sai. Danh mục dùng danh sách cố định có mô tả hoặc học trong fold train.
- Water Rating giữ dạng phân loại. ⭐ Nếu tách IP, ký tự X không tự đổi thành cấp 0.
- Giữ Release Year trực tiếp; chưa biết ngày thu thập nên không tính tuổi bằng năm hiện tại thay đổi theo mỗi lần chạy.
- ⭐ Thử TF-IDF Model trong nhánh riêng; tên ngắn và lặp xuyên hãng nên chưa mặc định coi tên là nguồn thông số đáng tin.

**ColumnTransformer nằm trong Pipeline:**

| Nhánh | Tiền xử lý |
|---|---|
| Số | Xử lý không áp dụng → SimpleImputer median, thêm cờ thiếu → StandardScaler cho tuyến tính/SVR/k-NN |
| Phân loại | Thiếu thực sự → unknown → OneHotEncoder với handle_unknown="ignore" |
| Boolean/codec | Kiểm tra ánh xạ 0/1 nhất quán |
| Model, nếu thử | Chuẩn hóa → TF-IDF, chỉ học từ vựng và IDF trong fold train |

Nhánh cây dùng cùng thông tin, có thể bỏ scaler. Với tập phân loại nhỏ có thể dùng one-hot dense cho GradientBoostingRegressor; khi thêm TF-IDF phải kiểm tra bộ nhớ và khả năng nhận sparse. Ghi mọi khác biệt về đặc trưng trong nhật ký.

Median, scaler, gộp mức hiếm, từ vựng, giảm chiều và chọn biến phải fit lại trong fold train. Biến đổi cố định theo từng dòng có thể làm sớm nhưng phải dùng lại cùng hàm lúc dự đoán. Xem hướng dẫn [tránh rò rỉ dữ liệu](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage).

**Nhánh log giá:** dùng `TransformedTargetRegressor(regressor=pipeline, func=np.log1p, inverse_func=np.expm1)`, truyền y bằng USD; predict trả USD để dùng chung scorer. Không so trực tiếp RMSE log với RMSE USD. Xem [biến đổi mục tiêu trong scikit-learn](https://scikit-learn.org/stable/modules/compose.html#transforming-target-in-regression).

**Đầu ra:** notebook 01 lưu quyết định cột, kiểm tra `tao_preprocessor()` và hoàn thiện ABT gồm đầu vào chuẩn hóa theo dòng, y, ID và phân hoạch. Notebook 01a lưu bảng thống kê train và hình EDA 01–04 trong `bao_cao/hinh_01/`; không ghi lại ABT/manifest. ABT không chứa dữ liệu đã điền median, scale hoặc TF-IDF bằng toàn bộ tập.

### B4. Baseline và hàm đánh giá chung ✅

| Baseline | Vai trò |
|---|---|
| DummyRegressor mean | Mốc dự đoán hằng cho RMSE |
| DummyRegressor median | Mốc đơn giản đối chiếu MAE |
| Trung vị theo Brand | Quy tắc đơn giản; hãng chưa gặp dùng trung vị toàn bộ train của fold |
| LinearRegression | Mốc học quan hệ tuyến tính trên tập đặc trưng chính |

Mọi trung bình/trung vị tính lại trong fold train. Không tạo bảng giá theo Brand từ toàn bộ ABT rồi mới chia CV.

| Hàm đã có trong `chung.py` | Trách nhiệm |
|---|---|
| `doc_du_lieu_tho()` | Đọc đúng ô trống và chuỗi None |
| `lam_sach(raw)` | Quy tắc cố định, trả dữ liệu và nhật ký |
| `tao_preprocessor(...)` | Trả đối tượng tiền xử lý chưa fit |
| `doc_phan_hoach(abt)` | Tách X/y/groups, train/test và chỉ số fold |
| `tinh_thang_do(y, y_pred)` | RMSE USD, MAE USD, R² trên giá gốc |
| `danh_gia_cv(estimator, X, y, cv)` | Clone và fit cả pipeline mỗi fold; trả điểm train/validation, thời gian và OOF |
| `luu_ket_qua(...)` | Lưu pipeline, tham số và metadata |

Bảng fold gồm experiment_id, model, fold, n_train/n_valid, RMSE train/valid USD, MAE valid USD, R² valid, fit_seconds và predict_seconds. Bảng OOF gồm ID, nhóm, fold, giá thật/dự đoán; chỉ chứa train.

**Đầu ra:** baseline trong notebook 01, bảng `bao_cao/baseline_cv.csv`, hàm chung và tên cột thống nhất. Các notebook 02 đọc lại bảng baseline để đối chiếu.

**Kết quả thực tế, 5 fold trên train, giá gốc USD:**

| Baseline | RMSE CV USD ± std | MAE CV USD | R² CV trung bình |
|---|---:|---:|---:|
| Dummy mean | 131,17 ± 4,39 | 94,11 | -0,003 |
| Dummy median | 133,99 ± 5,47 | 90,43 | -0,046 |
| Trung vị theo Brand | 135,78 ± 4,49 | 92,74 | -0,075 |
| LinearRegression | **110,65 ± 4,37** | **82,90** | **0,286** |

Đây là các mốc phát triển, chưa phải điểm test. `baseline_fold.csv` lưu từng fold, `baseline_oof.csv` chỉ có dự đoán ngoài fold của train; `models/B_*.joblib` và JSON là các baseline fit lại chỉ trên train.

### B5. Ba họ thuật toán chạy song song ⬜

A/B/C là đề xuất cho nhóm 3 người, chưa gán tên thành viên.

| Nội dung | A · Tuyến tính | B · Cây | C · Kernel/láng giềng |
|---|---|---|---|
| Notebook | `02a_linear.ipynb` | `02b_tree_ensemble.ipynb` | `02c_svr_knn.ipynb` |
| Mô hình | Ridge, Lasso, ElasticNet | Decision Tree làm mốc; Random Forest, Gradient Boosting | SVR RBF, k-NN |
| Cần giải thích | Điều chuẩn, hệ số, đặc trưng dư thừa | Độ sâu, tương tác, train–CV | Khoảng cách, scaler, C/gamma/epsilon, k |
| Tiền tố artifact | L_ | T_ | K_ |

**Tìm tham số:** dùng RandomizedSearchCV, `scoring="neg_root_mean_squared_error"`, cùng danh sách fold và seed 42. Đổi dấu điểm âm khi trình bày RMSE.

Ngân sách ban đầu: **30 cấu hình tổng mỗi họ**, chưa tính mô hình mặc định; chia giữa các biến thể và nhánh giá gốc/log. Mỗi họ khoảng 150 lần fit tìm kiếm 5-fold, cộng refit/chẩn đoán ghi riêng. Nếu ít cấu hình hơn, ghi số thực; thí nghiệm bổ sung ghi ngoài ngân sách chính. Chỉ tăng ngân sách sau khi mọi họ có kết quả so sánh được.

| Mô hình | Miền tìm gợi ý, lựa chọn bằng CV train |
|---|---|
| Ridge | alpha 1e-3–1e3, thang log |
| Lasso/ElasticNet | alpha 1e-4–1e2; l1_ratio 0,1/0,5/0,9; tăng max_iter nếu chưa hội tụ |
| Random Forest | n_estimators 200/400; max_depth None/8/16; min_samples_leaf 1/3/5; max_features 0,5/1,0 |
| Gradient Boosting | n_estimators 100/200/400; learning_rate 0,03/0,1; max_depth 2/3; min_samples_leaf 3/5/10 |
| SVR RBF | C 0,1–1e3, gamma 1e-4–1 trên thang log và gamma="scale"; epsilon theo đơn vị y |
| k-NN | k 3/5/9/15/25/41; weights uniform/distance; Manhattan/Euclidean |

Epsilon SVR cần miền riêng: ví dụ 1/5/10/20 USD khi học giá gốc, 0,01/0,05/0,1/0,2 khi học log1p. Không dùng nguyên một miền cho hai đơn vị y.

**Nội dung mỗi notebook mô hình:**

1. Giải thích cách học, mất mát, siêu tham số và lý do phù hợp dữ liệu.
2. Chạy cấu hình mặc định và đối chiếu baseline.
3. Tìm tham số trên CV train; lưu các cấu hình đã thử.
4. So train/validation; vẽ validation curve và learning curve bằng các nhóm thuộc train, không tách nhóm qua hai phía.
5. Báo bảng từng fold, mean ± std, biểu đồ giá thật/dự đoán OOF và residual OOF.
6. Giải thích bằng hệ số, cây/láng giềng và permutation importance trên validation.
7. Xem lỗi OOF theo Type, Form Factor và các trường hợp lớn nhất; chưa mở holdout.
8. Chốt một ứng viên của họ, lưu pipeline, tham số và bảng kết quả cho notebook 03.

A tập trung điều chuẩn và giá gốc/log; B so cây đơn với tổ hợp cây, theo dõi quá khớp; C đo ảnh hưởng scaler và k/C/gamma. Không khẳng định trước mô hình nào thắng.

Thư viện hiện có đủ cho phần chính. ⭐ XGBoost/LightGBM, Optuna, SHAP chỉ thêm khi có câu hỏi cụ thể và cập nhật môi trường; không bắt buộc.

### B6. So sánh và cân nhắc ensemble ⬜

Trong notebook 03, chỉ dùng train/CV:

- Ghép baseline và một ứng viên mỗi họ: nhóm đặc trưng, biến đổi y, ngân sách, RMSE train/CV, MAE, R², std và thời gian. Phân biệt trung bình RMSE qua fold với RMSE tính trên toàn bộ dự đoán OOF.
- Ưu tiên RMSE CV thấp. Nếu chênh lệch nhỏ so với dao động fold, cân nhắc MAE, độ đơn giản/tốc độ và mô tả bất định. Không coi 5 fold là 5 thử nghiệm độc lập để kết luận thống kê chắc chắn.
- `best_score_` hoặc CV lại cấu hình đã chọn trên cùng fold là **điểm phát triển có ảnh hưởng của chọn cấu hình**, không phải đánh giá độc lập. ⭐ Nested group CV nếu cần đánh giá chặt hơn trong giai đoạn chọn.
- Thử trung bình bằng nhau của 2–3 pipeline trả giá USD; trọng số khác nếu thử chỉ chọn bằng CV train. Chỉ giữ ensemble khi lợi ích đủ bù chi phí.
- ⭐ Stacking: trong mỗi fold ngoài phải tạo OOF cho meta-model bằng inner group CV trên chính train ngoài. Không dùng StackingRegressor(cv=5) mặc định bỏ qua nhóm, hoặc chấm meta-model trên OOF nó đã học.

**Đầu ra:** `bao_cao/so_sanh_cv.csv`, hình so sánh và quyết định cuối đã khóa. Ensemble không bắt buộc.

### B7. Đánh giá holdout một lần và xuất mô hình ⬜

1. Khóa tập đặc trưng, biến đổi y, tham số, ensemble và xử lý đầu vào trước khi xem điểm test.
2. Fit lựa chọn cuối trên toàn bộ train; lưu `models/model_gia_holdout.joblib`.
3. Đánh giá mô hình đã chốt và baseline định trước trên cùng test: RMSE USD, MAE USD, R². Lưu `bao_cao/du_doan_test.csv` theo ID và `bao_cao/ket_qua_test.json`.
4. So với CV, phân tích giới hạn. Không đổi mô hình theo test rồi gọi kết quả mới là độc lập; nếu phát triển tiếp cần ghi rõ nhu cầu tập đánh giá mới.
5. Giữ artifact chỉ fit train để tái tạo điểm holdout. ⭐ Refit toàn bộ dữ liệu cho demo sau đánh giá thì lưu riêng `models/model_gia_demo.joblib`; điểm holdout cũ không là đánh giá độc lập của bản refit đã học test.

**Lưu cả pipeline**, không chỉ estimator. Mỗi artifact có JSON: mã thực nghiệm, schema, cột dùng/bỏ, biến đổi y, tham số, seed, hash dữ liệu/fold, tập đã fit, điểm CV/test nếu có, thời gian và phiên bản Python/thư viện. Đặt tên L_/T_/K_/E_ cho ứng viên, tránh ghi đè.

Có thể cache phép tính lâu khi hash dữ liệu, fold, cấu hình, mã tiền xử lý và phiên bản tương thích không đổi. Nếu đổi phải chạy lại phần liên quan. `chung.py` đã có chức năng lưu pipeline/metadata; chưa tự động cache hoặc quyết định tải lại thay cho huấn luyện.

### B8. Giải thích và phân tích lỗi ⬜

- Phát triển dùng OOF; sau đánh giá cuối có thể trình bày lỗi test để mô tả kết quả, không dùng chọn lại mô hình.
- MAE theo Wired/Wireless, In-Ear/On-Ear/Over-Ear và thương hiệu đủ mẫu, kèm số mẫu mỗi nhóm.
- Mốc nhóm giá cố định hoặc phân vị chỉ từ train, giữ nguyên khi mô tả test. Đọc 10 lỗi tuyệt đối lớn nhất kèm thông số, giá thật và dự đoán.
- Permutation importance trên validation; ưu tiên hoán đổi cột gốc qua cả pipeline để gộp tác động các cột mã hóa. Hệ số/độ quan trọng chưa chứng minh quan hệ nhân quả.
- Kiểm tra lỗi có tập trung ở cấu hình mâu thuẫn, giá cao hoặc nhóm ít mẫu không; kết luận sau khi đo.
- ⭐ Khoảng dự đoán cần calibration tách theo nhóm trong train và kiểm tra độ bao phủ. Chưa có thì chỉ hiển thị dự đoán điểm; không gọi khoảng residual tùy ý là khoảng tin cậy.

**Giới hạn phải nêu:** nguồn/ý nghĩa giá chưa xác minh đầy đủ, thiếu thời điểm thu thập, chưa đánh giá giá tương lai, tên model chưa bảo đảm định danh duy nhất, kết quả chỉ áp dụng cho phạm vi dữ liệu và giao thức đã dùng.

### B9. Demo Streamlit ⭐

Triển khai `app.py` sau khi có mô hình đánh giá:

- Form đúng schema cuối: hãng, loại kết nối, form factor, driver, âm thanh, cân nặng, bảo hành; trường pin/BT/codecs/cổng sạc cho Wireless, chiều dài dây cho Wired.
- Nạp pipeline, dùng lại hàm xử lý và trả giá **USD**; không yêu cầu rating, review, ID hay giá mục tiêu.
- Kiểm tra đơn vị, thiếu thực sự, hãng chưa gặp và phạm vi số. Thông báo đầu vào ngoài phạm vi hoặc dự đoán không hợp lệ, không âm thầm sửa giá để che lỗi.
- Kiểm tra Wired/Wireless, hãng lạ, nạp lại artifact và các dòng chưa dùng fit tại thời điểm kiểm tra. Dữ liệu từ nguồn ngoài chỉ dùng đánh giá riêng sau khi đối chiếu đơn vị/thời điểm.

Lệnh sau khi triển khai: `python -m streamlit run app.py`. File hiện chỉ có TODO, chưa tạo demo dự đoán hoàn chỉnh.

### B10. Báo cáo, slide và tái lập ⬜

Báo cáo giải thích chuỗi quyết định: nguồn/chất lượng → bài toán → chia nhóm → đặc trưng → baseline → ba họ mô hình → lựa chọn → điểm test → lỗi và giới hạn.

Phụ lục gồm định nghĩa cột, nhật ký làm sạch, biến bỏ/lý do, fold, miền tham số, cấu hình đã thử/cuối và môi trường. Hình/bảng sinh từ kết quả thực, không lấy điểm của repo tham khảo làm kết quả dự án này.

Chuẩn bị trả lời: vì sao chia nhóm; vì sao giữ dòng cùng tên nhưng không xóa; vì sao loại rating/review và tạm loại Primary Use; Wired thiếu pin xử lý ra sao; log có cải thiện RMSE USD không; thắng baseline bao nhiêu; test đã tham gia bước nào; nguồn cho phép kết luận đến đâu.

## 3. Phân công và lịch đề xuất

### 3.1. Nhóm 3 người

| Giai đoạn | A | B | C |
|---|---|---|---|
| Nền chung | B1 làm sạch, B3 tiền xử lý; giữ giao diện chung.py | B2 chia nhóm/fold, EDA train, kiểm tra phân hoạch | B0 thang đo, B4 baseline/hàm đánh giá, môi trường |
| Mô hình | Notebook 02a | Notebook 02b | Notebook 02c |
| Tổng hợp | Bảng CV, voting | Điều phối test, artifact và lỗi | Giải thích, tái lập, demo nếu kịp |
| Báo cáo | Đặc trưng, tuyến tính, so sánh | Dữ liệu, giao thức, cây, lỗi | Bài toán, baseline, SVR/k-NN, demo |

Cả nhóm duyệt kết luận; mỗi người đọc chéo một notebook khác. Thay đổi schema, khóa nhóm hoặc fold phải cập nhật chung và chạy lại kết quả bị ảnh hưởng.

### 3.2. Lịch 7 buổi làm việc

Đây là ước lượng, chưa phải hạn nộp được xác nhận; tìm tham số có thể kéo dài tùy máy.

| Buổi | Công việc | Đầu ra |
|---|---|---|
| 1 | Nguồn, bài toán, làm sạch | Mô tả dữ liệu, nhật ký, file sạch |
| 2 | Chia tập/fold, EDA train, tiền xử lý, baseline | ABT, manifest, hàm chung, baseline |
| 3 | Ba họ mặc định và tìm tham số | Cấu hình chạy được, nhật ký |
| 4 | Hoàn tất tìm kiếm, chẩn đoán, lỗi OOF | Một ứng viên/họ, pipeline, metadata, bảng fold |
| 5 | So sánh, voting, khóa lựa chọn, đánh giá test | Quyết định cuối, điểm test, artifact |
| 6 | Giải thích, lỗi, hoàn thiện báo cáo; demo nếu kịp | Đủ hình/bảng, bản nháp |
| 7 | Chạy lại, đọc chéo, sửa tài liệu, tập bảo vệ | Bộ nộp, môi trường tái lập, slide |

Nếu thiếu thời gian, bỏ stacking, TF-IDF/SVD, thư viện nâng cao và demo trước. Giữ giao thức, baseline, ba họ mô hình, kết quả kiểm tra được và báo cáo trung thực.

## 4. Kế hoạch và nhật ký thực nghiệm

Các thí nghiệm dưới đây **chưa chạy**. Thay một yếu tố khi có thể; ghi kết quả tốt lẫn xấu. Mọi quyết định trước B7 dùng train/CV.

| Mã | Câu hỏi | So sánh |
|---|---|---|
| C01 | Giá gốc hay log? | Ridge cùng fold, y gốc/log1p; RMSE/MAE đều ở USD |
| C02 | Ảnh hưởng phân nhóm? | Cấu hình cố định, CV ngẫu nhiên/theo hãng–model trên cùng train |
| C03 | Model có giúp? | Tập chính/thêm TF-IDF Model, cùng CV nhóm |
| C04 | Color có đóng góp? | Có/bỏ Color, giữ phần còn lại |
| C05 | Ảnh hưởng scaler? | k-NN có/không scaler, cùng cấu hình |
| C06 | Primary Use phù hợp? | Chỉ thử sau khi xác minh cách gán; chưa rõ thì không đưa vào mô hình chính |
| L01 | Lợi ích điều chuẩn? | Linear/Ridge/Lasso/ElasticNet, ghi ngân sách |
| T01 | Tổ hợp cây hơn cây đơn? | Decision Tree/Random Forest/Gradient Boosting |
| K01 | Tham số khoảng cách? | Đường điểm theo k; SVR linear/RBF nếu còn ngân sách |
| E01 | Ensemble đáng dùng? | Mô hình đơn/trung bình cố định 2–3 ứng viên |
| E02 ⭐ | Hãng chưa gặp? | Group CV theo Brand, giao thức riêng |

**Nhật ký cần tạo:** `bao_cao/nhat_ky_thu_nghiem.csv`.

| Mã | Người/ngày | Hash dữ liệu/fold | Mô hình, đặc trưng, y | Tham số/ngân sách | RMSE CV USD ± std | MAE CV USD | R² CV | Thời gian | Quyết định |
|---|---|---|---|---|---|---|---|---|---|
| Chưa có kết quả | — | — | — | — | — | — | — | — | Chưa chạy |

Lưu riêng bảng fold và OOF; nhật ký không thay dữ liệu chi tiết. Khi dữ liệu/fold thay đổi, không ghép kết quả cũ như thể cùng một thí nghiệm.

## 5. File hiện có và đầu ra cần tạo

```text
sauger/
├── PIPELINE_DO_AN_ML.md               # Tài liệu này
├── README.md                         # Đã có
├── requirements.txt                  # Đã cố định phiên bản thư viện chính đã chạy
├── chung.py                          # Đã có hàm B0–B4 dùng chung
├── app.py                            # Đã có khung TODO
├── data/
│   ├── README.md                     # Đã có; cần nguồn
│   ├── raw/earbuds_raw.csv            # Đã có; giữ nguyên
│   ├── earbuds_clean.csv             # Đã tạo B1
│   ├── clean_manifest.json           # Notebook 00 ghi nguồn/hash/schema xử lý
│   ├── abt_gia.csv                   # Đã tạo B2–B3
│   └── split_manifest.json           # Đã tạo B2
├── notebooks/                        # Tách clean / chuẩn bị / EDA
│   ├── 00_lam_sach_du_lieu.ipynb      # B1: làm sạch và nhật ký
│   ├── 01_chuan_bi_du_lieu.ipynb      # B0, B2, đặc trưng/tiền xử lý B3, B4
│   ├── 01a_eda.ipynb                 # EDA B3, chỉ đọc train đã chia
│   ├── 02a_linear.ipynb              # B5a
│   ├── 02b_tree_ensemble.ipynb        # B5b
│   ├── 02c_svr_knn.ipynb             # B5c
│   └── 03_so_sanh_va_ensemble.ipynb   # B6–B8
├── models/                           # Đã có B_*.joblib + JSON cho baseline
│   ├── L_*.joblib / T_*.joblib / K_*.joblib
│   ├── *.json                        # Metadata mỗi artifact
│   └── model_gia_holdout.joblib       # Fit train, dùng chấm test
└── bao_cao/                          # Đã có đầu ra 01; báo cáo/slide cuối cần làm
```

Dùng phiên bản thư viện chính đã cố định trong `requirements.txt`. Môi trường đã chạy là Python 3.14.4; phiên bản được ghi ở `bao_cao/moi_truong_01.json` và metadata từng baseline. Các thành viên dùng cùng môi trường khi đọc joblib. Kiểm tra quy tắc quan trọng bằng `python -m unittest discover -s tests -v`.

Từ gốc dự án, tạo môi trường theo README, mở JupyterLab, chạy 00 → 01 → 01a → ba notebook 02 → 03. Khi đã có ABT/manifest hợp lệ, có thể chạy riêng notebook EDA; nếu đổi dữ liệu thô hoặc quy tắc làm sạch, chạy lại 00 → 01 → 01a. Các phần mô hình 02 và so sánh 03 vẫn cần triển khai.

## 6. Tiến độ và điều kiện hoàn thành

| Hạng mục | Trạng thái 01/12/2026 | Bằng chứng / phần còn lại |
|---|---|---|
| CSV và cấu trúc dự án | ✅ Có | Dữ liệu, notebook và file khung |
| Kiểm tra lập pipeline | ✅ Đã kiểm tra | Mục 0.2; chưa thay notebook kiểm tra tái lập |
| Pipeline phù hợp dự án | ✅ Đã viết | Tài liệu này |
| Nguồn/quyền sử dụng | ⬜ Cần bổ sung | Chưa có nguồn cụ thể |
| B0–B1 | ✅ Đã triển khai phần mã | B0 ở 01, B1 ở 00; file sạch và nhật ký; nguồn vẫn cần bổ sung |
| B2–B4 | ✅ Đã triển khai, tách theo nhiệm vụ | 01 tạo ABT/fold, tiền xử lý và baseline; 01a EDA train |
| B5 | ⬜ Chưa huấn luyện | Ba notebook 02 là khung |
| B6–B8 | ⬜ Chưa đánh giá | Chưa có điểm CV/test hoặc artifact |
| B9 | ⭐ Chưa triển khai | App còn TODO |
| B10 | ⬜ Chưa hoàn tất | Báo cáo, slide, tái lập |

**Chỉ đánh dấu xong khi:**

- Code/đầu ra tương ứng tồn tại; notebook chạy từ đầu trong môi trường đã ghi, không phụ thuộc biến phiên cũ.
- Dữ liệu thô nguyên vẹn; kiểm tra nhóm, fold, schema đều đạt.
- Điểm truy về cấu hình, dữ liệu, bảng fold và dự đoán; không trình bày số minh họa như kết quả thật.
- Artifact dùng chung lưu đúng vị trí, có thành viên khác đọc chéo.
- Kết thúc dự án giữ được mô hình tái tạo điểm holdout, mô tả nguồn/giới hạn và hướng dẫn chạy từ đầu.
