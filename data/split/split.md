### Data Splitting

Nhóm quyết định chia dữ liệu theo tỷ lệ **80% Training Set và 20% Testing Set**, kết hợp **5-Fold Cross-validation** trên tập Training.

**Lý do lựa chọn:**

- **Random Split:** Chưa có bằng chứng rõ ràng cho thấy các samples phụ thuộc lẫn nhau. Các samples trùng `brand` và `model` vẫn có sự khác biệt đáng kể về thông số kỹ thuật, do đó chưa đủ cơ sở sử dụng GroupShuffleSplit.
- **Tỷ lệ 80/20:** Với 3.000 samples, sử dụng 2.400 samples để huấn luyện và 600 samples để đánh giá khả năng tổng quát hóa của mô hình.
- **5-Fold Cross-validation:** Tận dụng dữ liệu huấn luyện, giảm sự phụ thuộc vào một lần chia Validation và tăng độ tin cậy khi so sánh, tối ưu mô hình.
- **Random State = 42:** Đảm bảo khả năng tái lập kết quả thực nghiệm và tính nhất quán khi so sánh các mô hình.
- **Stratified Sampling:** Áp dụng phân tầng kép theo cả `type` (`Wired` / `Wireless`) và 5 phân khúc giá `price_usd` trong từng nhóm nhằm đảm bảo cả Training Set (2.400 mẫu) và Testing Set (600 mẫu) giữ nguyên tỷ lệ hai nhóm tai nghe ở mọi tầm giá.

Testing Set được giữ độc lập trong quá trình phát triển mô hình và chỉ sử dụng để đánh giá mô hình cuối cùng, nhằm hạn chế Data Leakage và tránh kết quả đánh giá quá lạc quan.