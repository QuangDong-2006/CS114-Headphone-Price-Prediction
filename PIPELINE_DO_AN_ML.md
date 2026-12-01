# Pipeline dự án dự đoán giá tai nghe

Đây là khung công việc tham khảo repo gốc, áp dụng cho `data/raw/earbuds_raw.csv`. Chưa thực hiện huấn luyện hoặc đánh giá.

1. **Chuẩn bị dữ liệu** — `notebooks/01_chuan_bi_du_lieu.ipynb`: kiểm tra schema, dữ liệu thiếu, trùng lặp, đơn vị và phân phối `Price (USD)`; xác định đầu vào có sẵn khi dự đoán.
2. **Tiền xử lý và chia dữ liệu** — tiếp tục trong notebook 01; đưa phép biến đổi học từ dữ liệu vào pipeline huấn luyện, thống nhất tập kiểm tra và các fold cho mọi mô hình. Chọn cách chia sau khi kiểm tra các nhóm sản phẩm trùng hoặc liên quan.
3. **Baseline và mô hình tuyến tính** — `notebooks/02a_linear.ipynb`: baseline đơn giản, Linear Regression, Ridge, Lasso hoặc ElasticNet.
4. **Mô hình cây** — `notebooks/02b_tree_ensemble.ipynb`: Random Forest hoặc Gradient Boosting.
5. **SVR và k-NN** — `notebooks/02c_svr_knn.ipynb`: chuẩn hóa đặc trưng, huấn luyện và tinh chỉnh trên cùng giao thức đánh giá.
6. **So sánh và ensemble** — `notebooks/03_so_sanh_va_ensemble.ipynb`: so sánh MAE/RMSE (USD), R², phân tích lỗi và cân nhắc ensemble; đánh giá mô hình đã chọn trên tập kiểm tra.
7. **Lưu kết quả** — mô hình và metadata trong `models/`; bảng, hình và báo cáo trong `bao_cao/`; hàm tái sử dụng trong `chung.py`.
8. **Demo** — triển khai `app.py` sau khi hoàn tất mô hình.
