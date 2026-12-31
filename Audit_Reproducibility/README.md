# Audit & Reproducibility Evidence

Thư mục này lưu toàn bộ mã nguồn kiểm toán độc lập, tệp JSON kết quả và nhật ký chạy thực tế cho các đợt rà soát bài báo:

- **`dot_0/`**: Kiểm định 2 checkpoint công bố (`PhoBERT-v3`, `PhoBERT-v4`) trên Full Test (`6.680`), Deduplicated Test (`5.878`), kiểm định McNemar, Bootstrap 95% CI, phân rã Context Suite 30 câu và trích xuất mẫu lỗi thật.
- **`dot_1/`**: Xác minh công thức hàm mất mát PyTorch `CrossEntropyLoss(weight, label_smoothing=0.1)`, kiểm toán độ phủ 1.533 quy tắc CT1, tổng hợp P/R/F1 4 backbone, đo độ trễ thực tế trên CPU Apple M2 (`batch_size=1` và `32`) và đo giới hạn huấn luyện MPS 8 GB RAM.
- **`dot_2/`**: Kịch bản sinh Notebook 14 (multi-seed & `RandomAug-1544`), vẽ lại biểu đồ bài báo theo số liệu checkpoint xác minh (`68,10%` / `68,26%`) và kiểm tra cú pháp LaTeX.
- **`dot_3/`**: Kiểm toán nguy cơ overfitting và thiên lệch chọn lọc trên tập Test (rà soát 14 mã nguồn, đối chiếu `Dev F1` vs `Test F1` trên 56 lượt thực nghiệm, kiểm tra Jaccard CT4–Test, chạy đánh giá trực tiếp 2 checkpoint trên tập Dev `2.672` và tập Test loại sạch cả Train lẫn Dev `5.798`).
