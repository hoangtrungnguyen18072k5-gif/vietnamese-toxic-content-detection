# Ứng Dụng Web Demo Phát Hiện Nội Dung Độc Hại Trên Mạng Xã Hội Tiếng Việt

**Khóa luận tốt nghiệp đại học — Ngành Công nghệ Thông tin**  
**Trường Đại học Công Thương Thành phố Hồ Chí Minh (HUIT)**

- **Giảng viên hướng dẫn:** ThS. Trần Thanh Trâm
- **Nhóm sinh viên thực hiện:**
  1. Vũ Lê Anh Đức (`2001230191` – `14DHTH03`) — Nhóm trưởng
  2. Hoàng Trung Nguyên (`2001230575` – `14DHTH15`)
  3. Tôn Hoàng Gia Bảo (`2001230049` – `14DHTH12`)

---

## 1. Giới thiệu tổng quan

Bộ mã nguồn này là **ứng dụng Web Demo độc lập (Standalone)** đóng gói trọn vẹn đường ống tiền xử lý văn bản mạng xã hội tiếng Việt và hai mô hình học sâu PhoBERT đã huấn luyện thực tế trên bộ dữ liệu chuẩn **ViHSD** (`33.400` mẫu bình luận):

- **Mô hình lõi (`PhoBERT-v4` — Có điều tiết ngữ cảnh `CT1+CT2+CT3+CT4`):** Đạt `Accuracy = 86,60%`, `Macro F1 = 68,28%`, `Weighted F1 = 87,23%` trên `6.680` mẫu Test ViHSD và đạt độ chính xác giải bẫy từ khóa bề mặt **`93,33%` (`28/30` ca đúng)** trên bộ kiểm chuẩn ngữ cảnh độc lập.
- **Mô hình đối chứng (`PhoBERT-v3` — Chưa bổ sung ngữ cảnh `CT1+CT2+CT3`):** Đạt `Accuracy = 87,25%`, `Macro F1 = 69,13%` trên tập Test ViHSD thuần, phục vụ tính năng đối sánh trực diện tác động của cơ chế điều tiết ngữ cảnh (CT4) ngay trên giao diện Web.

Hệ thống phân loại văn bản thành **3 cấp độ nhãn chuẩn**:
1. 🟢 **An toàn (`CLEAN`)**: Bình luận bình thường, khen ngợi thân mật hoặc trao đổi đời sống tích cực.
2. 🟡 **Xúc phạm (`OFFENSIVE`)**: Bình luận chứa từ ngữ thô tục, chửi thề bộc phát cá nhân cần nhắc nhở hoặc ẩn.
3. 🔴 **Thù ghét (`HATE`)**: Phát ngôn miệt thị, công kích danh dự, phân biệt vùng miền/tổ chức cần chặn và xử lý vi phạm.

---

## 2. Cấu trúc thư mục nộp kèm khóa luận

```text
Nop_Code_Web_Demo/
├── app.py                              # Máy chủ Flask Backend & Pipeline suy luận học sâu PhoBERT
├── db_manager.py                       # Module quản lý cơ sở dữ liệu lịch sử kiểm duyệt SQLite
├── ocr_engine.py                       # Module nhận dạng chữ tiếng Việt trên ảnh (OCR / Pillow)
├── run_web.py                          # Kịch bản khởi chạy nhanh máy chủ Web Demo
├── CHAY_WEB_DEMO.bat                   # Tệp chạy nhanh 1-click trên hệ điều hành Windows
├── requirements.txt                    # Danh sách thư viện Python cần thiết
├── teencode_dictionary_v2.csv          # Từ điển chuẩn hóa 1.533 quy tắc Teencode & tiếng lóng MXH
├── results_ablation_final.json         # Thông số đánh giá thực nghiệm & Ma trận nhầm lẫn chuẩn
├── best_phobert_ct1_ct2_ct3_ct4.pt     # Trọng số mô hình chính PhoBERT-v4 (Có ngữ cảnh)
├── best_phobert_ct1_ct2_ct3.pt         # Trọng số mô hình đối chứng PhoBERT-v3 (Không ngữ cảnh)
├── history.db                          # Cơ sở dữ liệu SQLite lưu nhật ký kiểm duyệt cục bộ
├── templates/
│   └── index.html                      # Giao diện người dùng Web Demo (5 phân hệ chức năng)
├── static/
│   ├── css/style.css                   # Bảng định kiểu giao diện trực quan Responsive
│   ├── js/main.js                      # Logic tương tác Frontend, biểu đồ xác suất & xuất CSV
│   └── img/stickers/                   # Bộ biểu tượng minh họa trạng thái phân loại
└── tessdata/                           # Dữ liệu ngôn ngữ tiếng Việt/Anh cho tính năng quét ảnh OCR
```

---

## 3. Hướng dẫn cài đặt và khởi chạy

### Yêu cầu môi trường
- Hệ điều hành: Windows 10/11, macOS hoặc Linux.
- Python `3.10` trở lên (hỗ trợ tự động tăng tốc bằng GPU CUDA nếu có, hoặc chạy trực tiếp trên CPU).
- Kết nối Internet ở lần khởi chạy đầu tiên để tải cấu hình bộ tách từ gốc `vinai/phobert-base-v2` từ HuggingFace (các lần chạy sau hoạt động hoàn toàn ngoại tuyến qua bộ nhớ đệm).

### Cách 1: Chạy nhanh trên Windows (Khuyến nghị)
Nhấp đúp trực tiếp vào tệp **`CHAY_WEB_DEMO.bat`** trong thư mục này, sau đó mở trình duyệt truy cập:
- Địa chỉ: http://127.0.0.1:5000

### Cách 2: Chạy bằng dòng lệnh (Command Prompt / PowerShell / Terminal)
```bash
pip install -r requirements.txt
python app.py
```
Sau khi màn hình console hiển thị thông báo nạp thành công hai mô hình `best_phobert_ct1_ct2_ct3_ct4.pt` và `best_phobert_ct1_ct2_ct3.pt`, mở trình duyệt tại địa chỉ http://127.0.0.1:5000.

---

## 4. Các chức năng chính trên giao diện Web Demo

1. **Kiểm Duyệt Đa Phương Thức:** Phân tích tức thời câu bình luận tiếng Việt, tài liệu (`.pdf`, `.docx`, `.txt`) hoặc hình ảnh chụp màn hình bình luận mạng xã hội (OCR), hiển thị nhãn dự đoán, phân phối xác suất Softmax 3 lớp, câu đã chuẩn hóa Teencode và chế độ che từ nhạy cảm.
2. **So Sánh Tác Động Ngữ Cảnh (`PhoBERT-v3` vs `PhoBERT-v4`):** Chạy song song hai thế hệ mô hình trên cùng một câu đầu vào để kiểm chứng trực tiếp khả năng khử bẫy từ khóa bề mặt của Cải tiến 4 (`CT4`).
3. **Kiểm Tra Hàng Loạt (Batch Processing):** Tải lên tệp `.csv`, `.txt`, `.docx`, `.pdf` hoặc nhập danh sách nhiều bình luận để thống kê tỷ lệ nội dung an toàn / độc hại và xuất báo cáo `.csv`.
4. **Nhật Ký & Thống Kê Kiểm Duyệt:** Lưu trữ cục bộ lịch sử phân loại trên SQLite (`history.db`), hỗ trợ lọc theo nhãn (`CLEAN`, `OFFENSIVE`, `HATE`), lọc theo nguồn dữ liệu và xuất tệp báo cáo tiếng Việt chuẩn UTF-8 BOM.
5. **Hiệu Năng Mô Hình:** Trực quan hóa Ma trận nhầm lẫn (Confusion Matrix) và bảng chỉ số đánh giá chi tiết (`Precision`, `Recall`, `F1-Score`) trên `6.680` mẫu kiểm thử độc lập của bộ dữ liệu ViHSD.
#