# Context-Aware and Imbalance-Robust Learning for Vietnamese Toxic Content Detection in Social Media

Khóa luận cử nhân ngành Công nghệ Thông tin — **Trường Đại học Công Thương TP. Hồ Chí Minh (HUIT)**  
**Giảng viên hướng dẫn:** ThS. Trần Thanh Trâm  
**Nhóm sinh viên thực hiện:**
1. Vũ Lê Anh Đức (`2001230191` – `14DHTH03`)
2. Hoàng Trung Nguyên (`2001230575` – `14DHTH15`)
3. Tôn Hoàng Gia Bảo (`2001230049` – `14DHTH12`)

---

## 1. Tổng quan

Kho mã nguồn này lưu trữ đầy đủ **ứng dụng Web Demo kiểm duyệt đa phương thức**, **toàn bộ 14 mã nguồn / notebook huấn luyện mô hình** (13 kịch bản thực nghiệm gốc + Notebook 14 chuẩn bị sẵn cho thí nghiệm bổ sung đa hạt giống và đối chứng Random Augmentation) và **dữ liệu nghiên cứu / nhật ký thực nghiệm** cho đề tài phát hiện nội dung độc hại tiếng Việt trên mạng xã hội (`CLEAN`, `OFFENSIVE`, `HATE`) dựa trên `vinai/phobert-base-v2` tích hợp bốn thành phần cải tiến:

- **CT1:** Bộ chuẩn hóa văn bản mạng xã hội tiếng Việt (`1.533` quy tắc ánh xạ teencode/tiếng lóng, khử ký tự né lọc, nén ký tự lặp) kết hợp tách từ ghép `PyVi`.
- **CT2:** Hàm mất mát `Smoothed Class-Weighted Cross-Entropy` căn bậc hai kết hợp `Label Smoothing` (`ε = 0.1`), đối chiếu chuẩn hóa theo tổng trọng số mục tiêu của PyTorch.
- **CT3:** Tầng phân loại phi tuyến sâu nhẹ kháng nhiễu (`Dropout(0.3) → Linear(768→256) → GELU → LayerNorm(256) → Dropout(0.2) → Linear(256→3)`, chỉ tăng `0,147%` tham số).
- **CT4:** Tăng cường dữ liệu nhận thức ngữ cảnh ngữ dụng (*Pragmatic Context-Aware Data Augmentation*) bằng `1.544` mẫu quy tắc ngữ cảnh đa chiều (`0` mẫu trùng khớp chính xác hoặc cận trùng lặp Jaccard ≥ 0,50 với ViHSD Test).

---

## 2. Cấu trúc repository

```text
.
├── Nop_Code_Web_Demo/                          # Ứng dụng Web Demo độc lập (Flask + OCR + SQLite)
│   ├── app.py                                  # Backend Flask & suy luận PhoBERT-v3 / PhoBERT-v4
│   ├── db_manager.py                           # Quản lý lịch sử kiểm duyệt SQLite (tự tạo history.db)
│   ├── ocr_engine.py                           # Nhận dạng chữ tiếng Việt trên ảnh (Tesseract OCR)
│   ├── run_web.py                              # Script khởi chạy nhanh
│   ├── CHAY_WEB_DEMO.bat / .command            # Khởi chạy 1-click trên Windows / macOS
│   ├── requirements.txt                        # Thư viện Python cho Web Demo
│   ├── teencode_dictionary_v2.csv              # Từ điển chuẩn hóa 1.533 quy tắc
│   ├── results_ablation_final.json             # Nhật ký thực nghiệm tổng hợp
│   ├── templates/ & static/                    # Giao diện HTML/CSS/JS
│   └── tessdata/                               # Dữ liệu ngôn ngữ Tesseract (vie, eng, osd)
├── CNTT-KLCN268_TranThanhTram_CodeHuanLuyenMoHinh/   # 14 script (.py) và notebook (.ipynb) huấn luyện, ablation & tái lập đa seed
├── CNTT-KLCN268_TranThanhTram_TongHopDuLieu/         # Dữ liệu ViHSD (33.398 mẫu hợp lệ), CT4 (1.544 mẫu), từ điển, 30 ca thăm dò & JSON kết quả
├── Audit_Reproducibility/                      # Mã nguồn kiểm toán, kết quả JSON và nhật ký chạy thực tế theo từng đợt (Đợt 0–3)
├── Test/                                       # Tệp kiểm thử mẫu (.csv, .docx, .pdf, .png, .txt)
├── .gitignore
└── README.md
```

*(Lưu ý: Hai tệp trọng số `.pt` nặng 516 MB mỗi tệp được đưa vào `.gitignore` và tải qua **GitHub Releases** vì vượt giới hạn 100 MB/tệp của Git. Tệp `history.db` và `.venv/` cũng không được đưa lên Git.)*

---

## 3. Tóm tắt kết quả thực nghiệm chính (ViHSD Test — 6.680 mẫu)

| Mô hình | Accuracy (%) | Macro P (%) | Macro R (%) | Macro F1 (%) | Weighted F1 (%) | F1-OFF (%) | F1-HATE (%) | Recall HATE (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF + Linear SVM | 85,19 | 62,41 | 62,44 | 62,42 | 85,20 | 40,78 | 53,83 | 54,65 |
| XLM-RoBERTa-base (Gốc) | 86,95 | 66,57 | 58,88 | 61,48 | 85,90 | 34,76 | 55,96 | 54,22 |
| mBERT-cased (Gốc) | 87,26 | 67,10 | 59,41 | 62,29 | 86,24 | 36,03 | 56,97 | 53,49 |
| viBERT-base-cased (Gốc) | 87,66 | 68,04 | 61,06 | 63,98 | 86,82 | 40,10 | 57,67 | 52,18 |
| PhoBERT-base-v2 (Gốc) | 88,11 | 69,06 | 64,84 | 66,66 | 87,63 | 43,02 | 62,65 | 61,19 |
| **PhoBERT-v3 (CT1+CT2+CT3, Ckpt)\*** | **87,07** | **67,12** | **69,18** | **68,10** | **87,30** | **48,19** | **62,62** | **63,81** |
| **PhoBERT-v4 (CT1+CT2+CT3+CT4, Ckpt)\*** | **86,59** | **65,80** | **71,41** | **68,26** | **87,22** | **47,73** | **63,78** | **69,48** |

- Toàn bộ kết quả 52 cấu hình ablation (13 tổ hợp CT1–CT4 × 4 backbone, `SEED = 42`) được lưu tại `CNTT-KLCN268_TranThanhTram_TongHopDuLieu/13_Ket_Qua_Tong_Hop_28_To_Hop_Cai_Tien_Va_Mo_Hinh_Tot_Nhat_PhoBERT_v4.json`.
- **\* Ghi chú kiểm toán checkpoint & Dev/Test:** Để bảo đảm tái lập tuyệt đối, hai dòng `PhoBERT-v3` và `PhoBERT-v4` dùng trực tiếp số liệu đo từ hai tệp `.pt` phát hành công khai. `PhoBERT-v4` khớp nhật ký Colab (`68,26%` vs `68,28%`; Dev F1 = `69,48%`), còn `PhoBERT-v3` đo từ checkpoint đạt `68,10%` Test / `68,93%` Dev (nhật ký Kaggle Phase 1 ban đầu từng ghi `69,13%` Test / `70,69%` Dev nhưng không khớp tệp lưu).
- **Kiểm chứng khử trùng lặp & tốc độ suy luận:** Trên tập Test loại bỏ `802` dòng trùng Train (`n = 5.878`), `PhoBERT-v4` giữ `68,03%` Macro F1 (`PhoBERT-v3`: `68,01%`); khi loại sạch cả `882` dòng trùng Train hoặc Dev (`n = 5.798`), `PhoBERT-v4` đạt `68,11%` (`PhoBERT-v3`: `68,08%`). Tốc độ suy luận thực tế trên CPU Apple M2 (không GPU) đạt `34,30 ms/câu` (`batch_size = 1`) và `15,11 ms/câu` (`batch_size = 32`), trong đó tiền xử lý CT1 + PyVi chỉ tốn `0,25 ms/câu`.

---

## 4. Tải trọng số mô hình từ GitHub Releases & chạy Web Demo

### Bước 1: Tải 2 tệp mô hình `.pt`
Vì mỗi tệp nặng **516 MB** (vượt giới hạn 100 MB của Git thường), hãy tải cả hai tệp từ mục **Releases** của repository này và đặt vào thư mục `Nop_Code_Web_Demo/`:

| Tên tệp | Dung lượng | Mã băm SHA-256 kiểm tra toàn vẹn |
|---|---:|---|
| `best_phobert_ct1_ct2_ct3.pt` | 516 MB | `002967eab36de82ad1f0de45224ebeeb654ed8942480f6ba472d08e0dda2b6c4` |
| `best_phobert_ct1_ct2_ct3_ct4.pt` | 516 MB | `298a38da69d76cdaf237fe0977a00f91997c453c2ee1ba65c8f6fe005b383463` |

Kiểm tra checksum trên macOS/Linux:
```bash
shasum -a 256 Nop_Code_Web_Demo/*.pt
```

### Bước 2: Cài đặt và khởi chạy Web Demo
```bash
cd Nop_Code_Web_Demo
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```
Sau đó mở trình duyệt tại `http://127.0.0.1:5000`.

*(Trên Windows/macOS cũng có thể chạy nhanh qua `CHAY_WEB_DEMO.bat` hoặc `CHAY_WEB_DEMO.command`.)*

---

## 5. Tái lập thực nghiệm huấn luyện

Toàn bộ script và notebook theo đúng thứ tự thực nghiệm nằm trong `CNTT-KLCN268_TranThanhTram_CodeHuanLuyenMoHinh/`:
1. `01_... [eda_vihsd].py`: Phân tích khám phá và kiểm tra chất lượng dữ liệu ViHSD.
2. `02_... [train_baseline_models].py`: 3 mô hình học máy cổ điển (TF-IDF + LR, Linear SVM, Complement NB).
3. `03_... [train_all_models].py`: Thực nghiệm thăm dò 4 Transformer gốc trên tập rút gọn 8.000 mẫu (CPU).
4. `07_Notebook_..._Kaggle.ipynb`: 4 Transformer gốc trên đầy đủ `24.046` mẫu Train hợp lệ sau `dropna()` (từ `24.048` dòng thô; GPU Tesla T4, `SEED = 42`).
5. `09_Notebook_..._Kaggle.ipynb`: Nghiên cứu rã tầng Phase 1 (`CT1–CT3`) trên 4 kiến trúc Transformer.
6. `12_... [train_ablation_ct4].py` & `13_Notebook_..._Colab.ipynb`: Nghiên cứu rã tầng Phase 2 (`CT4`) trên 4 kiến trúc Transformer (`25.590` mẫu Train hợp nhất = `24.046 + 1.544` CT4).
7. `14_Notebook_Tai_Lap_MultiSeed_Va_Doi_Chung_CT4_Colab_Kaggle.ipynb`: Notebook chuẩn bị sẵn cho các thực nghiệm bổ sung đa hạt giống (`SEED = 42, 123, 2024`) và đối chứng `RandomAug-1544` trên GPU Colab/Kaggle (lưu checkpoint hoàn toàn theo `best_dev_f1`, không lọc theo Test F1).
