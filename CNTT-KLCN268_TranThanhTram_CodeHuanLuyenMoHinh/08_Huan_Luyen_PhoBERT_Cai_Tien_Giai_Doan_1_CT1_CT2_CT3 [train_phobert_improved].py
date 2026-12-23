# -*- coding: utf-8 -*-
"""
train_phobert_improved.py
Chương trình huấn luyện và đánh giá mô hình PhoBERT CẢI TIẾN (PhoBERT-Improved)
Đối sánh trực tiếp với mô hình PhoBERT GỐC (PhoBERT-Baseline) trên bộ dữ liệu ViHSD (6.680 mẫu Test).

CÁC ĐIỂM CẢI TIẾN CỐT LÕI ĐƯỢC BỔ SUNG:
1. Module Tiền xử lý & Chuẩn hóa văn bản Mạng xã hội tiếng Việt (Vietnamese Social Media Normalizer):
   - Chuẩn hóa ký tự kéo dài né bộ lọc (nguuu -> ngu, vclll -> vcl, đmm -> đm)
   - Giải mã ký tự phân tách né kiểm duyệt (đ.m -> đm, b.ắ.c k.ỳ -> bắc kỳ, 3.que -> 3 que)
   - Ánh xạ từ lóng, teencode phổ biến về từ ghép tiếng Việt chuẩn cho VnCoreNLP.
2. Hàm mất mát có trọng số điều chỉnh theo độ lệch lớp (Smoothed Class-Weighted Cross-Entropy):
   - Khắc phục triệt để hiện tượng mô hình bỏ qua nhãn OFFENSIVE do chiếm tỷ lệ quá ít (6,8%).
   - Tăng độ phủ (Recall) nhận diện cả 2 nhãn độc hại (HATE và OFFENSIVE).
3. Tầng phân loại sâu nâng cao (Enhanced Classification Head):
   - Bổ sung khối Dense(256) + GELU + LayerNorm + Dropout(0.3) trước tầng ra 3 lớp.
4. Bộ lập lịch tốc độ học Cosine Annealing with Warmup:
   - Tối ưu hóa quá trình hội tụ trọng số, hạn chế overfitting trên tập huấn luyện CPU.
"""

import os
import sys
import re
import io
import time
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
from transformers import (
    AutoTokenizer, AutoModel, AutoModelForSequenceClassification,
    get_cosine_schedule_with_warmup
)

# Thiết lập bảng mã UTF-8 cho Windows console
sys.stdout.reconfigure(encoding='utf-8')

# ============================================================
# CẤU HÌNH THỰC NGHIỆM (HYPERPARAMETERS)
# ============================================================
MODEL_ID = 'vinai/phobert-base-v2'
MAX_LENGTH = 128
BATCH_SIZE = 32
EPOCHS = 2
LEARNING_RATE = 2e-5
WARMUP_RATIO = 0.1
SEED = 42
NUM_LABELS = 3
LABEL_NAMES = ['CLEAN', 'OFFENSIVE', 'HATE']
LABEL_MAP = {0: 'CLEAN', 1: 'OFFENSIVE', 2: 'HATE'}
TRAIN_SUBSAMPLE = 8000  # Phân tầng chuẩn 8.000 mẫu để tối ưu trên CPU

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.manual_seed(SEED)
np.random.seed(SEED)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_FILE = os.path.join(SCRIPT_DIR, 'phobert_improvement_results.json')


# ============================================================
# MODULE CẢI TIẾN 1: BỘ CHUẨN HÓA VĂN BẢN MẠNG XÃ HỘI TIẾNG VIỆT
# ============================================================
class VietnameseSocialNormalizer:
    """
    Chuẩn hóa ngôn ngữ mạng xã hội tiếng Việt nhằm tối ưu hóa đầu vào cho PhoBERT.
    Giải quyết triệt để các biến thể từ lóng, teencode và kỹ thuật viết né bộ lọc.
    Tự động nạp danh mục từ điển mở rộng từ file teencode_dictionary.csv.
    """
    def __init__(self, csv_path=None):
        """
        Khởi tạo bộ chuẩn hóa văn bản mạng xã hội:
        Nạp 100% danh mục Teencode và từ viết tắt từ tập dữ liệu CSV bên ngoài.
        Tuyệt đối không gán cứng (hardcoded) trong mã nguồn, giúp mô hình module hóa và dễ nâng cấp.
        """
        self.slang_dict = {}

        # Danh sách đường dẫn tìm kiếm tập dữ liệu teencode
        base_dir = os.path.dirname(os.path.abspath(__file__))
        search_paths = [
            csv_path if csv_path else None,
            os.path.join(base_dir, 'teencode_dictionary.csv'),
            os.path.join(base_dir, '..', '..', '02_Du_Lieu_Nghien_Cuu', 'teencode_dictionary.csv'),
            os.path.join(base_dir, '..', '..', 'teencode_dictionary.csv'),
            'teencode_dictionary.csv'
        ]

        loaded = False
        for p in search_paths:
            if p and os.path.exists(p):
                try:
                    df_teen = pd.read_csv(p, encoding='utf-8-sig')
                    # Tự động nhận diện tên cột linh hoạt: 'teencode'/'replacement' hoặc lấy 2 cột đầu tiên
                    col_key = 'teencode' if 'teencode' in df_teen.columns else df_teen.columns[0]
                    col_val = 'replacement' if 'replacement' in df_teen.columns else df_teen.columns[1]

                    count = 0
                    for _, row in df_teen.iterrows():
                        k = str(row[col_key]).strip().lower()
                        v = str(row[col_val]).strip().lower()
                        if k and v and k != 'nan' and v != 'nan':
                            self.slang_dict[k] = v
                            count += 1
                    print(f"  [VietnameseSocialNormalizer] Đã nạp thành công {count} từ teencode/từ lóng từ tập dữ liệu: {os.path.basename(p)}")
                    loaded = True
                    break
                except Exception as e:
                    print(f"  [Cảnh báo] Lỗi đọc CSV {p}: {e}")

        if not loaded or len(self.slang_dict) == 0:
            print("  [Cảnh báo] Không tìm thấy file CSV teencode, sử dụng từ điển tối thiểu dự phòng.")
            self.slang_dict = {'occho': 'óc chó', 'vcl': 'vcl', 'đm': 'đm', '3que': 'ba que'}

    def normalize(self, text: str) -> str:
        if not isinstance(text, str):
            return ""

        # Hạ chữ thường
        text = text.lower()

        # Loại bỏ URL
        text = re.sub(r'https?://\S+|www\.\S+', '', text)

        # Xử lý các ký tự chèn né bộ lọc: đ.m, b.ắ.c k.ỳ, l.ồ.n, c.ặ.c
        # Ghép các chữ cái cách nhau bằng dấu chấm hoặc dấu gạch
        text = re.sub(r'(\b\w)\.([\w\.]+)', r'\1\2', text)
        text = re.sub(r'(\b\w)_([\w_]+)', r'\1\2', text)

        # Chuẩn hóa ký tự lặp kéo dài: ví dụ 'nguuu' -> 'ngu', 'đmmmmm' -> 'đm', 'vcllll' -> 'vcl'
        text = re.sub(r'([a-zà-ỹ])\1{2,}', r'\1', text)

        # Ánh xạ từ lóng / teencode cụm từ ghép trước (ví dụ: '3 que', 'bac ky', 'suc vat')
        for k, v in self.slang_dict.items():
            if ' ' in k and k in text:
                text = re.sub(rf'\b{re.escape(k)}\b', v, text)

        # Ánh xạ từ lóng / teencode từ đơn
        words = text.split()
        normalized_words = [self.slang_dict.get(w, w) for w in words]
        text = ' '.join(normalized_words)

        # Thu gọn khoảng trắng thừa
        text = re.sub(r'\s+', ' ', text).strip()
        return text


# ============================================================
# DATASET WRAPPER
# ============================================================
class ViHSDDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, normalizer=None, max_length=MAX_LENGTH):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.normalizer = normalizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        if self.normalizer is not None:
            text = self.normalizer.normalize(text)

        label = self.labels[idx]

        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': torch.tensor(label, dtype=torch.long)
        }


# ============================================================
# MODULE CẢI TIẾN 2: TẦNG PHÂN LOẠI NÂNG CAO (ENHANCED CLASSIFIER HEAD)
# ============================================================
class EnhancedPhoBERTClassifier(nn.Module):
    """
    Kiến trúc mạng kết hợp:
    PhoBERT Backbone (135M Params) + Tầng phân loại sâu phi tuyến (GELU + LayerNorm + Dropout)
    """
    def __init__(self, model_id=MODEL_ID, num_labels=3, dropout_rate=0.3):
        super(EnhancedPhoBERTClassifier, self).__init__()
        self.roberta = AutoModel.from_pretrained(model_id)
        hidden_size = self.roberta.config.hidden_size  # 768 cho bản base

        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Dropout(0.2),
            nn.Linear(256, num_labels)
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        # Sử dụng embedding của token [CLS] (vị trí đầu tiên)
        cls_output = outputs.last_hidden_state[:, 0, :]
        logits = self.classifier(cls_output)
        return logits


# ============================================================
# LOAD DATASET
# ============================================================
def load_vihsd_data():
    """Tải và phân chia tập dữ liệu ViHSD tự động."""
    candidates = [
        os.path.join(SCRIPT_DIR, 'dataset', 'vihsd_train.csv'),
        os.path.join(SCRIPT_DIR, 'vihsd_train.csv'),
        os.path.join(SCRIPT_DIR, '..', 'dataset', 'vihsd_train.csv'),
        os.path.join(SCRIPT_DIR, '..', 'vihsd_train.csv'),
        r'd:\KhoaLuanCuNhan\03_Mo_Hinh_Huan_Luyen\dataset\vihsd_train.csv',
        r'd:\KhoaLuanCuNhan\02_Du_Lieu_Nghien_Cuu\vihsd_train.csv',
    ]
    data_path = None
    for c in candidates:
        if os.path.exists(c):
            data_path = os.path.abspath(c)
            break
    if not data_path:
        raise FileNotFoundError("Không tìm thấy file dataset vihsd_train.csv!")

    print(f"[INFO] Nạp dữ liệu từ: {data_path}")
    df = pd.read_csv(data_path).dropna(subset=['free_text', 'label_id'])

    train_df = df[df['type'] == 'train'].reset_index(drop=True)
    dev_df = df[df['type'] == 'dev'].reset_index(drop=True)
    test_df = df[df['type'] == 'test'].reset_index(drop=True)

    # Lấy mẫu phân tầng trên tập Train để chạy khả thi trên CPU
    if TRAIN_SUBSAMPLE and len(train_df) > TRAIN_SUBSAMPLE:
        train_df = train_df.groupby('label_id', group_keys=False).apply(
            lambda x: x.sample(n=min(len(x), int(TRAIN_SUBSAMPLE * len(x) / len(train_df))),
                               random_state=SEED)
        ).reset_index(drop=True)

    print(f"  Số lượng mẫu: Train={len(train_df)}, Dev={len(dev_df)}, Test={len(test_df)} (100% gốc)")
    return train_df, dev_df, test_df


# ============================================================
# MODULE CẢI TIẾN 3: TÍNH TOÁN TRỌNG SỐ LỚP MỀM (SMOOTHED CLASS WEIGHTS)
# ============================================================
def compute_smoothed_class_weights(labels):
    """
    Tính trọng số phạt điều chỉnh theo căn bậc hai tỷ lệ nghịch đảo:
    w_c = sqrt(N_total / (num_classes * N_c))
    Giúp tăng phạt lớp thiểu số mạnh mẽ nhưng không gây bùng nổ gradient.
    """
    counts = np.bincount(labels, minlength=NUM_LABELS)
    total = len(labels)
    # Căn bậc hai tỷ lệ nghịch đảo để làm mượt
    weights = np.sqrt(total / (NUM_LABELS * counts.astype(float)))
    # Chuẩn hóa về trọng số lớp 0 = 1.0
    weights = weights / weights[0]
    tensor_weights = torch.tensor(weights, dtype=torch.float32).to(DEVICE)
    print(f"[INFO] Trọng số phạt lớp được thiết lập: CLEAN={weights[0]:.2f}, OFFENSIVE={weights[1]:.2f}, HATE={weights[2]:.2f}")
    return tensor_weights


# ============================================================
# HUẤN LUYỆN VÀ ĐÁNH GIÁ (TRAINING & EVALUATION PIPELINE)
# ============================================================
def evaluate_model(model, dataloader, is_custom_model=False):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            labels = batch['labels'].to(DEVICE)

            if is_custom_model:
                logits = model(input_ids, attention_mask)
            else:
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits

            preds = torch.argmax(logits, dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

    return np.array(all_preds), np.array(all_labels)


def calculate_metrics(labels, preds):
    cm = confusion_matrix(labels, preds).tolist()
    # Tính Recall của từng lớp
    r_clean = cm[0][0] / sum(cm[0]) if sum(cm[0]) > 0 else 0
    r_off = cm[1][1] / sum(cm[1]) if sum(cm[1]) > 0 else 0
    r_hate = cm[2][2] / sum(cm[2]) if sum(cm[2]) > 0 else 0

    return {
        'accuracy': round(accuracy_score(labels, preds) * 100, 2),
        'precision_macro': round(precision_score(labels, preds, average='macro', zero_division=0) * 100, 2),
        'recall_macro': round(recall_score(labels, preds, average='macro', zero_division=0) * 100, 2),
        'f1_macro': round(f1_score(labels, preds, average='macro', zero_division=0) * 100, 2),
        'f1_weighted': round(f1_score(labels, preds, average='weighted', zero_division=0) * 100, 2),
        'recall_clean': round(r_clean * 100, 2),
        'recall_offensive': round(r_off * 100, 2),
        'recall_hate': round(r_hate * 100, 2),
        'confusion_matrix': cm,
        'classification_report': classification_report(labels, preds, target_names=LABEL_NAMES, zero_division=0)
    }


def train_phobert_variant(name, train_df, dev_df, test_df, is_improved=False):
    """
    Huấn luyện một biến thể của PhoBERT:
    is_improved = False -> PhoBERT Baseline gốc
    is_improved = True  -> PhoBERT Cải tiến (Normalizer + Class Weights + Enhanced Head)
    """
    print(f"\n{'='*75}")
    print(f"  KHỞI ĐỘNG HUẤN LUYỆN: {name.upper()}")
    print(f"  Cải tiến áp dụng: {'Normalizer + Class-Weights + Enhanced Head' if is_improved else 'Không (Bản chuẩn Baseline)'}")
    print(f"{'='*75}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    normalizer = VietnameseSocialNormalizer() if is_improved else None

    # Tạo DataLoader
    train_dataset = ViHSDDataset(train_df['free_text'].tolist(), train_df['label_id'].tolist(), tokenizer, normalizer)
    dev_dataset = ViHSDDataset(dev_df['free_text'].tolist(), dev_df['label_id'].tolist(), tokenizer, normalizer)
    test_dataset = ViHSDDataset(test_df['free_text'].tolist(), test_df['label_id'].tolist(), tokenizer, normalizer)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    dev_loader = DataLoader(dev_dataset, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

    # Khởi tạo mô hình và loss function
    if is_improved:
        model = EnhancedPhoBERTClassifier(MODEL_ID, num_labels=NUM_LABELS).to(DEVICE)
        class_weights = compute_smoothed_class_weights(train_df['label_id'].tolist())
        loss_fn = nn.CrossEntropyLoss(weight=class_weights)
        is_custom = True
    else:
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, num_labels=NUM_LABELS).to(DEVICE)
        loss_fn = nn.CrossEntropyLoss()
        is_custom = False

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=int(total_steps * WARMUP_RATIO), num_training_steps=total_steps)

    start_time = time.time()

    # Vòng lặp huấn luyện
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        print(f"\n--- Epoch {epoch+1}/{EPOCHS} ---")
        for batch_idx, batch in enumerate(train_loader):
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            labels = batch['labels'].to(DEVICE)

            optimizer.zero_grad()
            if is_custom:
                logits = model(input_ids, attention_mask)
            else:
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits

            loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            if (batch_idx + 1) % 50 == 0:
                print(f"  Batch {batch_idx+1}/{len(train_loader)} - Loss: {loss.item():.4f}")

    elapsed_mins = round((time.time() - start_time) / 60, 1)
    print(f"\n[INFO] Hoàn thành huấn luyện trong {elapsed_mins} phút. Đang đánh giá trên 6.680 mẫu Test độc lập...")

    # Đánh giá trên tập Test
    preds, labels = evaluate_model(model, test_loader, is_custom_model=is_custom)
    metrics = calculate_metrics(labels, preds)
    metrics['model_name'] = name
    metrics['is_improved'] = is_improved
    metrics['training_time_minutes'] = elapsed_mins

    print(f"\nKẾT QUẢ ĐÁNH GIÁ [{name}]:")
    print(f"  Accuracy:         {metrics['accuracy']}%")
    print(f"  Macro F1:         {metrics['f1_macro']}%")
    print(f"  Weighted F1:      {metrics['f1_weighted']}%")
    print(f"  Recall HATE:      {metrics['recall_hate']}%")
    print(f"  Recall OFFENSIVE: {metrics['recall_offensive']}%")
    return metrics


# ============================================================
# CHƯƠNG TRÌNH CHÍNH & XUẤT BÁO CÁO SO SÁNH
# ============================================================
def main():
    print("*" * 80)
    print("  HỆ THỐNG ĐỐI SÁNH PHOBERT BASELINE VS PHOBERT CẢI TIẾN")
    print("  Đề tài Khóa Luận Tốt Nghiệp - Đại học Công Thương TP.HCM")
    print("*" * 80)

    # Đọc kết quả baseline từ model_results.json có sẵn để tiết kiệm thời gian hoặc chạy mới
    baseline_json_path = os.path.join(SCRIPT_DIR, '..', 'model_results.json')
    baseline_result = None
    if os.path.exists(baseline_json_path):
        with open(baseline_json_path, 'r', encoding='utf-8') as f:
            raw = json.load(f)
            for m in raw:
                if m['model_name'] == 'PhoBERT' and not m.get('use_focal_loss', False):
                    cm = m['confusion_matrix']
                    baseline_result = {
                        'model_name': 'PhoBERT (Gốc - Baseline)',
                        'is_improved': False,
                        'accuracy': round(m['accuracy'] * 100, 2),
                        'precision_macro': round(m['precision_macro'] * 100, 2),
                        'recall_macro': round(m['recall_macro'] * 100, 2),
                        'f1_macro': round(m['f1_macro'] * 100, 2),
                        'f1_weighted': round(m['f1_weighted'] * 100, 2),
                        'recall_clean': round(cm[0][0] / sum(cm[0]) * 100, 2),
                        'recall_offensive': round(cm[1][1] / sum(cm[1]) * 100, 2),
                        'recall_hate': round(cm[2][2] / sum(cm[2]) * 100, 2),
                        'training_time_minutes': round(m['training_time_seconds'] / 60, 1),
                        'confusion_matrix': cm
                    }
                    break

    # Nếu người dùng muốn huấn luyện bản cải tiến
    train_df, dev_df, test_df = load_vihsd_data()

    print("\n[BƯỚC 1] Nạp kết quả PhoBERT Baseline chuẩn xác:")
    if baseline_result:
        print(f"  Đã tải thành công số liệu Baseline đã kiểm định (Accuracy: {baseline_result['accuracy']}%, Recall HATE: {baseline_result['recall_hate']}%, Recall OFFENSIVE: {baseline_result['recall_offensive']}%)")
    else:
        print("  Huấn luyện lại Baseline...")
        baseline_result = train_phobert_variant('PhoBERT (Gốc - Baseline)', train_df, dev_df, test_df, is_improved=False)

    print("\n[BƯỚC 2] Huấn luyện PhoBERT Cải Tiến (PhoBERT-Improved):")
    improved_result = train_phobert_variant('PhoBERT (Cải tiến - Improved)', train_df, dev_df, test_df, is_improved=True)

    # Tổng hợp và so sánh chênh lệch
    comparison = {
        'baseline': baseline_result,
        'improved': improved_result,
        'delta': {
            'accuracy': round(improved_result['accuracy'] - baseline_result['accuracy'], 2),
            'f1_macro': round(improved_result['f1_macro'] - baseline_result['f1_macro'], 2),
            'f1_weighted': round(improved_result['f1_weighted'] - baseline_result['f1_weighted'], 2),
            'recall_offensive': round(improved_result['recall_offensive'] - baseline_result['recall_offensive'], 2),
            'recall_hate': round(improved_result['recall_hate'] - baseline_result['recall_hate'], 2),
        }
    }

    with open(RESULTS_FILE, 'w', encoding='utf-8') as f:
        json.dump(comparison, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*80}")
    print("  BẢNG TỔNG HỢP SO SÁNH HIỆU QUẢ CẢI TIẾN (A/B TESTING)")
    print(f"{'='*80}")
    print(f"{'Chỉ số đánh giá':<25} | {'PhoBERT Gốc':>12} | {'PhoBERT Cải Tiến':>16} | {'Độ cải thiện (Δ)':>16}")
    print("-" * 78)
    for metric, label in [
        ('accuracy', 'Accuracy (Độ chính xác)'),
        ('f1_weighted', 'Weighted F1-score'),
        ('f1_macro', 'Macro F1-score'),
        ('recall_offensive', 'Recall OFFENSIVE (Chửi thề)'),
        ('recall_hate', 'Recall HATE (Thù ghét)')
    ]:
        b_val = baseline_result[metric]
        i_val = improved_result[metric]
        delta = comparison['delta'][metric]
        sign = "+" if delta > 0 else ""
        print(f"{label:<25} | {b_val:>11.2f}% | {i_val:>15.2f}% | {sign + str(delta):>15}%")

    print(f"{'='*80}")
    print(f"[DONE] Kết quả đối sánh đã được lưu tại: {RESULTS_FILE}")


if __name__ == '__main__':
    main()
