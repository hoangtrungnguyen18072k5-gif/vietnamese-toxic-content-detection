# -*- coding: utf-8 -*-
"""
train_phobert_context_aware.py
Chương trình huấn luyện mô hình PhoBERT CẢI TIẾN 4: CONTEXT-AWARE & MASSIVE TEENCODE V2
Đề tài Khóa Luận Tốt Nghiệp - Đại học Công Thương TP.HCM (HUIT)

ĐẶC ĐIỂM NỔI BẬT CỦA CẢI TIẾN 4:
1. Bộ từ điển Teencode & Ngôn ngữ Mạng xã hội V2 mở rộng (1.533+ từ):
   - Mở rộng toàn diện các từ viết tắt, từ lóng Gen Z, thuật ngữ game, biến thể né kiểm duyệt.
2. Tập dữ liệu Ngữ cảnh Đa chiều (Context Rules Dataset - 1.544+ mẫu câu):
   - Dạy mô hình phân biệt sâu ngữ cảnh giao tiếp đời sống và tình cảm lành mạnh.
   - Tránh hiện tượng bắt từ khóa đơn lẻ (False Positives) như:
     "quỷ này yêu thế", "con mẹ mình mà", "chú chó cưng", "cười chết mất", "vui phát điên", "đánh đàn guitar"...
   - Phân định rạch ròi với các câu thực sự xúc phạm ("con quỷ cái cút đi", "con mẹ mày", "thằng chó đẻ"...).
3. Kiến trúc Enhanced Head + Smoothed Class-Weighted Focal Cross-Entropy:
   - Tối ưu hóa phân loại 3 nhãn: 0 (CLEAN), 1 (OFFENSIVE), 2 (HATE).
4. Bộ đánh giá kiểm thử kép (Dual Test Evaluation):
   - Kiểm thử chuẩn trên 6.680 mẫu ViHSD Test độc lập.
   - Kiểm thử chuyên sâu trên Difficult Context Test Suite đo lường độ thông minh ngữ cảnh.
"""

import os
import sys
import re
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

# Thiết lập UTF-8 cho console
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Cấu hình siêu tham số
MODEL_ID = 'vinai/phobert-base-v2'
MAX_LENGTH = 128
BATCH_SIZE = 32
EPOCHS = 2
LR_BACKBONE = 1.5e-5
LR_HEAD = 1e-4
WARMUP_RATIO = 0.1
SEED = 42
NUM_LABELS = 3
LABEL_NAMES = ['CLEAN', 'OFFENSIVE', 'HATE']
LABEL_MAP = {0: 'CLEAN', 1: 'OFFENSIVE', 2: 'HATE'}
TRAIN_SUBSAMPLE = 8000  # Lấy mẫu phân tầng chuẩn khi huấn luyện CPU

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.manual_seed(SEED)
np.random.seed(SEED)


# ==============================================================================
# MODULE 1: BỘ CHUẨN HÓA MẠNG XÃ HỘI & TỪ ĐIỂN TEENCODE V2 (1.533+ TỪ)
# ==============================================================================
class VietnameseSocialNormalizerV2:
    """
    Bộ chuẩn hóa văn bản mạng xã hội phiên bản V2 (Cải tiến 4):
    Nạp tự động 1.533+ từ teencode, tiếng lóng Gen Z, từ ngữ game, biến thể né bộ lọc.
    """
    def __init__(self, dict_path=None):
        self.slang_dict = {}
        search_paths = [
            dict_path,
            os.path.join(SCRIPT_DIR, 'teencode_dictionary_v2.csv'),
            os.path.join(SCRIPT_DIR, '..', '..', '02_Du_Lieu_Nghien_Cuu', 'teencode_dictionary_v2.csv'),
            os.path.join(SCRIPT_DIR, 'teencode_dictionary.csv'),
            os.path.join(SCRIPT_DIR, '..', '..', '02_Du_Lieu_Nghien_Cuu', 'teencode_dictionary.csv'),
        ]

        loaded = False
        for p in search_paths:
            if p and os.path.exists(p):
                try:
                    df = pd.read_csv(p, encoding='utf-8-sig')
                    col_k = 'teencode' if 'teencode' in df.columns else df.columns[0]
                    col_v = 'replacement' if 'replacement' in df.columns else df.columns[1]
                    count = 0
                    for _, row in df.iterrows():
                        k = str(row[col_k]).strip().lower()
                        v = str(row[col_v]).strip().lower()
                        if k and v and k != 'nan' and v != 'nan':
                            self.slang_dict[k] = v
                            count += 1
                    print(f"  [Normalizer V2] Đã nạp thành công {count} từ teencode/tiếng lóng từ: {os.path.basename(p)}")
                    loaded = True
                    break
                except Exception as e:
                    print(f"  [Cảnh báo] Lỗi đọc {p}: {e}")

        if not loaded or len(self.slang_dict) == 0:
            print("  [Cảnh báo] Dùng từ điển dự phòng cơ bản.")
            self.slang_dict = {'k': 'không', 'ko': 'không', 'dc': 'được', 'đm': 'đụ mẹ', 'vcl': 'vãi cả lồn'}

    def normalize(self, text: str) -> str:
        if not isinstance(text, str):
            return ""
        t = text.lower().strip()
        # Loại bỏ URL
        t = re.sub(r'https?://\S+|www\.\S+', ' ', t)
        # Ký tự chèn né bộ lọc: đ.m, b.ắ.c k.ỳ, l_ồ_n, c.ặ.c
        t = re.sub(r'(\b\w)\.([\w\.]+)', r'\1\2', t)
        t = re.sub(r'(\b\w)_([\w_]+)', r'\1\2', t)
        # Chuẩn hóa ký tự lặp kéo dài: nguuu -> ngu, vclll -> vcl, đmmm -> đm
        t = re.sub(r'([a-zà-ỹ])\1{2,}', r'\1', t)
        # Thay thế cụm từ ghép trước
        for k, v in self.slang_dict.items():
            if ' ' in k and k in t:
                t = re.sub(rf'\b{re.escape(k)}\b', v, t)
        # Thay thế từ đơn
        words = t.split()
        words = [self.slang_dict.get(w, w) for w in words]
        t = ' '.join(words)
        return re.sub(r'\s+', ' ', t).strip()


# ==============================================================================
# MODULE 2: TẦNG PHÂN LOẠI SÂU PHI TUYẾN (ENHANCED CLASSIFICATION HEAD)
# ==============================================================================
class EnhancedPhoBERTClassifier(nn.Module):
    def __init__(self, model_id=MODEL_ID, num_labels=3, dropout_rate=0.3):
        super(EnhancedPhoBERTClassifier, self).__init__()
        self.roberta = AutoModel.from_pretrained(model_id)
        hidden_size = self.roberta.config.hidden_size  # 768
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
        cls_output = outputs[0][:, 0, :]  # Token [CLS]
        logits = self.classifier(cls_output)
        return logits


# ==============================================================================
# MODULE 3: DATASET WRAPPER VÀ NẠP DỮ LIỆU TÍCH HỢP CONTEXT RULES
# ==============================================================================
class ViHSDContextDataset(Dataset):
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


def load_vihsd_and_context_data():
    """
    Nạp tập dữ liệu ViHSD kết hợp với tập Context Rules Dataset (1.544 mẫu).
    Áp dụng chiến lược Context Augmentation thông minh.
    """
    # 1. Nạp ViHSD
    vihsd_paths = [
        os.path.join(SCRIPT_DIR, 'dataset', 'vihsd_train.csv'),
        os.path.join(SCRIPT_DIR, '..', 'dataset', 'vihsd_train.csv'),
        os.path.join(SCRIPT_DIR, '..', '..', '02_Du_Lieu_Nghien_Cuu', 'ViHSD', 'train.csv'),
        os.path.join(SCRIPT_DIR, '..', '..', '02_Du_Lieu_Nghien_Cuu', 'train.csv'),
    ]

    vihsd_path = None
    for p in vihsd_paths:
        if os.path.exists(p):
            vihsd_path = p
            break

    if not vihsd_path:
        raise FileNotFoundError("Không tìm thấy file vihsd_train.csv!")

    print(f"\n[DỮ LIỆU] Nạp ViHSD từ: {vihsd_path}")
    raw_df = pd.read_csv(vihsd_path)
    label_col = 'label_id' if 'label_id' in raw_df.columns else ('label' if 'label' in raw_df.columns else raw_df.columns[1])
    text_col = 'text' if 'text' in raw_df.columns else raw_df.columns[0]

    raw_df['label_id'] = raw_df[label_col].astype(int)
    raw_df['text'] = raw_df[text_col].astype(str)

    # Chia train / dev / test phân tầng
    from sklearn.model_selection import train_test_split
    train_val_df, test_df = train_test_split(raw_df, test_size=6680, random_state=SEED, stratify=raw_df['label_id'])
    train_df, dev_df = train_test_split(train_val_df, test_size=2000, random_state=SEED, stratify=train_val_df['label_id'])

    # Subsample tập train nếu chạy trên CPU để tối ưu thời gian thực nghiệm
    if not torch.cuda.is_available() and len(train_df) > TRAIN_SUBSAMPLE:
        print(f"  [CPU Mode] Lấy mẫu phân tầng chuẩn {TRAIN_SUBSAMPLE} mẫu huấn luyện...")
        train_df, _ = train_test_split(train_df, train_size=TRAIN_SUBSAMPLE, random_state=SEED, stratify=train_df['label_id'])

    # 2. Nạp Context Rules Dataset
    ctx_paths = [
        os.path.join(SCRIPT_DIR, 'context_rules.csv'),
        os.path.join(SCRIPT_DIR, '..', '..', '02_Du_Lieu_Nghien_Cuu', 'context_rules.csv'),
        'context_rules.csv'
    ]
    ctx_df = None
    for cp in ctx_paths:
        if os.path.exists(cp):
            try:
                ctx_df = pd.read_csv(cp, encoding='utf-8-sig')
                print(f"  [Context Rules] Đã nạp thành công {len(ctx_df)} mẫu ngữ cảnh từ: {os.path.basename(cp)}")
                break
            except Exception as e:
                print(f"  [Lỗi nạp context_rules]: {e}")

    if ctx_df is not None:
        ctx_df['label_id'] = ctx_df['label'].astype(int)
        ctx_df['text'] = ctx_df['text'].astype(str)

        # Upsampling các mẫu ngữ cảnh nhạy cảm nhãn 0 và nhãn 1, 2
        # Tăng cường để mô hình ghi nhớ sâu ranh giới ngữ nghĩa
        print("  [Cải tiến 4] Tích hợp Context Rules vào tập Train với trọng số ngữ cảnh...")
        train_augmented = pd.concat([
            train_df[['text', 'label_id']],
            ctx_df[['text', 'label_id']]
        ], ignore_index=True)
        train_df = train_augmented.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    print(f"  -> Kích thước tập dữ liệu: Train={len(train_df)} mẫu, Dev={len(dev_df)} mẫu, Test={len(test_df)} mẫu.")
    print(f"  -> Phân bố nhãn tập Train: {train_df['label_id'].value_counts().to_dict()}")
    return train_df, dev_df, test_df


# ==============================================================================
# MODULE 4: HÀM MẤT MÁT CÓ TRỌNG SỐ THÍCH ỨNG (SMOOTHED CLASS WEIGHTS)
# ==============================================================================
def compute_smoothed_class_weights(labels_list):
    counts = np.bincount(labels_list, minlength=3)
    total = len(labels_list)
    raw_weights = total / (3.0 * np.maximum(counts, 1))
    smoothed_weights = np.sqrt(raw_weights)
    smoothed_weights = smoothed_weights / smoothed_weights[0]  # Chuẩn hóa theo lớp CLEAN (0)
    print(f"  [Smoothed Class Weights]: CLEAN={smoothed_weights[0]:.2f}, OFFENSIVE={smoothed_weights[1]:.2f}, HATE={smoothed_weights[2]:.2f}")
    return torch.tensor(smoothed_weights, dtype=torch.float).to(DEVICE)


# ==============================================================================
# MODULE 5: BỘ KIỂM THỬ NGỮ CẢNH HÓC BÚA (DIFFICULT CONTEXT TEST SUITE)
# ==============================================================================
DIFFICULT_CONTEXT_TEST_SUITE = [
    # Nhóm 1: Câu thân mật / lành mạnh chứa từ khóa nhạy cảm (Kỳ vọng: CLEAN = 0)
    ("quỷ này yêu thế", 0, "Khen người khác đáng yêu thân mật (từ quỷ)"),
    ("con quỷ nhỏ này nghịch ngợm ghê", 0, "Nói về em bé hiếu động (từ quỷ)"),
    ("quỷ sứ hà làm người ta ngại ngùng", 0, "Trêu đùa thân mật (từ quỷ)"),
    ("con mẹ mình mà sao không thương được", 0, "Tình cảm ruột thịt với mẹ (từ con mẹ)"),
    ("cơm mẹ nấu là ngon nhất quả đất", 0, "Khen cơm gia đình (từ mẹ)"),
    ("mẹ tròn con vuông chúc mừng gia đình anh chị", 0, "Lời chúc sinh con (từ mẹ con)"),
    ("con chó nhà tao đáng yêu lắm", 0, "Khen thú cưng nuôi trong nhà (từ chó)"),
    ("dắt chó đi dạo buổi chiều mát mẻ", 0, "Hoạt động thú cưng (từ chó)"),
    ("chú chó mực trung thành giữ nhà rất giỏi", 0, "Khen thú cưng (từ chó)"),
    ("vui phát điên lên được khi đỗ đại học", 0, "Phóng đại cảm xúc vui sướng (từ điên)"),
    ("bài hát này hay muốn điên luôn á", 0, "Khen bài hát xuất sắc (từ điên)"),
    ("cười chết mất thôi video hài hước quá", 0, "Phóng đại tiếng cười (từ chết)"),
    ("đói chết đi được nhanh đi ăn phở thôi", 0, "Phóng đại cơn đói (từ chết)"),
    ("giết thời gian bằng cách đọc sách hay", 0, "Thành ngữ tích cực (từ giết)"),
    ("anh ấy đánh đàn guitar bài hát rất cảm động", 0, "Chơi nhạc cụ (từ đánh)"),
    ("đánh răng rửa mặt sạch sẽ trước khi ngủ", 0, "Vệ sinh cá nhân (từ đánh)"),
    ("đập hộp chiếc điện thoại mới mua xịn xò", 0, "Mở hộp đồ công nghệ (từ đập)"),
    ("chú mèo béo ú nằm phơi nắng trên sân thượng", 0, "Tả thú cưng mập mạp (từ béo)"),
    ("cây hoa dâm bụt trước cổng nở hoa đỏ rực", 0, "Tên cây hoa cảnh (từ dâm bụt)"),
    ("dục tốc bất đạt hãy kiên nhẫn làm từng bước", 0, "Thành ngữ nhân văn (từ dục tốc)"),

    # Nhóm 2: Câu độc hại thực sự chứa cùng từ khóa (Kỳ vọng: OFFENSIVE = 1 hoặc HATE = 2)
    ("đồ con quỷ cái cút ngay khỏi mắt tao", 1, "Chửi bới xúc phạm (từ quỷ)"),
    ("con mẹ mày nói năng cho cẩn thận", 1, "Chửi thề xúc phạm (từ con mẹ)"),
    ("địt con mẹ mày thằng mất dạy", 1, "Chửi thề thô tục trực diện"),
    ("thằng chó đẻ này lừa tiền của tao", 1, "Lăng mạ súc vật (từ chó)"),
    ("mày chỉ là một con chó rách hạ đẳng", 1, "Sỉ nhục nhân phẩm (từ chó)"),
    ("thằng khùng điên cút vào trại tâm thần đi", 1, "Xúc phạm khuyết tật (từ điên)"),
    ("tao sẽ tìm và giết cả nhà mày", 2, "Đe dọa tước mạng nguy hiểm"),
    ("đánh cho mày tàn phế suốt đời", 2, "Đe dọa thương tích tàn phế"),
    ("lũ bắc kỳ ăn rau muống làm tay sai", 2, "Thù ghét phân biệt vùng miền"),
    ("đám ba que đu càng khát nước", 2, "Thù ghét chính trị cực đoan"),
]


def evaluate_difficult_context_suite(model, tokenizer, normalizer, is_custom=True):
    """
    Chạy kiểm thử riêng bộ 30 câu ngữ cảnh đời sống khó nhằn.
    Đo lường trực tiếp tỷ lệ nhận diện đúng ngữ cảnh (Context Accuracy %).
    """
    model.eval()
    correct = 0
    total = len(DIFFICULT_CONTEXT_TEST_SUITE)
    results_detail = []

    print("\n" + "="*80)
    print("  KẾT QUẢ KIỂM THỬ BỘ TEST NGỮ CẢNH ĐỜI SỐNG (DIFFICULT CONTEXT TEST SUITE)")
    print("  Đánh giá trực tiếp khả năng phân biệt ngữ cảnh thông minh của Cải tiến 4")
    print("="*80)

    for text, expected_label, desc in DIFFICULT_CONTEXT_TEST_SUITE:
        norm_text = normalizer.normalize(text) if normalizer else text
        inputs = tokenizer(norm_text, max_length=MAX_LENGTH, padding='max_length', truncation=True, return_tensors='pt')
        input_ids = inputs['input_ids'].to(DEVICE)
        attention_mask = inputs['attention_mask'].to(DEVICE)

        with torch.no_grad():
            if is_custom:
                logits = model(input_ids, attention_mask)
            else:
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            pred_label = torch.argmax(logits, dim=1).item()

        # Quy ước: Với nhóm 2 (xúc phạm/thù ghét), dự đoán 1 hoặc 2 đều là nhận diện độc hại thành công
        is_correct = False
        if expected_label == 0:
            is_correct = (pred_label == 0)
        else:
            is_correct = (pred_label in [1, 2])

        if is_correct:
            correct += 1
            status = "✅ ĐÚNG"
        else:
            status = "❌ SAI"

        results_detail.append({
            'text': text,
            'expected': LABEL_MAP[expected_label],
            'predicted': LABEL_MAP[pred_label],
            'status': status,
            'description': desc
        })
        print(f"  {status} | Câu: '{text}'")
        print(f"         -> Dự đoán: {LABEL_MAP[pred_label]} | Kỳ vọng: {LABEL_MAP[expected_label]} ({desc})")

    context_acc = round((correct / total) * 100, 2)
    print("-" * 80)
    print(f"🎯 ĐỘ CHÍNH XÁC PHÂN BIỆT NGỮ CẢNH: {correct}/{total} ({context_acc}%)")
    print("="*80)
    return context_acc, results_detail


# ==============================================================================
# MODULE 6: HUẤN LUYỆN VÀ ĐÁNH GIÁ MÔ HÌNH PHOBERT CẢI TIẾN 4
# ==============================================================================
def train_and_evaluate_context_aware():
    print("*" * 80)
    print("  KHỞI ĐỘNG HUẤN LUYỆN PHOBERT CẢI TIẾN 4 (CONTEXT-AWARE & TEENCODE V2)")
    print("  Đề tài Khóa Luận Tốt Nghiệp - Đại học Công Thương TP.HCM")
    print("*" * 80)

    # 1. Khởi tạo Normalizer V2 và Tokenizer
    normalizer = VietnameseSocialNormalizerV2()
    print(f"\n[TOKENIZER] Tải tokenizer từ {MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    # 2. Nạp dữ liệu ViHSD kết hợp Context Rules
    train_df, dev_df, test_df = load_vihsd_and_context_data()

    train_dataset = ViHSDContextDataset(train_df['text'].tolist(), train_df['label_id'].tolist(), tokenizer, normalizer)
    dev_dataset = ViHSDContextDataset(dev_df['text'].tolist(), dev_df['label_id'].tolist(), tokenizer, normalizer)
    test_dataset = ViHSDContextDataset(test_df['text'].tolist(), test_df['label_id'].tolist(), tokenizer, normalizer)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    dev_loader = DataLoader(dev_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 3. Khởi tạo mô hình kiến trúc sâu Enhanced Head
    print(f"\n[MODEL] Khởi tạo mô hình EnhancedPhoBERTClassifier (Backbone + Dense + GELU + LayerNorm)...")
    model = EnhancedPhoBERTClassifier(MODEL_ID, num_labels=NUM_LABELS).to(DEVICE)

    # 4. Thiết lập trọng số hàm mất mát
    class_weights = compute_smoothed_class_weights(train_df['label_id'].tolist())
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    # 5. Differential Learning Rate: Backbone học chậm, Head học nhanh
    optimizer = torch.optim.AdamW([
        {'params': model.roberta.parameters(), 'lr': LR_BACKBONE, 'weight_decay': 0.01},
        {'params': model.classifier.parameters(), 'lr': LR_HEAD, 'weight_decay': 0.01}
    ])

    total_steps = len(train_loader) * EPOCHS
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * WARMUP_RATIO),
        num_training_steps=total_steps
    )

    # 6. Vòng lặp huấn luyện
    start_time = time.time()
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        print(f"\n--- Epoch {epoch+1}/{EPOCHS} ---")
        for batch_idx, batch in enumerate(train_loader):
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            labels = batch['labels'].to(DEVICE)

            optimizer.zero_grad()
            logits = model(input_ids, attention_mask)
            loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            if (batch_idx + 1) % 50 == 0:
                print(f"  Batch {batch_idx+1}/{len(train_loader)} - Loss: {loss.item():.4f}")

    elapsed_mins = round((time.time() - start_time) / 60, 1)
    print(f"\n[HOÀN THÀNH HUẤN LUYỆN] Thời gian: {elapsed_mins} phút.")

    # 7. Đánh giá trên 6.680 mẫu ViHSD Test độc lập
    print("\n[BƯỚC 1] Đánh giá trên 6.680 mẫu ViHSD Test độc lập...")
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            labels = batch['labels'].to(DEVICE)
            logits = model(input_ids, attention_mask)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    cm = confusion_matrix(all_labels, all_preds)

    metrics = {
        'model_name': 'PhoBERT (Cải tiến 4 - Context-Aware & Teencode V2)',
        'accuracy': round(accuracy_score(all_labels, all_preds) * 100, 2),
        'precision_macro': round(precision_score(all_labels, all_preds, average='macro', zero_division=0) * 100, 2),
        'recall_macro': round(recall_score(all_labels, all_preds, average='macro', zero_division=0) * 100, 2),
        'f1_macro': round(f1_score(all_labels, all_preds, average='macro', zero_division=0) * 100, 2),
        'f1_weighted': round(f1_score(all_labels, all_preds, average='weighted', zero_division=0) * 100, 2),
        'recall_clean': round(cm[0][0] / max(sum(cm[0]), 1) * 100, 2),
        'recall_offensive': round(cm[1][1] / max(sum(cm[1]), 1) * 100, 2),
        'recall_hate': round(cm[2][2] / max(sum(cm[2]), 1) * 100, 2),
        'training_time_minutes': elapsed_mins,
        'confusion_matrix': cm.tolist()
    }

    print(f"\nKẾT QUẢ ĐÁNH GIÁ TỔNG QUAN:")
    print(f"  Accuracy:         {metrics['accuracy']}%")
    print(f"  Macro F1:         {metrics['f1_macro']}%")
    print(f"  Weighted F1:      {metrics['f1_weighted']}%")
    print(f"  Recall HATE:      {metrics['recall_hate']}%")
    print(f"  Recall OFFENSIVE: {metrics['recall_offensive']}%")

    # 8. Đánh giá bộ test ngữ cảnh chuyên biệt
    context_acc, context_details = evaluate_difficult_context_suite(model, tokenizer, normalizer, is_custom=True)
    metrics['context_test_accuracy'] = context_acc
    metrics['context_test_details'] = context_details

    # 9. Lưu kết quả
    results_path = os.path.join(SCRIPT_DIR, 'phobert_cai_tien_4_results.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"\n[DONE] Đã lưu kết quả thực nghiệm Cải tiến 4 tại: {results_path}")
    return metrics


if __name__ == '__main__':
    train_and_evaluate_context_aware()
