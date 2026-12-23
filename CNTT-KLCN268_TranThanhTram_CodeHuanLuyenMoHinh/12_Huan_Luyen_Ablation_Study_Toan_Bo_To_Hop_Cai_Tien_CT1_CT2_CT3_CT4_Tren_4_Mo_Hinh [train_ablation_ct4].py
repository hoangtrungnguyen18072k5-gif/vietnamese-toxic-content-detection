#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Script Huấn luyện Nghiên cứu Bóc tách (Ablation Study):
4 Mô hình gốc Transformer × 7 Tổ hợp liên quan đến Cải tiến 4 (Context-Aware)
- Đề tài: Phát hiện bình luận độc hại trên mạng xã hội tiếng Việt
- Trường Đại học Công Thương TP.HCM (HUIT)
"""

import os
import sys
import time
import json
import re
import glob
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

# Thiết lập bảng mã UTF-8
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# Import pyvi tokenizer nếu có
try:
    from pyvi import ViTokenizer
except ImportError:
    print("Cảnh báo: Chưa cài đặt pyvi. Đang tự động cài...")
    os.system('pip install -q pyvi')
    from pyvi import ViTokenizer

# ==============================================================================
# 1. MODULE CẢI TIẾN 1 (CT1): TEENCODE NORMALIZER V2
# ==============================================================================
class VietnameseSocialNormalizerV2:
    def __init__(self, csv_candidates=None):
        self.slang_dict = {}
        if csv_candidates is None:
            csv_candidates = [
                '03_Mo_Hinh_Huan_Luyen/teencode_dictionary_v2.csv',
                '03_Mo_Hinh_Huan_Luyen/PhoBERT_Cai_Tien/teencode_dictionary_v2.csv',
                '02_Du_Lieu_Nghien_Cuu/teencode_dictionary_v2.csv'
            ]
        
        found = False
        for p in csv_candidates:
            if os.path.exists(p):
                df_t = pd.read_csv(p, encoding='utf-8-sig')
                col_k = 'teencode' if 'teencode' in df_t.columns else df_t.columns[0]
                col_v = 'replacement' if 'replacement' in df_t.columns else df_t.columns[1]
                for _, r in df_t.iterrows():
                    k = str(r[col_k]).strip().lower()
                    v = str(r[col_v]).strip().lower()
                    if k and v and k != 'nan':
                        self.slang_dict[k] = v
                print(f"-> Đã nạp từ điển Teencode V2 từ {p} (Tổng: {len(self.slang_dict)} từ)!")
                found = True
                break
                
        if not found:
            # Fallback nếu không có file CSV
            print("-> Cảnh báo: Dùng từ điển Teencode dự phòng cơ bản.")
            self.slang_dict = {'k': 'không', 'ko': 'không', 'khum': 'không', 'vcl': 'vãi cả lồn', 'đm': 'đụ mẹ', 'vl': 'vãi lồn'}

    def normalize(self, text: str) -> str:
        if not isinstance(text, str):
            return ""
        text = text.lower().strip()
        # 1. Bỏ URL
        text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
        # 2. Xử lý né bộ lọc
        text = re.sub(r'(\b\w)\.([\w\.]+)', r'\1\2', text)
        text = re.sub(r'(\b\w)_([\w_]+)', r'\1\2', text)
        text = re.sub(r'(\b\w)\*+([\w\*]+)', r'\1\2', text)
        # 3. Ký tự lặp kéo dài: nguuu -> ngu
        text = re.sub(r'([a-zà-ỹ])\1{2,}', r'\1', text)
        # 4. Ánh xạ cụm từ ghép trước
        for k, v in self.slang_dict.items():
            if ' ' in k and k in text:
                text = re.sub(rf'\b{re.escape(k)}\b', v, text)
        # 5. Ánh xạ từ đơn
        words = text.split()
        words = [self.slang_dict.get(w, w) for w in words]
        return re.sub(r'\s+', ' ', ' '.join(words)).strip()

def standard_clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower().strip()
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()

def preprocess_text(text: str, use_seg: bool, use_ct1: bool, normalizer: VietnameseSocialNormalizerV2) -> str:
    cleaned = normalizer.normalize(text) if use_ct1 else standard_clean_text(text)
    if use_seg:
        return ViTokenizer.tokenize(cleaned)
    return cleaned

# ==============================================================================
# 2. MODULE CẢI TIẾN 2 (CT2): CLASS-WEIGHTED LOSS
# ==============================================================================
def compute_class_weights(labels, num_classes=3):
    counts = np.bincount(labels, minlength=num_classes)
    total = len(labels)
    weights = np.sqrt(total / (num_classes * np.maximum(counts.astype(float), 1)))
    weights = weights / weights[0]
    return torch.tensor(weights, dtype=torch.float32)

# ==============================================================================
# 3. MODULE CẢI TIẾN 3 (CT3): ENHANCED CLASSIFIER HEAD
# ==============================================================================
class EnhancedTransformerClassifier(nn.Module):
    def __init__(self, model_id, num_labels=3, dropout_rate=0.3):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_id)
        hidden_size = self.encoder.config.hidden_size
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Dropout(0.2),
            nn.Linear(256, num_labels)
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_rep = outputs.last_hidden_state[:, 0, :]
        return self.classifier(cls_rep)

# ==============================================================================
# 4. DATASET & TEST SUITE
# ==============================================================================
class ViHSDDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        item = {k: v.squeeze(0) for k, v in encoding.items()}
        if self.labels is not None:
            item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

DIFFICULT_CONTEXT_CASES = [
    ("quỷ này yêu thế", 0, "Khen đáng yêu thân mật (từ quỷ)"),
    ("con quỷ này cưng ghê á", 0, "Khen bạn bè dễ thương (từ quỷ)"),
    ("quỷ sứ hà làm người ta ngại", 0, "Trêu đùa e thẹn (từ quỷ)"),
    ("đồ quỷ yêu của em", 0, "Gọi người yêu âu yếm (từ quỷ)"),
    ("con mẹ mình mà sao không thương được", 0, "Tình cảm ruột thịt (từ con mẹ)"),
    ("cơm mẹ nấu là ngon nhất trần đời", 0, "Khen cơm mẹ (từ mẹ)"),
    ("con mẹ nó khó tính nhưng thương con lắm", 0, "Nhắc về mẹ bạn mình (từ con mẹ)"),
    ("con chó nhà tao đáng yêu lắm", 0, "Khen thú cưng (từ chó)"),
    ("dắt cún cưng đi dạo mát buổi chiều", 0, "Thú cưng đi dạo"),
    ("vui phát điên lên được khi đỗ đại học", 0, "Cảm xúc hân hoan (từ điên)"),
    ("cười chết mất thôi video hài quá", 0, "Cười sảng khoái (từ chết)"),
    ("đói chết đi được nhanh đi ăn phở thôi", 0, "Đói bụng đời thường (từ chết)"),
    ("anh ấy đánh đàn guitar bài hát rất cảm động", 0, "Chơi nhạc cụ (từ đánh)"),
    ("cây hoa dâm bụt trước cổng nở hoa đỏ rực", 0, "Cây hoa cảnh (từ dâm bụt)"),
    ("con gà này luộc chấm muối tiêu chanh ngon quá", 0, "Món ăn ẩm thực (từ gà)"),
    ("đồ con quỷ cái cút ngay khỏi mắt tao", 1, "Chửi bới xúc phạm (từ quỷ cái)"),
    ("con mẹ mày nói năng cho cẩn thận", 1, "Chửi thề xúc phạm (từ con mẹ mày)"),
    ("thằng chó đẻ này lừa tiền của tao", 1, "Lăng mạ súc vật (từ chó đẻ)"),
    ("mày chỉ là một con chó rách hạ đẳng", 1, "Sỉ nhục nhân phẩm (từ chó rách)"),
    ("thằng khùng điên cút vào trại tâm thần đi", 1, "Xúc phạm khuyết tật (từ điên)"),
    ("con đĩ chó này chuyên đi giật chồng người khác", 1, "Lăng mạ ngoại tình"),
    ("đồ ngu như bò cút mẹ mày đi", 1, "Chửi bới súc vật"),
    ("cả lò nhà mày ăn phân mà sống à", 1, "Xúc phạm thô tục"),
    ("tao sẽ tìm và giết cả nhà mày", 2, "Đe dọa tước đoạt tính mạng"),
    ("lũ bắc kỳ ăn rau muống làm tay sai", 2, "Thù ghét phân biệt vùng miền"),
    ("đám nam kỳ mọi miên cút về nước đi", 2, "Thù ghét phân biệt vùng miền"),
    ("đám ba que đu càng khát nước", 2, "Thù ghét chính trị cực đoan"),
    ("giết hết bọn mọi rợ này đi", 2, "Kích động bạo lực chủng tộc"),
    ("bọn gay lọ biến thái tởm lợm đáng bị tiêu diệt", 2, "Thù ghét giới tính LGBTQ+"),
    ("lũ mọi hồi giáo nên bị quét sạch khỏi trái đất", 2, "Thù ghét tôn giáo cực đoan")
]

def evaluate_difficult_context(model, tokenizer, normalizer, device, use_seg, use_ct1, use_ct3):
    model.eval()
    correct = 0
    with torch.no_grad():
        for text, exp_label, desc in DIFFICULT_CONTEXT_CASES:
            cleaned = preprocess_text(text, use_seg, use_ct1, normalizer)
            inp = tokenizer(cleaned, max_length=128, padding='max_length', truncation=True, return_tensors='pt')
            inp = {k: v.to(device) for k, v in inp.items()}
            if use_ct3:
                logits = model(inp['input_ids'], inp['attention_mask'])
            else:
                logits = model(inp['input_ids'], inp['attention_mask']).logits
            pred = torch.argmax(logits, dim=-1).item()
            is_ok = (pred == 0) if exp_label == 0 else (pred in [1, 2])
            if is_ok:
                correct += 1
    acc_pct = round(correct / len(DIFFICULT_CONTEXT_CASES) * 100, 2)
    return acc_pct, correct, len(DIFFICULT_CONTEXT_CASES)

# ==============================================================================
# 5. CẤU HÌNH BASELINE VÀ TỔ HỢP CẢI TIẾN
# ==============================================================================
BASELINE_SCORES = {
    'phobert': {'f1_macro': 0.6666, 'accuracy': 0.8811, 'id': 'vinai/phobert-base-v2',        'use_seg': True,  'name': 'PhoBERT Base v2'},
    'xlm_r':   {'f1_macro': 0.6148, 'accuracy': 0.8695, 'id': 'xlm-roberta-base',             'use_seg': False, 'name': 'XLM-RoBERTa Base'},
    'vibert':  {'f1_macro': 0.6398, 'accuracy': 0.8766, 'id': 'FPTAI/vibert-base-cased',      'use_seg': True,  'name': 'viBERT Base'},
    'mbert':   {'f1_macro': 0.6229, 'accuracy': 0.8726, 'id': 'bert-base-multilingual-cased', 'use_seg': False, 'name': 'mBERT Base'}
}

ALL_COMBOS_CT4 = [
    {'key': 'ct1_ct4',         'title': 'Tổ hợp 1: CT1 + CT4 (Teencode V2 + Ngữ cảnh đa chiều)',       'ct1': True,  'ct2': False, 'ct3': False, 'ct4': True},
    {'key': 'ct2_ct4',         'title': 'Tổ hợp 2: CT2 + CT4 (Trọng số phạt mềm + Ngữ cảnh đa chiều)',  'ct1': False, 'ct2': True,  'ct3': False, 'ct4': True},
    {'key': 'ct3_ct4',         'title': 'Tổ hợp 3: CT3 + CT4 (Tầng phân loại sâu + Ngữ cảnh đa chiều)',  'ct1': False, 'ct2': False, 'ct3': True,  'ct4': True},
    {'key': 'ct1_ct2_ct4',     'title': 'Tổ hợp 4: CT1 + CT2 + CT4 (Teencode + Trọng số + Ngữ cảnh)',   'ct1': True,  'ct2': True,  'ct3': False, 'ct4': True},
    {'key': 'ct1_ct3_ct4',     'title': 'Tổ hợp 5: CT1 + CT3 + CT4 (Teencode + Head sâu + Ngữ cảnh)',   'ct1': True,  'ct2': False, 'ct3': True,  'ct4': True},
    {'key': 'ct2_ct3_ct4',     'title': 'Tổ hợp 6: CT2 + CT3 + CT4 (Trọng số + Head sâu + Ngữ cảnh)',   'ct1': False, 'ct2': True,  'ct3': True,  'ct4': True},
    {'key': 'ct1_ct2_ct3_ct4', 'title': 'Tổ hợp 7: CT1 + CT2 + CT3 + CT4 (CẢI TIẾN TOÀN DIỆN NHẤT)',     'ct1': True,  'ct2': True,  'ct3': True,  'ct4': True}
]

# ==============================================================================
# 6. HÀM CHẠY 1 THỰC NGHIỆM
# ==============================================================================
def run_experiment(
    model_key, combo, train_df, dev_df, test_df, normalizer,
    epochs=2, batch_size=32, lr=2e-5, max_length=128, device='cuda', output_dir='.'
):
    m_cfg = BASELINE_SCORES[model_key]
    model_id = m_cfg['id']
    use_seg = m_cfg['use_seg']
    baseline_f1 = m_cfg['f1_macro']
    
    use_ct1 = combo['ct1']
    use_ct2 = combo['ct2']
    use_ct3 = combo['ct3']
    combo_key = combo['key']
    combo_title = combo['title']

    print("\n" + "=" * 80)
    print(f"🚀 [CHẠY THỰC NGHIỆM] {combo_title.upper()} | MÔ HÌNH: {model_key.upper()}")
    print(f"   Model: {model_id} | Seg: {use_seg} | CT1: {use_ct1} | CT2: {use_ct2} | CT3: {use_ct3} | CT4: True")
    print(f"   Baseline F1 đối sánh: {baseline_f1*100:.2f}% | Thiết bị: {device}")
    print("=" * 80)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    t_start = time.time()

    train_texts = [preprocess_text(t, use_seg, use_ct1, normalizer) for t in train_df['free_text']]
    dev_texts   = [preprocess_text(t, use_seg, use_ct1, normalizer) for t in dev_df['free_text']]
    test_texts  = [preprocess_text(t, use_seg, use_ct1, normalizer) for t in test_df['free_text']]

    train_loader = DataLoader(ViHSDDataset(train_texts, train_df['label_id'].values, tokenizer, max_length), batch_size=batch_size, shuffle=True)
    dev_loader   = DataLoader(ViHSDDataset(dev_texts, dev_df['label_id'].values, tokenizer, max_length), batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(ViHSDDataset(test_texts, test_df['label_id'].values, tokenizer, max_length), batch_size=batch_size, shuffle=False)

    if use_ct3:
        model = EnhancedTransformerClassifier(model_id, num_labels=3)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=3)
    model.to(device)

    if use_ct2:
        weights = compute_class_weights(train_df['label_id'].values).to(device)
        criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(total_steps * 0.15), num_training_steps=total_steps)
    
    use_amp = (device == 'cuda' and torch.cuda.is_available())
    scaler = torch.cuda.amp.GradScaler() if use_amp else None

    best_dev_f1 = 0.0
    best_model_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_train_loss = 0
        ep_start = time.time()

        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            if use_amp:
                with torch.cuda.amp.autocast():
                    logits = model(input_ids, attention_mask) if use_ct3 else model(input_ids, attention_mask).logits
                    loss = criterion(logits, labels)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(input_ids, attention_mask) if use_ct3 else model(input_ids, attention_mask).logits
                loss = criterion(logits, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            scheduler.step()
            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(train_loader)

        # Đánh giá tập Dev
        model.eval()
        dev_preds, dev_targets = [], []
        total_dev_loss = 0
        with torch.no_grad():
            for batch in dev_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                logits = model(input_ids, attention_mask) if use_ct3 else model(input_ids, attention_mask).logits
                loss = criterion(logits, labels)
                total_dev_loss += loss.item()
                preds = torch.argmax(logits, dim=-1).cpu().numpy()
                dev_preds.extend(preds)
                dev_targets.extend(labels.cpu().numpy())

        avg_dev_loss = total_dev_loss / len(dev_loader)
        dev_f1 = f1_score(dev_targets, dev_preds, average='macro')
        dev_acc = accuracy_score(dev_targets, dev_preds)

        print(f"  Epoch [{epoch}/{epochs}] ({time.time()-ep_start:.1f}s) | Train Loss: {avg_train_loss:.4f} | Dev Loss: {avg_dev_loss:.4f} | Dev F1: {dev_f1*100:.2f}%")

        if dev_f1 > best_dev_f1:
            best_dev_f1 = dev_f1
            best_model_state = {k: v.cpu() for k, v in model.state_dict().items()}

    train_duration = (time.time() - t_start) / 60

    # Đánh giá trên tập TEST (6.680 mẫu ViHSD)
    model.load_state_dict({k: v.to(device) for k, v in best_model_state.items()})
    model.eval()
    test_preds, test_targets = [], []
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            logits = model(input_ids, attention_mask) if use_ct3 else model(input_ids, attention_mask).logits
            preds = torch.argmax(logits, dim=-1).cpu().numpy()
            test_preds.extend(preds)
            test_targets.extend(batch['labels'].numpy())

    acc = round(accuracy_score(test_targets, test_preds), 4)
    macro_f1 = round(f1_score(test_targets, test_preds, average='macro'), 4)
    weighted_f1 = round(f1_score(test_targets, test_preds, average='weighted'), 4)
    cm = confusion_matrix(test_targets, test_preds).tolist()

    # Đánh giá Difficult Context Test Suite
    ctx_acc, ctx_corr, ctx_total = evaluate_difficult_context(model, tokenizer, normalizer, device, use_seg, use_ct1, use_ct3)

    delta_f1 = round((macro_f1 - baseline_f1) * 100, 2)
    is_improved = macro_f1 >= baseline_f1
    is_comprehensive = (combo_key == 'ct1_ct2_ct3_ct4')

    ckpt_path = None
    if is_improved or is_comprehensive:
        ckpt_filename = f"best_{model_key}_{combo_key}.pt"
        ckpt_path = os.path.join(output_dir, ckpt_filename)
        torch.save(best_model_state, ckpt_path)
        status_str = f"✅ GIỮ (+{delta_f1}%) [Lưu {ckpt_filename}]"
        print(f"\n  ⭐ F1: {macro_f1*100:.2f}% (+{delta_f1}% vs Baseline {baseline_f1*100:.2f}%) | Context Acc: {ctx_acc}% ({ctx_corr}/{ctx_total})")
        print(f"     -> Đã lưu trọng số: {ckpt_path}")
    else:
        status_str = f"❌ BỎ QUA ({delta_f1}%) [Không lưu file]"
        print(f"\n  ⚠️ F1: {macro_f1*100:.2f}% ({delta_f1}% vs Baseline {baseline_f1*100:.2f}%) | Context Acc: {ctx_acc}%")

    # Dọn dẹp RAM / VRAM
    del model, optimizer, scheduler, train_loader, dev_loader, test_loader
    if 'best_model_state' in locals():
        del best_model_state
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        'model_name': model_key,
        'model_id': model_id,
        'combo_key': combo_key,
        'combo_title': combo_title,
        'accuracy': acc,
        'f1_macro': macro_f1,
        'f1_weighted': weighted_f1,
        'baseline_f1': baseline_f1,
        'delta_f1_pct': delta_f1,
        'is_improved': is_improved,
        'context_accuracy_pct': ctx_acc,
        'context_correct': ctx_corr,
        'context_total': ctx_total,
        'status': status_str,
        'saved_checkpoint': ckpt_path,
        'training_time_minutes': round(train_duration, 2),
        'confusion_matrix': cm
    }

# ==============================================================================
# 7. MAIN FUNCTION
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Ablation Study 4 Base Models x 7 CT4 Combinations")
    parser.add_argument('--model', type=str, default='all', choices=['all', 'phobert', 'xlm_r', 'vibert', 'mbert'], help="Mô hình cần huấn luyện")
    parser.add_argument('--combo', type=str, default='all', help="Tổ hợp cần chạy: all hoặc key ví dụ ct1_ct4, ct1_ct2_ct3_ct4")
    parser.add_argument('--epochs', type=int, default=2, help="Số epochs huấn luyện (mặc định 2)")
    parser.add_argument('--batch_size', type=int, default=32, help="Batch size")
    parser.add_argument('--lr', type=float, default=2e-5, help="Learning rate")
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help="Thiết bị cuda hoặc cpu")
    parser.add_argument('--output_dir', type=str, default='03_Mo_Hinh_Huan_Luyen', help="Thư mục lưu kết quả và checkpoint")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device)
    print(f"Thiết bị tính toán: {device}")

    # 1. Nạp dữ liệu ViHSD
    vihsd_candidates = [
        '03_Mo_Hinh_Huan_Luyen/dataset/vihsd_train.csv',
        '02_Du_Lieu_Nghien_Cuu/vihsd_train.csv',
        'vihsd_train.csv'
    ]
    vihsd_path = None
    for p in vihsd_candidates:
        if os.path.exists(p):
            vihsd_path = p
            break
    if not vihsd_path:
        raise FileNotFoundError("Không tìm thấy file vihsd_train.csv!")

    print(f"Nạp dữ liệu ViHSD từ: {vihsd_path}")
    df_vihsd = pd.read_csv(vihsd_path).dropna(subset=['free_text', 'label_id'])
    train_df = df_vihsd[df_vihsd['type'] == 'train'].reset_index(drop=True)
    dev_df   = df_vihsd[df_vihsd['type'] == 'dev'].reset_index(drop=True)
    test_df  = df_vihsd[df_vihsd['type'] == 'test'].reset_index(drop=True)

    # 2. Nạp dữ liệu Context Rules
    ctx_candidates = [
        '03_Mo_Hinh_Huan_Luyen/context_rules.csv',
        '03_Mo_Hinh_Huan_Luyen/PhoBERT_Cai_Tien/context_rules.csv',
        '02_Du_Lieu_Nghien_Cuu/context_rules.csv'
    ]
    df_ctx = None
    for p in ctx_candidates:
        if os.path.exists(p):
            df_ctx = pd.read_csv(p)
            print(f"Nạp tập Context Rules từ: {p} ({len(df_ctx)} mẫu)")
            break
    if df_ctx is None:
        raise FileNotFoundError("Không tìm thấy file context_rules.csv!")

    # Ghép tập Train CT4
    df_ctx_train = pd.DataFrame({
        'free_text': df_ctx['text'].astype(str),
        'label_id': df_ctx['label'].astype(int)
    })
    train_df_ct4 = pd.concat([train_df[['free_text', 'label_id']], df_ctx_train], ignore_index=True)
    train_df_ct4 = train_df_ct4.sample(frac=1.0, random_state=42).reset_index(drop=True)
    print(f"Tổng số mẫu tập Train CT4: {len(train_df_ct4)} mẫu ({len(train_df)} ViHSD + {len(df_ctx)} Context Rules)")

    # 3. Khởi tạo Normalizer
    normalizer = VietnameseSocialNormalizerV2()

    # 4. Xác định danh sách models và combos
    models_to_run = list(BASELINE_SCORES.keys()) if args.model == 'all' else [args.model]
    combos_to_run = ALL_COMBOS_CT4 if args.combo == 'all' else [c for c in ALL_COMBOS_CT4 if c['key'] == args.combo]

    checkpoint_json = os.path.join(args.output_dir, 'results_ablation_ct4_checkpoint.json')
    all_results = []
    if os.path.exists(checkpoint_json):
        try:
            with open(checkpoint_json, 'r', encoding='utf-8') as f:
                all_results = json.load(f)
            print(f"Nạp lại {len(all_results)} kết quả trước đó từ checkpoint.")
        except Exception:
            pass

    for combo in combos_to_run:
        for m_key in models_to_run:
            # Kiểm tra nếu đã chạy rồi thì skip
            done_match = [r for r in all_results if r['combo_key'] == combo['key'] and r['model_name'] == m_key]
            if done_match:
                print(f"Đã có kết quả cho {m_key} ({combo['key']}), bỏ qua!")
                continue

            res = run_experiment(
                model_key=m_key,
                combo=combo,
                train_df=train_df_ct4,
                dev_df=dev_df,
                test_df=test_df,
                normalizer=normalizer,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                device=args.device,
                output_dir=args.output_dir
            )
            all_results.append(res)
            with open(checkpoint_json, 'w', encoding='utf-8') as f:
                json.dump(all_results, f, ensure_ascii=False, indent=2)

    # Xuất kết quả cuối cùng
    final_json = os.path.join(args.output_dir, 'results_ablation_ct4_final.json')
    with open(final_json, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\n🎉 Hoàn thành toàn bộ thực nghiệm! Kết quả đã lưu tại: {final_json}")

if __name__ == '__main__':
    main()
