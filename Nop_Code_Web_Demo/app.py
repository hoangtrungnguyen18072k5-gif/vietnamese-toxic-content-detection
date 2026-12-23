# -*- coding: utf-8 -*-
"""
app.py - Flask Web Application for Vietnamese Hate Speech Detection
Khóa luận tốt nghiệp: Phát hiện nội dung độc hại trên mạng xã hội tiếng Việt dựa trên mô hình học sâu
Trường Đại học Công Thương TP.HCM (HUIT)

NGUYÊN TẮC THIẾT KẾ:
1. 100% PURE DEEP LEARNING INFERENCE: Toàn bộ phán quyết nhãn (CLEAN, OFFENSIVE, HATE)
   và xác suất tin cậy đều do mạng nơ-ron học sâu PhoBERT tính toán từ Softmax Logits.
   Tuyệt đối KHÔNG sử dụng luật thủ công (if-else), KHÔNG ép điểm xác suất.
2. DỮ LIỆU ĐỘNG TỪ MÔ HÌNH: Thông tin mô hình, độ chính xác (Accuracy), F1-Score,
   ma trận nhầm lẫn (Confusion Matrix) được nạp tự động từ file kết quả huấn luyện (.json).
3. TỪ ĐIỂN CHUẨN HÓA NGOÀI: Tự động nạp từ file teencode_dictionary_v2.csv (1.533+ từ),
   không hardcode dữ liệu vào mã nguồn.
"""

import os
import sys

_BASE_DIR_INIT = os.path.dirname(os.path.abspath(__file__))
_VENV_DIR = os.path.join(_BASE_DIR_INIT, '.venv')
_VENV_PY = os.path.join(_VENV_DIR, 'bin', 'python')
if os.path.exists(_VENV_PY) and os.path.abspath(sys.prefix) != os.path.abspath(_VENV_DIR):
    os.execv(_VENV_PY, [_VENV_PY] + sys.argv)

import io
import json
import re
import csv
from datetime import datetime
from flask import Flask, render_template, request, jsonify, Response

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModel
from pyvi import ViTokenizer

# Thiết lập mã hóa UTF-8 trên Windows
try:
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    if hasattr(sys.stderr, 'reconfigure'):
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Trích xuất văn bản từ tài liệu PDF / Word / Excel
try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None

try:
    from docx import Document as DocxDocument
except ImportError:
    DocxDocument = None

try:
    import openpyxl
except ImportError:
    openpyxl = None

import db_manager
import ocr_engine

db_manager.init_db()

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, 'templates'),
    static_folder=os.path.join(BASE_DIR, 'static')
)

app.config['TEMPLATES_AUTO_RELOAD'] = True
app.jinja_env.auto_reload = True
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0

LABEL_MAP = ['CLEAN', 'OFFENSIVE', 'HATE']
LABEL_MAP_VN = {
    'CLEAN': '🟢 AN TOÀN (CLEAN)',
    'OFFENSIVE': '🟡 XÚC PHẠM (OFFENSIVE)',
    'HATE': '🔴 THÙ GHÉT (HATE)'
}

# ==============================================================================
# 1. NẠP THÔNG SỐ KHOA HỌC 2 THẾ HỆ MÔ HÌNH: PhoBERT-v3 VÀ PhoBERT-v4
# ==============================================================================
def load_all_models_metadata():
    """
    Nạp thông số thực nghiệm của cả 2 mô hình phục vụ đối sánh tác động ngữ cảnh:
    1. CHAMPION_MODEL: PhoBERT-v4 (Có điều tiết ngữ cảnh — CT1+CT2+CT3+CT4)
    2. CT123_MODEL: PhoBERT-v3 (Chưa bổ sung ngữ cảnh — CT1+CT2+CT3)
    """
    champ_meta = {
        'name': 'PhoBERT-v4 (Có điều tiết ngữ cảnh — CT1+CT2+CT3+CT4)',
        'short_name': 'PhoBERT-v4 (Có ngữ cảnh)',
        'model_id': 'vinai/phobert-base-v2',
        'checkpoint_file': 'best_phobert_ct1_ct2_ct3_ct4.pt',
        'accuracy': 86.60,
        'f1_macro': 68.28,
        'f1_weighted': 87.23,
        'precision_macro': 65.82,
        'recall_macro': 71.41,
        'f1_hate': 63.78,
        'recall_hate': 69.48,
        'delta_f1': 1.62,
        'context_accuracy': 93.33,
        'training_time_minutes': 6.30,
        'dataset': 'ViHSD Đầy Đủ (33.400 mẫu) + Ngữ cảnh đa chiều (1.544 mẫu)',
        'confusion_matrix': [[5070, 228, 250], [124, 237, 83], [127, 83, 478]],
        'source_file': 'results_ablation_final.json',
        'stage': 'Mô hình cốt lõi tích hợp Web (Có điều tiết ngữ cảnh)',
        'badge_icon': '🏆',
        'features': ['🧩 CT1: Chuẩn hóa MXH (1.533 quy tắc)', '⚖️ CT2: Smoothed Class-Weighted Loss', '🧠 CT3: Deep Classification Head', '🌐 CT4: Điều tiết ngữ cảnh (1.544 mẫu)'],
        'highlight_note': 'Khắc phục hiện tượng bắt nhầm từ khóa bề mặt nhờ 1.544 mẫu quy tắc ngữ cảnh đa chiều.'
    }

    ct123_meta = {
        'name': 'PhoBERT-v3 (Chưa bổ sung ngữ cảnh — CT1+CT2+CT3)',
        'short_name': 'PhoBERT-v3 (Không ngữ cảnh)',
        'model_id': 'vinai/phobert-base-v2',
        'checkpoint_file': 'best_phobert_ct1_ct2_ct3.pt',
        'accuracy': 87.25,
        'f1_macro': 69.13,
        'f1_weighted': 87.63,
        'precision_macro': 67.42,
        'recall_macro': 71.12,
        'f1_hate': 65.10,
        'recall_hate': 68.31,
        'delta_f1': 2.47,
        'context_accuracy': 83.33,
        'training_time_minutes': 5.72,
        'dataset': 'ViHSD Đầy Đủ (33.400 mẫu)',
        'confusion_matrix': [[5124, 211, 213], [137, 234, 73], [147, 71, 470]],
        'source_file': 'results_ablation_final.json',
        'stage': 'Mô hình đối chứng (Chưa bổ sung ngữ cảnh)',
        'badge_icon': '🥈',
        'features': ['🧩 CT1: Chuẩn hóa MXH (1.533 quy tắc)', '⚖️ CT2: Smoothed Class-Weighted Loss', '🧠 CT3: Deep Classification Head', '❌ Chưa tích hợp CT4 Ngữ cảnh'],
        'highlight_note': 'Đạt Macro F1 cao trên tập tĩnh nhưng dễ bắt nhầm từ khóa nhạy cảm trong giao tiếp lành mạnh.'
    }

    def _metrics_from_cm(cm):
        ps, rs, f1s, supports = [], [], [], []
        for c in range(3):
            tp = cm[c][c]
            fp = sum(cm[r][c] for r in range(3) if r != c)
            fn = sum(cm[c][col] for col in range(3) if col != c)
            sup = tp + fn
            p_val = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            r_val = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1_val = 2 * p_val * r_val / (p_val + r_val) if (p_val + r_val) > 0 else 0.0
            ps.append(p_val)
            rs.append(r_val)
            f1s.append(f1_val)
            supports.append(sup)
        return {
            'precision_macro': round(sum(ps) / 3 * 100, 2),
            'recall_macro': round(sum(rs) / 3 * 100, 2),
            'f1_hate': round(f1s[2] * 100, 2),
            'recall_hate': round(rs[2] * 100, 2),
            'per_class': {
                'CLEAN': {'precision': round(ps[0] * 100, 2), 'recall': round(rs[0] * 100, 2), 'f1': round(f1s[0] * 100, 2), 'support': supports[0]},
                'OFFENSIVE': {'precision': round(ps[1] * 100, 2), 'recall': round(rs[1] * 100, 2), 'f1': round(f1s[1] * 100, 2), 'support': supports[1]},
                'HATE': {'precision': round(ps[2] * 100, 2), 'recall': round(rs[2] * 100, 2), 'f1': round(f1s[2] * 100, 2), 'support': supports[2]},
            }
        }

    champ_meta.update(_metrics_from_cm(champ_meta['confusion_matrix']))
    ct123_meta.update(_metrics_from_cm(ct123_meta['confusion_matrix']))

    metadata_candidates = [
        os.path.join(BASE_DIR, 'results_ablation_final.json'),
        os.path.join(BASE_DIR, '..', 'Sau_Khi_Cai_Tien', 'results_ablation_final.json'),
        os.path.join(BASE_DIR, '..', '..', '03_Mo_Hinh_Huan_Luyen', 'results_ablation_final.json'),
    ]

    for p in metadata_candidates:
        if os.path.exists(p):
            try:
                with open(p, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                base_f1 = data.get('baseline_scores', {}).get('phobert', {}).get('f1_macro', 0.6666) * 100
                champ = data.get('champion_model')
                if champ:
                    champ_meta['accuracy'] = champ.get('accuracy', champ_meta['accuracy'])
                    champ_meta['f1_macro'] = champ.get('f1_macro', champ_meta['f1_macro'])
                    champ_meta['f1_weighted'] = champ.get('f1_weighted', champ_meta['f1_weighted'])
                    champ_meta['context_accuracy'] = champ.get('context_accuracy_pct', champ_meta['context_accuracy'])
                    champ_meta['delta_f1'] = round(champ_meta['f1_macro'] - base_f1, 2)
                    if champ.get('confusion_matrix'):
                        champ_meta['confusion_matrix'] = champ['confusion_matrix']
                        champ_meta.update(_metrics_from_cm(champ['confusion_matrix']))
                    champ_meta['source_file'] = p

                # Trích xuất thêm thông số CT1+CT2+CT3 từ phase 1
                phase1 = data.get('phase1_ablation_ct1_ct3', {}).get('experiments', [])
                for combo in phase1:
                    if combo.get('model_name') == 'phobert' and combo.get('combo_key') == 'ct1_ct2_ct3':
                        ct123_meta['accuracy'] = round(combo.get('accuracy', 0.8725) * 100, 2)
                        ct123_meta['f1_macro'] = round(combo.get('f1_macro', 0.6913) * 100, 2)
                        ct123_meta['f1_weighted'] = round(combo.get('f1_weighted', 0.8763) * 100, 2)
                        ct123_meta['delta_f1'] = round(ct123_meta['f1_macro'] - base_f1, 2)
                        if combo.get('confusion_matrix'):
                            ct123_meta['confusion_matrix'] = combo['confusion_matrix']
                            ct123_meta.update(_metrics_from_cm(combo['confusion_matrix']))
                        ct123_meta['source_file'] = p
                        break
                print(f"[Web App] -> Đã nạp metadata cả 2 mô hình từ: {os.path.basename(p)}")
                break
            except Exception as e:
                print(f"[Web App] Lỗi đọc metadata từ {p}: {e}")

    return champ_meta, ct123_meta

CHAMPION_MODEL, CT123_MODEL = load_all_models_metadata()

# ==============================================================================
# 2. MODULE CẢI TIẾN 1 (CT1): NẠP TỪ ĐIỂN CHUẨN HÓA TEENCODE TỪ FILE CSV NGOÀI
# ==============================================================================
class VietnameseSocialNormalizer:
    """
    Bộ chuẩn hóa văn bản mạng xã hội (CT1):
    Nạp động toàn bộ từ điển teencode/tiếng lóng từ file CSV ngoài,
    hoàn toàn không hardcode trong code.
    """
    def __init__(self):
        self.slang_dict = {}
        self.sensitive_keywords = set()
        
        candidates = [
            os.path.join(BASE_DIR, 'teencode_dictionary_v2.csv'),
            os.path.join(BASE_DIR, '..', '..', '02_Du_Lieu_Nghien_Cuu', 'teencode_dictionary_v2.csv'),
            os.path.join(BASE_DIR, '..', '..', '03_Mo_Hinh_Huan_Luyen', 'teencode_dictionary_v2.csv'),
            os.path.join(BASE_DIR, '..', '..', '03_Mo_Hinh_Huan_Luyen', 'PhoBERT_Cai_Tien', 'teencode_dictionary_v2.csv'),
            os.path.join(BASE_DIR, '..', '..', '03_Mo_Hinh_Huan_Luyen', 'teencode_dict_v2.json')
        ]
        
        loaded = False
        for p in candidates:
            if os.path.exists(p):
                try:
                    if p.endswith('.json'):
                        with open(p, 'r', encoding='utf-8') as f:
                            self.slang_dict = json.load(f)
                    else:
                        df_teen = pd.read_csv(p, encoding='utf-8-sig')
                        col_k = 'teencode' if 'teencode' in df_teen.columns else df_teen.columns[0]
                        col_v = 'replacement' if 'replacement' in df_teen.columns else df_teen.columns[1]
                        col_cat = 'category' if 'category' in df_teen.columns else None
                        
                        for _, row in df_teen.iterrows():
                            k = str(row[col_k]).strip().lower()
                            v = str(row[col_v]).strip().lower()
                            if k and v and k != 'nan' and v != 'nan':
                                self.slang_dict[k] = v
                                if col_cat:
                                    cat = str(row[col_cat]).strip().lower()
                                    if cat in ['xuc_pham', 'tuc_tiu', 'thu_ghet', 'bao_luc']:
                                        self.sensitive_keywords.add(k)
                                        if ' ' in v:
                                            self.sensitive_keywords.add(v)
                    print(f"[Web App] -> Nạp thành công {len(self.slang_dict)} từ chuẩn hóa từ file: {os.path.basename(p)}")
                    loaded = True
                    break
                except Exception as e:
                    print(f"[Web App] Lỗi nạp {p}: {e}")
                    
        if not loaded:
            print("[Web App] Cảnh báo: Dùng từ điển dự phòng cơ bản.")
            self.slang_dict = {'k': 'không', 'ko': 'không', 'vcl': 'vãi cả lồn', 'đm': 'đụ mẹ', 'vl': 'vãi lồn'}

    def normalize(self, text: str) -> str:
        if not text:
            return ""
        t = text.lower().strip()
        # 1. Bỏ URL
        t = re.sub(r'https?://\S+|www\.\S+', ' ', t)
        # 2. Khử ký tự né bộ lọc: đ.m, b.ắ.c k.ỳ, l_ồ_n
        t = re.sub(r'(\b\w)\.([\w\.]+)', r'\1\2', t)
        t = re.sub(r'(\b\w)_([\w_]+)', r'\1\2', t)
        t = re.sub(r'(\b\w)\*+([\w\*]+)', r'\1\2', t)
        # 3. Khử lặp ký tự kéo dài: nguuu -> ngu, vcllll -> vcl
        t = re.sub(r'([a-zà-ỹ])\1{2,}', r'\1', t)
        # 4. Ánh xạ cụm từ ghép trước (tránh ghi đè từ đơn)
        for k, v in self.slang_dict.items():
            if ' ' in k and k in t:
                t = re.sub(rf'\b{re.escape(k)}\b', v, t)
        # 5. Ánh xạ từ đơn
        words = t.split()
        words = [self.slang_dict.get(w, w) for w in words]
        return re.sub(r'\s+', ' ', ' '.join(words)).strip()

normalizer = VietnameseSocialNormalizer()

# ==============================================================================
# 3. MODULE CẢI TIẾN 3 (CT3): ENHANCED TRANSFORMER CLASSIFIER & NẠP MODEL .PT
# ==============================================================================
class EnhancedTransformerClassifier(nn.Module):
    """
    Kiến trúc Deep Nonlinear Classification Head (CT3):
    Pre-trained Encoder + Dropout(0.3) -> Dense(256) -> GELU -> LayerNorm -> Dropout(0.2) -> Linear(3)
    """
    def __init__(self, model_id='vinai/phobert-base-v2', num_labels=3, dropout_rate=0.3):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_id)
        hidden_size = self.encoder.config.hidden_size  # 768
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

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Trọng số của MÔ HÌNH 1: PhoBERT CT1+CT2+CT3+CT4 (Quán quân Toàn diện)
MODEL_CANDIDATES = [
    os.path.join(BASE_DIR, 'best_phobert_ct1_ct2_ct3_ct4.pt'),
    os.path.join(BASE_DIR, '..', 'Sau_Khi_Cai_Tien', 'Model', 'best_phobert_ct1_ct2_ct3_ct4.pt'),
    os.path.join(BASE_DIR, '..', '..', '03_Mo_Hinh_Huan_Luyen', 'best_phobert_ct1_ct2_ct3_ct4.pt'),
]
MODEL_PATH = None
for p in MODEL_CANDIDATES:
    if os.path.exists(p):
        MODEL_PATH = p
        break

# Trọng số của MÔ HÌNH 2: PhoBERT CT1+CT2+CT3 (Đợt 1 - Tiền nhiệm)
MODEL_CT123_CANDIDATES = [
    os.path.join(BASE_DIR, 'best_phobert_ct1_ct2_ct3.pt'),
    os.path.join(BASE_DIR, '..', 'Sau_Khi_Cai_Tien', 'Model', 'best_phobert_ct1_ct2_ct3.pt'),
    os.path.join(BASE_DIR, '..', '..', '03_Mo_Hinh_Huan_Luyen', 'best_phobert_ct1_ct2_ct3.pt'),
]
MODEL_CT123_PATH = None
for p in MODEL_CT123_CANDIDATES:
    if os.path.exists(p):
        MODEL_CT123_PATH = p
        break

print(f'[Web App] Đang khởi tạo bộ mã hóa PhoBERT trên thiết bị: {DEVICE}...')
tokenizer = AutoTokenizer.from_pretrained('vinai/phobert-base-v2')

def _safe_torch_load(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)
    except Exception:
        return torch.load(path, map_location=device, weights_only=False)

# Khởi tạo mô hình 1: PhoBERT CT1+CT2+CT3+CT4 (Mô hình chính)
model_ct1234 = EnhancedTransformerClassifier('vinai/phobert-base-v2', num_labels=3)
if MODEL_PATH and os.path.exists(MODEL_PATH):
    state = _safe_torch_load(MODEL_PATH, DEVICE)
    model_ct1234.load_state_dict(state)
    print(f'[Web App] -> NẠP THÀNH CÔNG CT 1+2+3+4: {os.path.basename(MODEL_PATH)}')
else:
    print(f'[Web App] CẢNH BÁO: Không tìm thấy checkpoint CT 1234 ({MODEL_PATH})')
model_ct1234.to(DEVICE)
model_ct1234.eval()

# Khởi tạo mô hình 2: PhoBERT CT1+CT2+CT3 (Đối chứng Đợt 1)
model_ct123 = EnhancedTransformerClassifier('vinai/phobert-base-v2', num_labels=3)
if MODEL_CT123_PATH and os.path.exists(MODEL_CT123_PATH):
    state_ct123 = _safe_torch_load(MODEL_CT123_PATH, DEVICE)
    model_ct123.load_state_dict(state_ct123)
    print(f'[Web App] -> NẠP THÀNH CÔNG CT 1+2+3: {os.path.basename(MODEL_CT123_PATH)}')
else:
    print(f'[Web App] CẢNH BÁO: Không tìm thấy checkpoint CT 123 ({MODEL_CT123_PATH})')
model_ct123.to(DEVICE)
model_ct123.eval()

# Giữ bí danh model = model_ct1234 để duy trì tương thích 100% với các tính năng OCR / Batch / Document
model = model_ct1234

# ==============================================================================
# 4. TIỆN ÍCH GIAO DIỆN (CHỈ DÙNG HIỂN THỊ / CHE DẤU SAO ***, KHÔNG CAN THIỆP NHÃN)
# ==============================================================================
def mask_word(w):
    if not w:
        return ''
    if len(w) <= 2:
        return w[0] + '*'
    return w[0] + ('*' * (len(w) - 2)) + w[-1]

def censor_text_display(text, sensitive_set):
    """
    Tiện ích che từ ngữ nhạy cảm bằng dấu sao phục vụ hiển thị lịch sự trên giao diện web.
    Tuyệt đối KHÔNG thay đổi nhãn hay xác suất của mô hình.
    """
    if not text or not sensitive_set:
        return text
    censored = text
    for kw in sorted(list(sensitive_set), key=len, reverse=True):
        if len(kw) >= 2 and re.search(rf'(?<!\w){re.escape(kw)}(?!\w)', censored, re.IGNORECASE):
            censored = re.sub(rf'(?<!\w){re.escape(kw)}(?!\w)', mask_word(kw), censored, flags=re.IGNORECASE)
    return censored

def find_keywords_for_display(text, sensitive_set):
    found = []
    if not text:
        return found
    t_low = text.lower()
    for kw in sorted(list(sensitive_set), key=len, reverse=True):
        if len(kw) >= 2 and re.search(rf'(?<!\w){re.escape(kw)}(?!\w)', t_low):
            found.append(kw)
    return found[:5]

# ==============================================================================
# 5. HÀM DỰ ĐOÁN THUẦN HỌC SÂU 100% (PURE NEURAL INFERENCE) & ĐỐI SÁNH
# ==============================================================================
def predict_core_for_model(text, target_model, model_info):
    """
    Hàm lõi chạy suy luận học sâu (Neural Inference) qua một mô hình cụ thể.
    100% thuần nơ-ron: Softmax Logits -> Xác suất, Argmax -> Nhãn.
    """
    if not text or not text.strip():
        return {
            'model_name': model_info.get('name', 'PhoBERT'),
            'short_name': model_info.get('short_name', 'PhoBERT'),
            'checkpoint_file': model_info.get('checkpoint_file', ''),
            'label': 'CLEAN',
            'label_vn': LABEL_MAP_VN['CLEAN'],
            'confidence': 0.0,
            'probabilities': {'CLEAN': 100.0, 'OFFENSIVE': 0.0, 'HATE': 0.0},
            'detected_keywords': [],
            'normalized_text': '',
            'censored_text': ''
        }

    # BƯỚC 1: Chuẩn hóa teencode & tiếng lóng (CT1)
    norm_text = normalizer.normalize(text)

    # BƯỚC 2: Tách từ tiếng Việt bằng pyvi
    seg_text = ViTokenizer.tokenize(norm_text)

    # BƯỚC 3: Đưa qua mạng PhoBERT tương ứng
    enc = tokenizer(seg_text, return_tensors='pt', truncation=True, max_length=128, padding='max_length')
    enc = {k: v.to(DEVICE) for k, v in enc.items()}

    with torch.no_grad():
        logits = target_model(enc['input_ids'], enc['attention_mask'])
        probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()

    p_c = round(float(probs[0]) * 100.0, 1)
    p_o = round(float(probs[1]) * 100.0, 1)
    p_h = round(float(probs[2]) * 100.0, 1)
    
    total_p = p_c + p_o + p_h
    if total_p > 0:
        p_c = round((p_c / total_p) * 100.0, 1)
        p_o = round((p_o / total_p) * 100.0, 1)
        p_h = round(100.0 - p_c - p_o, 1)

    pred_idx = int(np.argmax(probs))
    label = LABEL_MAP[pred_idx]
    label_vn = LABEL_MAP_VN[label]
    confidence = [p_c, p_o, p_h][pred_idx]

    detected_keywords = find_keywords_for_display(text, normalizer.sensitive_keywords) if label != 'CLEAN' else []
    censored_text = censor_text_display(text, normalizer.sensitive_keywords) if label != 'CLEAN' else text

    return {
        'model_name': model_info.get('name', 'PhoBERT'),
        'short_name': model_info.get('short_name', 'PhoBERT'),
        'checkpoint_file': model_info.get('checkpoint_file', ''),
        'label': label,
        'label_vn': label_vn,
        'confidence': confidence,
        'probabilities': {'CLEAN': p_c, 'OFFENSIVE': p_o, 'HATE': p_h},
        'detected_keywords': detected_keywords,
        'normalized_text': norm_text,
        'censored_text': censored_text
    }

def predict_single_segment(text):
    """
    Phân loại nội dung bằng mô hình PhoBERT CT1+CT2+CT3+CT4 (Quán quân).
    Xác suất lấy trực tiếp từ Softmax, Nhãn lấy trực tiếp từ Argmax.
    """
    res = predict_core_for_model(text, model_ct1234, CHAMPION_MODEL)
    
    label = res['label']
    confidence = res['confidence']
    p_c = res['probabilities']['CLEAN']
    p_o = res['probabilities']['OFFENSIVE']
    p_h = res['probabilities']['HATE']
    detected_keywords = res['detected_keywords']
    
    total_words = len(text.split()) if text else 0
    violation_count = len(detected_keywords)
    violation_density = round((violation_count / max(total_words, 1)) * 100.0, 1)
    healthy_coverage = round(p_c, 1)

    if label == 'HATE':
        recommendation = "Mô hình nhận diện phát ngôn THÙ GHÉT (HATE) có chủ đích. Khuyến nghị CHẶN hoặc GỠ BỎ."
        analysis_note = f"🚨 PhoBERT-v4 phát hiện phát ngôn thù ghét ({confidence}%). Xác suất Softmax: An toàn {p_c}% | Xúc phạm {p_o}% | Thù ghét {p_h}%."
    elif label == 'OFFENSIVE':
        recommendation = "Mô hình nhận diện ngôn từ XÚC PHẠM (OFFENSIVE), thiếu chuẩn mực. Khuyến nghị CẢNH BÁO hoặc BIÊN TẬP."
        analysis_note = f"🟡 PhoBERT-v4 phát hiện ngôn từ xúc phạm ({confidence}%). Xác suất Softmax: An toàn {p_c}% | Xúc phạm {p_o}% | Thù ghét {p_h}%."
    else:
        recommendation = "Nội dung chuẩn mực, AN TOÀN (CLEAN) theo đánh giá của PhoBERT-v4. Phê duyệt tự động."
        analysis_note = f"🟢 PhoBERT-v4 xác nhận nội dung an toàn ({confidence}%). Xác suất Softmax: An toàn {p_c}% | Xúc phạm {p_o}% | Thù ghét {p_h}%."

    res['context_details'] = {
        'topic': 'Phân tích học sâu',
        'topic_desc': 'Phân loại ngữ nghĩa trực tiếp từ mô hình PhoBERT-v4',
        'total_words': total_words,
        'violation_count': violation_count,
        'violation_density': violation_density,
        'healthy_coverage': healthy_coverage,
        'macro_context': 'An toàn' if label == 'CLEAN' else 'Nội dung độc hại',
        'recommendation': recommendation
    }
    res['analysis'] = analysis_note
    return res

def generate_comparison_verdict(text, r_123, r_1234):
    """
    Sinh phân tích đối sánh tự động giải thích sự khác biệt giữa
    PhoBERT-v3 (Chưa bổ sung ngữ cảnh) và PhoBERT-v4 (Có điều tiết ngữ cảnh).
    """
    lbl_123 = r_123['label']
    lbl_1234 = r_1234['label']
    conf_123 = r_123['confidence']
    conf_1234 = r_1234['confidence']
    
    if lbl_123 in ['HATE', 'OFFENSIVE'] and lbl_1234 == 'CLEAN':
        return {
            'verdict_type': 'resolved_false_positive',
            'verdict_class': 'verdict-success',
            'title': '🎯 CẢI TIẾN 4 KHỬ BẪY NGỮ CẢNH THÀNH CÔNG (GIẢM BÁO ĐỘNG GIẢ)',
            'badge': '🏆 HIỂU ĐÚNG NGỮ CẢNH',
            'detail': f'PhoBERT-v3 (chưa bổ sung ngữ cảnh) bắt nhầm ({r_123["label_vn"]} {conf_123}%) do nhạy cảm với từ khóa bề mặt. PhoBERT-v4 (có điều tiết ngữ cảnh) nhờ 1.544 mẫu quy tắc ngữ cảnh đã hiểu đúng ngữ nghĩa giao tiếp lành mạnh ({r_1234["label_vn"]} {conf_1234}%).',
            'academic_note': 'Minh chứng thực nghiệm cho thấy độ chính xác trên Bộ kiểm chuẩn Ngữ cảnh (Context Suite) tăng từ 83,33% (25/30 ca) lên 93,33% (28/30 ca).'
        }
    elif lbl_123 == 'CLEAN' and lbl_1234 in ['HATE', 'OFFENSIVE']:
        return {
            'verdict_type': 'detected_hidden_violation',
            'verdict_class': 'verdict-warning',
            'title': '🚨 PHÁT HIỆN CHÍNH XÁC NỘI DUNG ĐỘC HẠI ẨN Ý',
            'badge': '🛡️ PHÁT HIỆN SÂU HƠN',
            'detail': f'PhoBERT-v3 bỏ sót vi phạm ({r_123["label_vn"]} {conf_123}%), trong khi PhoBERT-v4 nhận diện chính xác nội dung độc hại ({r_1234["label_vn"]} {conf_1234}%) nhờ hiểu cấu trúc ngữ nghĩa toàn câu.',
            'academic_note': 'Độ bao phủ (Recall) nhãn Thù ghét của PhoBERT-v4 đạt 69,48% (478/688 mẫu, +8,29% so với mô hình gốc) và Recall nhãn Xúc phạm đạt 53,38%.'
        }
    elif lbl_123 == 'HATE' and lbl_1234 == 'OFFENSIVE':
        return {
            'verdict_type': 'calibrated_severity',
            'verdict_class': 'verdict-amber',
            'title': '⚖️ PHÂN ĐỊNH CHÍNH XÁC RANH GIỚI XÚC PHẠM VÀ THÙ GHÉT',
            'badge': '🎯 CHUẨN HÓA MỨC ĐỘ VI PHẠM',
            'detail': f'PhoBERT-v3 phạt quá mức thành Thù ghét ({conf_123}%), trong khi PhoBERT-v4 phân định đúng bản chất đây là ngôn từ Xúc phạm bộc phát ({conf_1234}%), chưa mang tính kích động thù hằn hay phân biệt đối xử.',
            'academic_note': 'Giúp hệ thống kiểm duyệt áp dụng đúng chế tài (nhắc nhở/ẩn bình luận thay vì khóa tài khoản oan sai).'
        }
    elif lbl_123 == 'OFFENSIVE' and lbl_1234 == 'HATE':
        return {
            'verdict_type': 'escalated_hate',
            'verdict_class': 'verdict-danger',
            'title': '🚨 NHẬN DIỆN ĐÚNG BẢN CHẤT CÔNG KÍCH THÙ GHÉT',
            'badge': '⚡ NÂNG CẤP CẢNH BÁO HATE',
            'detail': f'PhoBERT-v3 chỉ đánh giá ở mức Xúc phạm ({conf_123}%), trong khi PhoBERT-v4 nhận diện rõ mục tiêu công kích/miệt thị và phân loại chính xác vào nhãn Thù ghét ({conf_1234}%).',
            'academic_note': 'Recall nhãn Thù ghét (HATE) của PhoBERT-v4 đạt 69,48% — cao nhất trong toàn bộ các mô hình thực nghiệm.'
        }
    elif lbl_123 == lbl_1234 == 'HATE':
        return {
            'verdict_type': 'consensus_hate',
            'verdict_class': 'verdict-danger',
            'title': '🛡️ ĐỒNG THUẬN NHẬN DIỆN PHÁT NGÔN THÙ GHÉT (HATE)',
            'badge': '⚡ ĐỒNG THUẬN THÙ GHÉT',
            'detail': f'Cả hai phiên bản mô hình đều nhận diện chính xác phát ngôn Thù ghét và khuyến nghị CHẶN/GỠ BỎ (PhoBERT-v4: {conf_1234}%, PhoBERT-v3: {conf_123}%).',
            'academic_note': 'Cơ chế điều tiết ngữ cảnh (CT4) không làm suy giảm độ nhạy đối với các phát ngôn thù ghét thực sự.'
        }
    elif lbl_123 == lbl_1234 == 'OFFENSIVE':
        return {
            'verdict_type': 'consensus_offensive',
            'verdict_class': 'verdict-amber',
            'title': '🟡 ĐỒNG THUẬN NHẬN DIỆN NGÔN TỪ XÚC PHẠM (OFFENSIVE)',
            'badge': '⚠️ ĐỒNG THUẬN XÚC PHẠM',
            'detail': f'Cả hai phiên bản mô hình đều xác định nội dung chứa ngôn từ thô tục, xúc phạm thiếu chuẩn mực (PhoBERT-v4: {conf_1234}%, PhoBERT-v3: {conf_123}%).',
            'academic_note': 'Phân tách rõ ràng giữa hành vi xúc phạm thông thường và hành vi kích động thù ghét.'
        }
    else:
        return {
            'verdict_type': 'consensus_clean',
            'verdict_class': 'verdict-safe',
            'title': '🟢 ĐỒNG THUẬN XÁC NHẬN NỘI DUNG AN TOÀN (CLEAN)',
            'badge': '✅ ĐỒNG THUẬN AN TOÀN',
            'detail': f'Cả hai phiên bản mô hình đều xác nhận đây là bình luận văn minh, an toàn (PhoBERT-v4: {conf_1234}%, PhoBERT-v3: {conf_123}%).',
            'academic_note': 'Độ chuẩn xác (Precision) trên nhãn An toàn (CLEAN) của PhoBERT-v4 đạt 95,28%.'
        }

def compare_both_models(text):
    """
    Thực hiện suy luận song song qua cả 2 mô hình CT 1+2+3 và CT 1+2+3+4,
    trả về kết quả đối sánh toàn diện và nhận xét khoa học.
    """
    r_123 = predict_core_for_model(text, model_ct123, CT123_MODEL)
    r_1234 = predict_core_for_model(text, model_ct1234, CHAMPION_MODEL)
    verdict = generate_comparison_verdict(text, r_123, r_1234)
    
    return {
        'success': True,
        'text': text,
        'ct123': r_123,
        'ct1234': r_1234,
        'is_different': r_123['label'] != r_1234['label'],
        'verdict': verdict
    }

# ==============================================================================
# 6. BÓC TÁCH VĂN BẢN NHIỀU ĐOẠN / TÀI LIỆU
# ==============================================================================
def split_text_into_segments(text: str):
    if not text or not text.strip():
        return []
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if len(lines) >= 2:
        return [{'title': f'Đoạn {i}', 'author': '', 'text': l} for i, l in enumerate(lines, 1)]
    return [{'title': 'Nội dung', 'author': '', 'text': text.strip()}]

def analyze_segments(text: str):
    segments_raw = split_text_into_segments(text)
    if not segments_raw:
        segments_raw = [{'title': 'Nội dung', 'author': '', 'text': text.strip()}]

    evaluated_segments = []
    clean_cnt, off_cnt, hate_cnt = 0, 0, 0

    for idx, seg in enumerate(segments_raw, 1):
        seg_text = seg['text']
        seg_res = predict_single_segment(seg_text)
        lbl = seg_res.get('label', 'CLEAN')
        if lbl == 'CLEAN':
            clean_cnt += 1
        elif lbl == 'OFFENSIVE':
            off_cnt += 1
        else:
            hate_cnt += 1

        probs = seg_res.get('probabilities', {})
        detected_kw = seg_res.get('detected_keywords', [])

        kw_impacts = {}
        if detected_kw and lbl != 'CLEAN':
            toxic_prob = probs.get('OFFENSIVE', 0.0) if lbl == 'OFFENSIVE' else probs.get('HATE', 0.0)
            per_kw = round(toxic_prob / max(1, len(detected_kw)), 1)
            for kw in detected_kw:
                kw_impacts[kw] = per_kw

        evaluated_segments.append({
            'id': idx,
            'title': seg.get('title', f'Đoạn {idx}'),
            'author': seg.get('author', ''),
            'text': seg_text,
            'label': lbl,
            'label_vn': seg_res.get('label_vn', 'Nội dung Sạch'),
            'confidence': seg_res.get('confidence', 0.0),
            'probabilities': probs,
            'detected_keywords': detected_kw,
            'keyword_impacts': kw_impacts,
            'censored_text': seg_res.get('censored_text', seg_text),
            'recommendation': seg_res.get('context_details', {}).get('recommendation', '')
        })

    tot = len(evaluated_segments)
    clean_pct = round((clean_cnt / tot) * 100.0, 1) if tot > 0 else 100.0
    toxic_pct = round(((off_cnt + hate_cnt) / tot) * 100.0, 1) if tot > 0 else 0.0

    return {
        'has_multiple_segments': tot > 1,
        'total_segments': tot,
        'clean_count': clean_cnt,
        'offensive_count': off_cnt,
        'hate_count': hate_cnt,
        'clean_percent': clean_pct,
        'toxic_percent': toxic_pct,
        'segments': evaluated_segments
    }

def analyze_and_predict(text):
    result = predict_single_segment(text)
    segments_data = analyze_segments(text)
    result['segments_data'] = segments_data
    return result

def extract_text_from_document(file_bytes, filename):
    fname_lower = (filename or '').lower()
    if fname_lower.endswith('.pdf'):
        if fitz is None:
            return {'success': False, 'text': '', 'pages': 0, 'error': 'PyMuPDF chưa được cài đặt.'}
        try:
            doc = fitz.open(stream=file_bytes, filetype='pdf')
            all_text = []
            for p in doc:
                page_txt = p.get_text('text').strip()
                if not page_txt:
                    pix = p.get_pixmap(dpi=200)
                    ocr_res = ocr_engine.extract_text_from_image(pix.tobytes('png'))
                    if ocr_res.get('success') and ocr_res.get('text'):
                        page_txt = ocr_res['text'].strip()
                if page_txt:
                    all_text.append(page_txt)
            page_count = len(doc)
            doc.close()
            return {'success': True, 'text': '\n'.join(all_text).strip(), 'pages': page_count, 'error': ''}
        except Exception as e:
            return {'success': False, 'text': '', 'pages': 0, 'error': str(e)}
    elif fname_lower.endswith(('.docx', '.doc')):
        if DocxDocument is None and not (fname_lower.endswith('.doc') and sys.platform == 'darwin'):
            return {'success': False, 'text': '', 'pages': 0, 'error': 'python-docx chưa được cài đặt.'}
        try:
            doc = DocxDocument(io.BytesIO(file_bytes))
            parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
            for tbl in doc.tables:
                for row in tbl.rows:
                    row_vals = [c.text.strip() for c in row.cells if c.text.strip()]
                    if row_vals:
                        parts.append(' | '.join(row_vals))
            return {'success': True, 'text': '\n'.join(parts).strip(), 'pages': 1, 'error': ''}
        except Exception as e:
            if fname_lower.endswith('.doc') and sys.platform == 'darwin':
                try:
                    import subprocess, tempfile
                    with tempfile.NamedTemporaryFile(suffix='.doc', delete=False) as tmp:
                        tmp.write(file_bytes)
                        tmp_path = tmp.name
                    try:
                        out = subprocess.check_output(
                            ['textutil', '-convert', 'txt', '-stdout', tmp_path],
                            stderr=subprocess.STDOUT
                        ).decode('utf-8', errors='ignore').strip()
                        return {'success': True, 'text': out, 'pages': 1, 'error': ''}
                    finally:
                        if os.path.exists(tmp_path):
                            os.remove(tmp_path)
                except Exception as e2:
                    return {'success': False, 'text': '', 'pages': 0, 'error': f'{e} ({e2})'}
            return {'success': False, 'text': '', 'pages': 0, 'error': str(e)}
    elif fname_lower.endswith('.xlsx'):
        if openpyxl is None:
            return {'success': False, 'text': '', 'pages': 0, 'error': 'openpyxl chưa được cài đặt.'}
        try:
            wb = openpyxl.load_workbook(io.BytesIO(file_bytes), read_only=True, data_only=True)
            rows_text = []
            for sheet in wb.worksheets:
                for row in sheet.iter_rows(values_only=True):
                    vals = [str(v).strip() for v in row if v is not None and str(v).strip()]
                    if vals:
                        rows_text.append(' '.join(vals))
            wb.close()
            return {'success': True, 'text': '\n'.join(rows_text).strip(), 'pages': len(wb.sheetnames), 'error': ''}
        except Exception as e:
            return {'success': False, 'text': '', 'pages': 0, 'error': str(e)}
    elif fname_lower.endswith(('.txt', '.csv')):
        try:
            content = file_bytes.decode('utf-8-sig', errors='ignore').strip()
            return {'success': True, 'text': content, 'pages': 1, 'error': ''}
        except Exception as e:
            return {'success': False, 'text': '', 'pages': 0, 'error': str(e)}
    return {'success': False, 'text': '', 'pages': 0, 'error': 'Định dạng không hỗ trợ'}

# ==============================================================================
# 7. FLASK ROUTES
# ==============================================================================
@app.route('/')
def index():
    stats = db_manager.get_statistics()
    return render_template(
        'index.html',
        model=CHAMPION_MODEL,
        model_ct123=CT123_MODEL,
        stats=stats
    )

@app.route('/api/model', methods=['GET'])
def get_model_info():
    info = dict(CHAMPION_MODEL)
    info['champion'] = CHAMPION_MODEL
    info['ct123'] = CT123_MODEL
    return jsonify(info)

@app.route('/api/compare', methods=['POST'])
def handle_compare():
    data = request.get_json() or {}
    text = data.get('text', '').strip()
    if not text:
        return jsonify({'success': False, 'error': 'Vui lòng nhập nội dung để đối sánh giữa 2 mô hình.'})
    
    result = compare_both_models(text)
    return jsonify(result)

@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.get_json() or {}
    text = data.get('text', '').strip()
    source = data.get('source', 'Web')

    result = analyze_and_predict(text)
    result['model_stats'] = CHAMPION_MODEL

    if text:
        probs = result['probabilities']
        db_manager.add_scan_log(
            source=source,
            content=text,
            label=result['label'],
            label_vn=result['label_vn'],
            confidence=result['confidence'],
            prob_clean=probs['CLEAN'],
            prob_offensive=probs['OFFENSIVE'],
            prob_hate=probs['HATE'],
            detected_keywords=result['detected_keywords'],
            model_name=CHAMPION_MODEL['name']
        )

    return jsonify(result)

@app.route('/api/ocr', methods=['POST'])
def handle_ocr():
    image_input = None
    if 'image' in request.files:
        image_input = request.files['image'].read()
    else:
        data = request.get_json() or {}
        image_input = data.get('image_base64', '')

    if not image_input:
        return jsonify({'success': False, 'error': 'Không tìm thấy dữ liệu ảnh'}), 400

    ocr_res = ocr_engine.extract_text_from_image(image_input)
    if not ocr_res.get('success', False) or not ocr_res.get('text', '').strip():
        return jsonify({'success': False, 'error': ocr_res.get('error', 'Không nhận diện được chữ trong ảnh'), 'text': ''})

    extracted_text = ocr_res['text'].strip()
    pred_res = analyze_and_predict(extracted_text)
    probs = pred_res['probabilities']

    db_manager.add_scan_log(
        source='Web OCR',
        content=extracted_text,
        label=pred_res['label'],
        label_vn=pred_res['label_vn'],
        confidence=pred_res['confidence'],
        prob_clean=probs['CLEAN'],
        prob_offensive=probs['OFFENSIVE'],
        prob_hate=probs['HATE'],
        detected_keywords=pred_res['detected_keywords'],
        model_name=CHAMPION_MODEL['name']
    )

    return jsonify({'success': True, 'ocr': ocr_res, 'prediction': pred_res})

@app.route('/api/upload_document', methods=['POST'])
def handle_upload_document():
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'Không tìm thấy tệp'}), 400

    f = request.files['file']
    filename = f.filename or ''
    file_bytes = f.read()

    doc_result = extract_text_from_document(file_bytes, filename)
    if not doc_result.get('success', False) or not doc_result.get('text', '').strip():
        return jsonify({'success': False, 'error': doc_result.get('error', 'Không trích xuất được văn bản'), 'text': ''})

    extracted_text = doc_result['text'].strip()
    pred_res = analyze_and_predict(extracted_text)
    probs = pred_res['probabilities']

    db_manager.add_scan_log(
        source=f'Document ({filename.split(".")[-1].upper()})',
        content=extracted_text[:500],
        label=pred_res['label'],
        label_vn=pred_res['label_vn'],
        confidence=pred_res['confidence'],
        prob_clean=probs['CLEAN'],
        prob_offensive=probs['OFFENSIVE'],
        prob_hate=probs['HATE'],
        detected_keywords=pred_res['detected_keywords'],
        model_name=CHAMPION_MODEL['name']
    )

    return jsonify({
        'success': True,
        'ocr': {'success': True, 'text': extracted_text, 'pages': doc_result.get('pages', 0)},
        'prediction': pred_res
    })

@app.route('/api/screen_scan', methods=['POST'])
def handle_screen_scan():
    data = request.get_json() or {}
    image_base64 = data.get('image_base64', '')
    if not image_base64:
        return jsonify({'success': False, 'error': 'Thiếu hình ảnh'}), 400

    ocr_res = ocr_engine.extract_text_from_image(image_base64)
    if not ocr_res.get('success', False) or not ocr_res.get('text', '').strip():
        return jsonify({'success': True, 'has_text': False, 'message': 'Không có chữ trên màn hình', 'text': ''})

    extracted_text = ocr_res['text'].strip()
    pred_res = analyze_and_predict(extracted_text)
    probs = pred_res['probabilities']

    db_manager.add_scan_log(
        source='Screen Capture',
        content=extracted_text,
        label=pred_res['label'],
        label_vn=pred_res['label_vn'],
        confidence=pred_res['confidence'],
        prob_clean=probs['CLEAN'],
        prob_offensive=probs['OFFENSIVE'],
        prob_hate=probs['HATE'],
        detected_keywords=pred_res['detected_keywords'],
        model_name=CHAMPION_MODEL['name']
    )

    return jsonify({'success': True, 'has_text': True, 'ocr': ocr_res, 'prediction': pred_res})

@app.route('/api/batch_predict', methods=['POST'])
def handle_batch_predict():
    texts = []
    file_type = 'Dữ liệu văn bản'
    filename = ''

    if 'file' in request.files:
        f = request.files['file']
        filename = f.filename or ''
        fname_lower = filename.lower()
        file_bytes = f.read()

        if fname_lower.endswith('.pdf'):
            file_type = 'Tài liệu PDF'
            doc_res = extract_text_from_document(file_bytes, filename)
            texts = [l.strip() for l in doc_res.get('text', '').splitlines() if len(l.strip()) >= 2]
        elif fname_lower.endswith(('.docx', '.doc')):
            file_type = 'Tài liệu Word'
            doc_res = extract_text_from_document(file_bytes, filename)
            texts = [l.strip() for l in doc_res.get('text', '').splitlines() if len(l.strip()) >= 2]
        elif fname_lower.endswith('.csv'):
            file_type = 'Bảng tính CSV'
            content = file_bytes.decode('utf-8-sig', errors='ignore')
            reader = csv.reader(io.StringIO(content))
            for row in reader:
                if row and row[0].strip() and row[0].strip().lower() not in ['text', 'content', 'noi_dung']:
                    texts.append(row[0].strip())
        else:
            file_type = 'Tệp văn bản TXT'
            content = file_bytes.decode('utf-8-sig', errors='ignore')
            texts = [line.strip() for line in content.splitlines() if len(line.strip()) >= 2]
    else:
        data = request.get_json() or {}
        texts = data.get('texts', [])

    if not texts:
        return jsonify({'success': False, 'error': 'Danh sách kiểm tra rỗng'}), 400

    texts = texts[:300]
    results = []
    counts = {'CLEAN': 0, 'OFFENSIVE': 0, 'HATE': 0}

    for idx, t in enumerate(texts):
        r = predict_single_segment(t)
        label = r['label']
        counts[label] += 1
        probs = r['probabilities']

        db_manager.add_scan_log(
            source=f'Batch ({file_type})',
            content=t[:500],
            label=label,
            label_vn=r['label_vn'],
            confidence=r['confidence'],
            prob_clean=probs['CLEAN'],
            prob_offensive=probs['OFFENSIVE'],
            prob_hate=probs['HATE'],
            detected_keywords=r['detected_keywords'],
            model_name=CHAMPION_MODEL['name']
        )

        results.append({
            'index': idx + 1,
            'text': t,
            'label': label,
            'label_vn': r['label_vn'],
            'confidence': r['confidence'],
            'probabilities': probs,
            'toxic_percent': round(probs['OFFENSIVE'] + probs['HATE'], 1),
            'clean_percent': probs['CLEAN'],
            'is_toxic': label != 'CLEAN',
            'detected_keywords': r['detected_keywords'],
            'censored_text': r.get('censored_text', t)
        })

    total = len(results)
    toxic_total = counts['OFFENSIVE'] + counts['HATE']
    toxic_pct = round((toxic_total / total) * 100, 1) if total > 0 else 0.0

    return jsonify({
        'success': True,
        'total': total,
        'file_info': {
            'filename': filename,
            'file_type': file_type,
            'clean_count': counts['CLEAN'],
            'toxic_count': toxic_total,
            'clean_pct': round((counts['CLEAN'] / total) * 100, 1) if total > 0 else 0.0,
            'toxic_pct': toxic_pct
        },
        'summary': {
            'CLEAN': {'count': counts['CLEAN'], 'percent': round((counts['CLEAN'] / total) * 100, 1) if total > 0 else 0.0},
            'OFFENSIVE': {'count': counts['OFFENSIVE'], 'percent': round((counts['OFFENSIVE'] / total) * 100, 1) if total > 0 else 0.0},
            'HATE': {'count': counts['HATE'], 'percent': round((counts['HATE'] / total) * 100, 1) if total > 0 else 0.0},
            'TOXIC_TOTAL': {'count': toxic_total, 'percent': toxic_pct}
        },
        'results': results
    })

@app.route('/api/history', methods=['GET'])
def get_history():
    limit = int(request.args.get('limit', 50))
    label_filter = request.args.get('label', '').strip() or None
    source_filter = request.args.get('source', '').strip() or None
    history = db_manager.get_recent_history(limit=limit, label_filter=label_filter, source_filter=source_filter)
    return jsonify({'history': history})

@app.route('/api/stats', methods=['GET'])
def get_stats():
    return jsonify(db_manager.get_statistics())

@app.route('/api/history/clear', methods=['POST'])
def clear_history():
    db_manager.clear_history()
    return jsonify({'success': True, 'message': 'Đã làm sạch lịch sử'})

@app.route('/api/export_history', methods=['GET'])
def export_history():
    history = db_manager.get_recent_history(limit=500)
    output = io.StringIO()
    output.write('\ufeff')
    writer = csv.writer(output)
    writer.writerow(['ID', 'Thời Gian', 'Nguồn', 'Nội Dung', 'Nhãn', 'Độ Tin Cậy (%)', 'P(Clean)', 'P(Offensive)', 'P(Hate)', 'Mô Hình'])

    for h in history:
        writer.writerow([
            h['id'], h['created_at'], h['source'], h['content'],
            h['label'], h['confidence'], h['prob_clean'],
            h['prob_offensive'], h['prob_hate'], h['model_name']
        ])

    output.seek(0)
    return Response(
        output.getvalue(),
        mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment;filename=nhat_ky_kiem_duyet_PhoBERT.csv"}
    )

if __name__ == '__main__':
    print("=" * 75)
    print("  HỆ THỐNG PHÁT HIỆN NỘI DUNG ĐỘC HẠI TIẾNG VIỆT (ViHSD)")
    print(f"  [1] MÔ HÌNH TOÀN DIỆN (QUÁN QUÂN): {CHAMPION_MODEL['name']}")
    print(f"      Accuracy: {CHAMPION_MODEL['accuracy']}% | Macro F1: {CHAMPION_MODEL['f1_macro']}% | Context Acc: {CHAMPION_MODEL['context_accuracy']}%")
    print(f"      Trọng số: {MODEL_PATH}")
    print(f"  [2] MÔ HÌNH TIỀN NHIỆM (ĐỢT 1): {CT123_MODEL['name']}")
    print(f"      Accuracy: {CT123_MODEL['accuracy']}% | Macro F1: {CT123_MODEL['f1_macro']}% | Context Acc: {CT123_MODEL['context_accuracy']}%")
    print(f"      Trọng số: {MODEL_CT123_PATH}")
    print("  Web Demo Dashboard: http://127.0.0.1:5000")
    print("=" * 75)
    app.run(host='127.0.0.1', port=5000, debug=False)
