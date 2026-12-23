# -*- coding: utf-8 -*-
"""
train_baseline_models.py
Thực nghiệm các mô hình Baseline học máy truyền thống theo yêu cầu Tuần 3 (SV2, SV3):
1. Baseline 1: TF-IDF + Logistic Regression
2. Baseline 2: TF-IDF + Linear SVM (LinearSVC)
3. Baseline 3: TF-IDF + Complement Naive Bayes (được thiết kế tối ưu cho dữ liệu mất cân bằng)

Huấn luyện trên đúng tập Train 8.000 mẫu phân tầng (SEED=42) và đánh giá trên 100% tập Test (6.680 mẫu) của ViHSD.
Đo lường toàn diện: Accuracy, Macro F1, Weighted F1, Macro Precision, Macro Recall, F1 từng lớp, Confusion Matrix, và Thời gian chạy.
Lưu kết quả ra file JSON: 03_Mo_Hinh_Huan_Luyen/baseline_results.json.
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

sys.stdout.reconfigure(encoding='utf-8')

SEED = 42
TRAIN_SUBSAMPLE = None  # Đã nâng cấp lên toàn bộ tập Train (24.048 mẫu) đồng bộ với Kaggle
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
DATASET_PATH = os.path.join(PROJECT_ROOT, '02_Du_Lieu_Nghien_Cuu', 'vihsd_train.csv')
RESULTS_PATH = os.path.join(SCRIPT_DIR, 'baseline_results.json')

print("=" * 75)
print("  HUẤN LUYỆN VÀ ĐÁNH GIÁ CÁC MÔ HÌNH BASELINE HỌC MÁY TRUYỀN THỐNG (TUẦN 3)")
print("  Tập dữ liệu: ViHSD | Tập Train: 24.048 mẫu | Tập Test: 6.680 mẫu")
print("=" * 75)

# 1. Nạp dữ liệu
print(f"\n[1] Nạp dữ liệu từ {DATASET_PATH}...")
df = pd.read_csv(DATASET_PATH)
df = df.dropna(subset=['free_text', 'label_id'])

train_df = df[df['type'] == 'train'].reset_index(drop=True)
dev_df = df[df['type'] == 'dev'].reset_index(drop=True)
test_df = df[df['type'] == 'test'].reset_index(drop=True)

# Lấy mẫu phân tầng 8.000 mẫu trên Train
if TRAIN_SUBSAMPLE and len(train_df) > TRAIN_SUBSAMPLE:
    train_df = train_df.groupby('label_id', group_keys=False).apply(
        lambda x: x.sample(n=min(len(x), int(TRAIN_SUBSAMPLE * len(x) / len(train_df))),
                           random_state=SEED)
    ).reset_index(drop=True)

print(f"  + Số lượng mẫu: Train = {len(train_df)}, Dev = {len(dev_df)}, Test = {len(test_df)}")
print(f"  + Phân bố nhãn Train: {train_df['label_id'].value_counts().to_dict()}")
print(f"  + Phân bố nhãn Test: {test_df['label_id'].value_counts().to_dict()}")

X_train_raw = train_df['free_text'].astype(str).tolist()
y_train = train_df['label_id'].astype(int).tolist()

X_test_raw = test_df['free_text'].astype(str).tolist()
y_test = test_df['label_id'].astype(int).tolist()

# 2. Trích xuất đặc trưng TF-IDF
print("\n[2] Trích xuất đặc trưng văn bản bằng TF-IDF Vectorizer...")
tfidf = TfidfVectorizer(
    ngram_range=(1, 2),       # Unigram và Bigram
    max_features=10000,       # 10.000 đặc trưng từ vựng phổ biến nhất
    sublinear_tf=True,        # Áp dụng hàm log(tf) giảm độ áp đảo của từ lặp
    min_df=2                  # Bỏ từ hiếm xuất hiện dưới 2 lần
)

start_tfidf = time.time()
X_train = tfidf.fit_transform(X_train_raw)
X_test = tfidf.transform(X_test_raw)
tfidf_time = time.time() - start_tfidf
print(f"  + Hoàn thành trích xuất ma trận đặc trưng trong {tfidf_time:.2f}s")
print(f"  + Kích thước ma trận Train: {X_train.shape}, Test: {X_test.shape}")

# 3. Định nghĩa các mô hình Baseline
models = {
    'TF-IDF + Logistic Regression': LogisticRegression(
        C=1.0, 
        max_iter=1000, 
        random_state=SEED, 
        class_weight='balanced'  # Trọng số cân bằng nhãn
    ),
    'TF-IDF + Linear SVM': LinearSVC(
        C=1.0, 
        max_iter=2000, 
        random_state=SEED, 
        class_weight='balanced'
    ),
    'TF-IDF + Naive Bayes (ComplementNB)': ComplementNB(
        alpha=0.5,
        norm=True
    )
}

results = {}

print("\n[3] Bắt đầu huấn luyện và đánh giá từng mô hình Baseline:")
for name, clf in models.items():
    print(f"\n--- Đang chạy: {name} ---")
    start_t = time.time()
    clf.fit(X_train, y_train)
    train_time = time.time() - start_t
    
    start_eval = time.time()
    y_pred = clf.predict(X_test)
    eval_time = time.time() - start_eval
    
    acc = accuracy_score(y_test, y_pred)
    p_macro = precision_score(y_test, y_pred, average='macro', zero_division=0)
    r_macro = recall_score(y_test, y_pred, average='macro', zero_division=0)
    f1_mac = f1_score(y_test, y_pred, average='macro', zero_division=0)
    f1_wei = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    # F1 từng lớp
    f1_per_class = f1_score(y_test, y_pred, average=None, zero_division=0)
    r_per_class = recall_score(y_test, y_pred, average=None, zero_division=0)
    p_per_class = precision_score(y_test, y_pred, average=None, zero_division=0)
    
    cm = confusion_matrix(y_test, y_pred).tolist()
    report_str = classification_report(y_test, y_pred, target_names=['CLEAN', 'OFFENSIVE', 'HATE'], digits=4)
    
    res = {
        'model_name': name,
        'accuracy': float(acc),
        'precision_macro': float(p_macro),
        'recall_macro': float(r_macro),
        'f1_macro': float(f1_mac),
        'f1_weighted': float(f1_wei),
        'f1_clean': float(f1_per_class[0]),
        'f1_offensive': float(f1_per_class[1]),
        'f1_hate': float(f1_per_class[2]),
        'recall_clean': float(r_per_class[0]),
        'recall_offensive': float(r_per_class[1]),
        'recall_hate': float(r_per_class[2]),
        'precision_clean': float(p_per_class[0]),
        'precision_offensive': float(p_per_class[1]),
        'precision_hate': float(p_per_class[2]),
        'training_time_seconds': float(train_time),
        'eval_time_seconds': float(eval_time),
        'confusion_matrix': cm,
        'classification_report': report_str
    }
    results[name] = res
    
    print(f"  + Độ chính xác (Accuracy): {acc*100:.2f}%")
    print(f"  + Macro F1: {f1_mac*100:.2f}% | Weighted F1: {f1_wei*100:.2f}%")
    print(f"  + F1 từng lớp: CLEAN = {f1_per_class[0]*100:.2f}%, OFFENSIVE = {f1_per_class[1]*100:.2f}%, HATE = {f1_per_class[2]*100:.2f}%")
    print(f"  + Thời gian huấn luyện: {train_time:.2f}s | Thời gian suy luận 6.680 mẫu: {eval_time:.2f}s")
    print(f"  + Ma trận nhầm lẫn:\n{np.array(cm)}")

# 4. Lưu ra file JSON
with open(RESULTS_PATH, 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(f"\n[4] Đã lưu kết quả thực nghiệm chi tiết vào: {RESULTS_PATH}")

# 5. So sánh tóm tắt với PhoBERT
print("\n" + "=" * 75)
print("  BẢNG SO SÁNH HIỆU NĂNG TỔNG QUAN GIỮA BASELINE VÀ PHOBERT (TẬP TEST 6.680 MẪU)")
print("=" * 75)
print(f"{'Mô hình':<35} | {'Accuracy':<10} | {'Macro F1':<10} | {'Weighted F1':<12} | {'F1 (HATE)':<10}")
print("-" * 85)

for name, r in results.items():
    print(f"{name:<35} | {r['accuracy']*100:>8.2f}% | {r['f1_macro']*100:>8.2f}% | {r['f1_weighted']*100:>10.2f}% | {r['f1_hate']*100:>8.2f}%")

print("-" * 85)
print(f"{'PhoBERT (Gốc - VinAI)':<35} | {'88.11%':>9} | {'66.66%':>9} | {'87.63%':>11} | {'62.65%':>9}")
print(f"{'PhoBERT (Cải tiến - Đề tài)':<35} | {'87.25%':>9} | {'69.13%':>9} | {'88.38%':>11} | {'65.10%':>9}")
print("=" * 85)
