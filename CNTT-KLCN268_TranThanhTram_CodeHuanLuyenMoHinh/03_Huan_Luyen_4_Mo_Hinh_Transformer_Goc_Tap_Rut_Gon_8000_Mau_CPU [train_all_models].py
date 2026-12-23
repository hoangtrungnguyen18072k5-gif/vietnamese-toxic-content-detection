"""
train_all_models.py
Huấn luyện 4 mô hình Transformer trên dataset ViHSD và so sánh kết quả.
Sau đó áp dụng Focal Loss cho mô hình tốt nhất.
Đã tối ưu cho CPU: subsample, giảm epochs, flush output.
"""

import sys
import io
import os
import json
import time
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

# Fix encoding for Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')
warnings.filterwarnings('ignore')

# Override print to always flush
import builtins
_original_print = builtins.print
def print(*args, **kwargs):
    kwargs.setdefault('flush', True)
    _original_print(*args, **kwargs)
builtins.print = print

from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)

# ============================================================
# CONFIG
# ============================================================
MAX_LENGTH = 128
BATCH_SIZE = 32
EPOCHS = 2
LEARNING_RATE = 2e-5
WARMUP_RATIO = 0.1
SEED = 42
NUM_LABELS = 3
LABEL_NAMES = ['CLEAN', 'OFFENSIVE', 'HATE']
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
TRAIN_SUBSAMPLE = 8000  # Subsample for CPU training speed

# Label mapping: 0=CLEAN, 1=OFFENSIVE, 2=HATE
LABEL_MAP = {0: 'CLEAN', 1: 'OFFENSIVE', 2: 'HATE'}

RESULTS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model_results.json')

MODELS = {
    'mBERT': 'bert-base-multilingual-cased',
    'XLM-R': 'xlm-roberta-base',
    'PhoBERT': 'vinai/phobert-base-v2',
}

# viBERT fallback options
VIBERT_OPTIONS = [
    ('FPTAI/vibert-base-cased', 'viBERT'),
    ('uitnlp/visobert', 'viSOBERT (thay thế viBERT)'),
]

torch.manual_seed(SEED)
np.random.seed(SEED)


# ============================================================
# DATASET
# ============================================================
class ViHSDDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=MAX_LENGTH):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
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
# FOCAL LOSS
# ============================================================
class FocalLoss(nn.Module):
    """
    Focal Loss (Lin et al., 2017) - giảm trọng số cho các mẫu dễ phân loại,
    tập trung vào các mẫu khó, đặc biệt hữu ích cho dữ liệu mất cân bằng.
    """
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha  # class weights tensor
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(
            inputs, targets, weight=self.alpha, reduction='none'
        )
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


# ============================================================
# TRAINING FUNCTIONS
# ============================================================
def load_data(csv_path='dataset/vihsd_train.csv'):
    """Load and split ViHSD dataset with automatic path resolution."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(script_dir, 'dataset', 'vihsd_train.csv'),
        os.path.join(script_dir, 'vihsd_train.csv'),
        os.path.join(script_dir, csv_path),
        csv_path,
        'dataset/vihsd_train.csv',
        'vihsd_train.csv',
        os.path.join(script_dir, '..', '02_Du_Lieu_Nghien_Cuu', 'vihsd_train.csv'),
        r'd:\KhoaLuanCuNhan\02_Du_Lieu_Nghien_Cuu\vihsd_train.csv',
    ]
    actual_path = None
    for c in candidates:
        if os.path.exists(c):
            actual_path = os.path.abspath(c)
            break
    if actual_path is None:
        raise FileNotFoundError(f"Không tìm thấy file dataset vihsd_train.csv! Vui lòng kiểm tra thư mục dataset.")
    print(f"[INFO] Đang tải dữ liệu từ {actual_path}...")
    df = pd.read_csv(actual_path)

    # Drop NaN
    df = df.dropna(subset=['free_text', 'label_id'])

    # Split by type column
    train_df = df[df['type'] == 'train'].reset_index(drop=True)
    dev_df = df[df['type'] == 'dev'].reset_index(drop=True)
    test_df = df[df['type'] == 'test'].reset_index(drop=True)

    # Subsample training data for CPU speed (stratified)
    if TRAIN_SUBSAMPLE and len(train_df) > TRAIN_SUBSAMPLE:
        print(f"[INFO] Subsample training data: {len(train_df)} -> {TRAIN_SUBSAMPLE}")
        train_df = train_df.groupby('label_id', group_keys=False).apply(
            lambda x: x.sample(n=min(len(x), int(TRAIN_SUBSAMPLE * len(x) / len(train_df))),
                               random_state=SEED)
        ).reset_index(drop=True)
        print(f"  Train (subsampled): {len(train_df)}")

    print(f"  Train: {len(train_df)}, Dev: {len(dev_df)}, Test: {len(test_df)}")
    print(f"  Phân bố nhãn (Train): {train_df['label_id'].value_counts().to_dict()}")

    return train_df, dev_df, test_df


def compute_class_weights(labels):
    """Compute class weights for imbalanced dataset."""
    from sklearn.utils.class_weight import compute_class_weight
    classes = np.array(sorted(set(labels)))
    weights = compute_class_weight('balanced', classes=classes, y=np.array(labels))
    return torch.tensor(weights, dtype=torch.float32).to(DEVICE)


def train_epoch(model, dataloader, optimizer, scheduler, loss_fn=None):
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []

    for batch_idx, batch in enumerate(dataloader):
        input_ids = batch['input_ids'].to(DEVICE)
        attention_mask = batch['attention_mask'].to(DEVICE)
        labels = batch['labels'].to(DEVICE)

        optimizer.zero_grad()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits

        if loss_fn is not None:
            loss = loss_fn(logits, labels)
        else:
            loss = nn.functional.cross_entropy(logits, labels)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        preds = torch.argmax(logits, dim=-1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

        if (batch_idx + 1) % 50 == 0:
            print(f"    Batch {batch_idx+1}/{len(dataloader)}, Loss: {loss.item():.4f}")

    avg_loss = total_loss / len(dataloader)
    acc = accuracy_score(all_labels, all_preds)
    return avg_loss, acc


def evaluate(model, dataloader, loss_fn=None):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            labels = batch['labels'].to(DEVICE)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits

            if loss_fn is not None:
                loss = loss_fn(logits, labels)
            else:
                loss = nn.functional.cross_entropy(logits, labels)

            total_loss += loss.item()
            preds = torch.argmax(logits, dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(dataloader)
    return avg_loss, np.array(all_preds), np.array(all_labels)


def compute_metrics(preds, labels):
    """Compute all evaluation metrics."""
    metrics = {
        'accuracy': accuracy_score(labels, preds),
        'precision_macro': precision_score(labels, preds, average='macro', zero_division=0),
        'recall_macro': recall_score(labels, preds, average='macro', zero_division=0),
        'f1_macro': f1_score(labels, preds, average='macro', zero_division=0),
        'f1_weighted': f1_score(labels, preds, average='weighted', zero_division=0),
        'confusion_matrix': confusion_matrix(labels, preds).tolist(),
        'classification_report': classification_report(
            labels, preds, target_names=LABEL_NAMES, zero_division=0
        )
    }
    return metrics


def train_model(model_name, model_id, train_df, dev_df, test_df,
                use_focal_loss=False, class_weights=None):
    """Train a single model and return results."""
    print(f"\n{'='*70}")
    print(f"  HUẤN LUYỆN: {model_name} ({model_id})")
    print(f"  Focal Loss: {'CÓ' if use_focal_loss else 'KHÔNG'}")
    print(f"{'='*70}")

    # Load tokenizer and model
    print(f"[INFO] Đang tải tokenizer & model từ HuggingFace...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_id, num_labels=NUM_LABELS
        ).to(DEVICE)
    except Exception as e:
        print(f"[ERROR] Không thể tải {model_id}: {e}")
        return None

    # Create datasets
    train_dataset = ViHSDDataset(
        train_df['free_text'].tolist(),
        train_df['label_id'].tolist(),
        tokenizer
    )
    dev_dataset = ViHSDDataset(
        dev_df['free_text'].tolist(),
        dev_df['label_id'].tolist(),
        tokenizer
    )
    test_dataset = ViHSDDataset(
        test_df['free_text'].tolist(),
        test_df['label_id'].tolist(),
        tokenizer
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    dev_loader = DataLoader(dev_dataset, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

    # Loss function
    loss_fn = None
    if use_focal_loss and class_weights is not None:
        loss_fn = FocalLoss(alpha=class_weights, gamma=2.0)
        print(f"[INFO] Sử dụng Focal Loss với gamma=2.0, class_weights={class_weights.cpu().numpy()}")
    elif class_weights is not None:
        loss_fn = nn.CrossEntropyLoss(weight=class_weights)
        print(f"[INFO] Sử dụng CrossEntropy với class_weights")

    # Optimizer & Scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    total_steps = len(train_loader) * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    # Training loop
    start_time = time.time()
    best_dev_f1 = 0
    best_model_state = None

    for epoch in range(EPOCHS):
        print(f"\n  --- Epoch {epoch+1}/{EPOCHS} ---")

        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, scheduler, loss_fn
        )
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")

        dev_loss, dev_preds, dev_labels = evaluate(model, dev_loader, loss_fn)
        dev_metrics = compute_metrics(dev_preds, dev_labels)
        print(f"  Dev Loss: {dev_loss:.4f}, Dev Acc: {dev_metrics['accuracy']:.4f}, "
              f"Dev F1-macro: {dev_metrics['f1_macro']:.4f}")

        if dev_metrics['f1_macro'] > best_dev_f1:
            best_dev_f1 = dev_metrics['f1_macro']
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            print(f"  >> Lưu model tốt nhất (F1-macro: {best_dev_f1:.4f})")

    training_time = time.time() - start_time

    # Load best model and evaluate on test set
    if best_model_state:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_model_state.items()})

    print(f"\n  [INFO] Đánh giá trên tập Test...")
    test_loss, test_preds, test_labels = evaluate(model, test_loader, loss_fn)
    test_metrics = compute_metrics(test_preds, test_labels)

    print(f"\n  ===== KẾT QUẢ TRÊN TẬP TEST =====")
    print(f"  Accuracy:  {test_metrics['accuracy']:.4f}")
    print(f"  Precision: {test_metrics['precision_macro']:.4f}")
    print(f"  Recall:    {test_metrics['recall_macro']:.4f}")
    print(f"  F1-macro:  {test_metrics['f1_macro']:.4f}")
    print(f"  F1-weighted: {test_metrics['f1_weighted']:.4f}")
    print(f"  Thời gian: {training_time:.1f}s ({training_time/60:.1f} phút)")
    print(f"\n  Classification Report:\n{test_metrics['classification_report']}")

    result = {
        'model_name': model_name,
        'model_id': model_id,
        'use_focal_loss': use_focal_loss,
        'accuracy': test_metrics['accuracy'],
        'precision_macro': test_metrics['precision_macro'],
        'recall_macro': test_metrics['recall_macro'],
        'f1_macro': test_metrics['f1_macro'],
        'f1_weighted': test_metrics['f1_weighted'],
        'confusion_matrix': test_metrics['confusion_matrix'],
        'classification_report': test_metrics['classification_report'],
        'training_time_seconds': training_time,
        'best_dev_f1': best_dev_f1,
        'epochs': EPOCHS,
        'batch_size': BATCH_SIZE,
        'max_length': MAX_LENGTH,
        'learning_rate': LEARNING_RATE,
    }

    # Clean up memory
    del model, tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    import gc
    gc.collect()

    return result


# ============================================================
# MAIN
# ============================================================
def main():
    print("=" * 70)
    print("  HUẤN LUYỆN VÀ SO SÁNH CÁC MÔ HÌNH TRANSFORMER TRÊN ViHSD")
    print(f"  Device: {DEVICE}")
    print(f"  Config: epochs={EPOCHS}, batch={BATCH_SIZE}, lr={LEARNING_RATE}, max_len={MAX_LENGTH}")
    print("=" * 70)

    # Load data
    train_df, dev_df, test_df = load_data()

    # Compute class weights
    class_weights = compute_class_weights(train_df['label_id'].tolist())
    print(f"\n[INFO] Class weights (balanced): {class_weights.cpu().numpy()}")

    # Try to find a working viBERT model
    vibert_model_id = None
    vibert_model_name = None
    for model_id, model_name in VIBERT_OPTIONS:
        try:
            print(f"\n[INFO] Thử tải {model_name} ({model_id})...")
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            del tokenizer
            vibert_model_id = model_id
            vibert_model_name = model_name
            print(f"[INFO] OK! Sẽ dùng {model_name}")
            break
        except Exception as e:
            print(f"[WARN] Không tải được {model_id}: {e}")

    if vibert_model_id:
        MODELS[vibert_model_name] = vibert_model_id

    all_results = []

    # ---- PHASE 1: Train all baseline models ----
    print("\n\n" + "=" * 70)
    print("  PHASE 1: HUẤN LUYỆN CÁC MÔ HÌNH BASELINE (CrossEntropy)")
    print("=" * 70)

    for model_name, model_id in MODELS.items():
        result = train_model(model_name, model_id, train_df, dev_df, test_df)
        if result:
            all_results.append(result)
            # Save intermediate results
            with open(RESULTS_FILE, 'w', encoding='utf-8') as f:
                json.dump(all_results, f, ensure_ascii=False, indent=2)

    # ---- Find best model ----
    if not all_results:
        print("[ERROR] Không có mô hình nào huấn luyện thành công!")
        return

    best_result = max(all_results, key=lambda x: x['f1_macro'])
    best_model_name = best_result['model_name']
    best_model_id = best_result['model_id']

    print(f"\n\n{'='*70}")
    print(f"  KẾT QUẢ PHASE 1 - MÔ HÌNH TỐT NHẤT: {best_model_name}")
    print(f"  F1-macro: {best_result['f1_macro']:.4f}")
    print(f"{'='*70}")

    # ---- PHASE 2: Apply Focal Loss to best model ----
    print(f"\n\n{'='*70}")
    print(f"  PHASE 2: ÁP DỤNG FOCAL LOSS CHO {best_model_name}")
    print(f"{'='*70}")

    focal_result = train_model(
        f"{best_model_name} + Focal Loss",
        best_model_id,
        train_df, dev_df, test_df,
        use_focal_loss=True,
        class_weights=class_weights
    )

    if focal_result:
        all_results.append(focal_result)

    # ---- Save all results ----
    with open(RESULTS_FILE, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    # ---- Print comparison table ----
    print(f"\n\n{'='*70}")
    print("  BẢNG SO SÁNH TỔNG HỢP")
    print(f"{'='*70}")
    header = f"{'Mô hình':<35} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1-macro':>10} {'F1-wt':>10} {'Time(s)':>10}"
    print(header)
    print("-" * 95)
    for r in all_results:
        line = (f"{r['model_name']:<35} {r['accuracy']:>10.4f} {r['precision_macro']:>10.4f} "
                f"{r['recall_macro']:>10.4f} {r['f1_macro']:>10.4f} {r['f1_weighted']:>10.4f} "
                f"{r['training_time_seconds']:>10.1f}")
        print(line)

    # ---- Conclusion ----
    print(f"\n\n{'='*70}")
    print("  KẾT LUẬN")
    print(f"{'='*70}")

    if focal_result:
        improvement = focal_result['f1_macro'] - best_result['f1_macro']
        print(f"  Mô hình tốt nhất (baseline): {best_model_name}")
        print(f"    F1-macro: {best_result['f1_macro']:.4f}")
        print(f"  Sau khi áp dụng Focal Loss:")
        print(f"    F1-macro: {focal_result['f1_macro']:.4f}")
        print(f"    Cải thiện: {improvement:+.4f} ({improvement/best_result['f1_macro']*100:+.2f}%)")

        if improvement > 0.005:
            print(f"\n  >> Focal Loss CÓ hiệu quả đáng kể (+{improvement:.4f} F1)")
            focal_result['is_effective'] = True
        else:
            print(f"\n  >> Focal Loss KHÔNG có cải thiện đáng kể ({improvement:+.4f} F1)")
            focal_result['is_effective'] = False

        # Re-save with conclusion
        with open(RESULTS_FILE, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)

    print(f"\n[INFO] Kết quả đã được lưu vào {RESULTS_FILE}")
    print("[DONE] Hoàn tất huấn luyện tất cả mô hình!")


if __name__ == '__main__':
    main()
