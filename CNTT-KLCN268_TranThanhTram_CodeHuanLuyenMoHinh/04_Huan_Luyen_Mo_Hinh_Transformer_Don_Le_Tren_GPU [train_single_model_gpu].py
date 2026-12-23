# -*- coding: utf-8 -*-
"""
train_single_model_gpu.py
Kịch bản huấn luyện đơn mô hình tối ưu cho GPU cục bộ (NVIDIA GeForce RTX 3050 4GB VRAM)
Hỗ trợ tự động fallback về CPU nếu chưa cài PyTorch CUDA.
"""

import os
import sys
import argparse
import time
import json
import re
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from pyvi import ViTokenizer

sys.stdout.reconfigure(encoding='utf-8')

TEENCODE_DICT = {
    'đ_é_o': 'đéo', 'đ.é.o': 'đéo', 'đ*o': 'đéo', 'dcm': 'địt con mẹ', 'dmm': 'địt mẹ mày',
    'vcl': 'vãi cả lồn', 'vcllll': 'vãi cả lồn', 'vl': 'vãi lồn', 'dm': 'địt mẹ',
    'đm': 'địt mẹ', 'đmm': 'địt mẹ mày', 'clmm': 'con lồn mẹ mày', 'clgt': 'cái lồn gì thế',
    'cc': 'cục cứt', 'đcmm': 'địt con mẹ mày', 'bitch': 'đĩ', 'fuck': 'địt',
    'loz': 'lồn', 'l0z': 'lồn', 'parky': 'bắc kỳ', 'pake': 'bắc kỳ', 'namky': 'nam kỳ',
    '3que': 'ba que', '3 que': 'ba que', 'đu càng': 'ba que', 'cali': 'ba que',
    'ko': 'không', 'k': 'không', 'dc': 'được', 'đc': 'được', 'bt': 'bình thường'
}

def normalize_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower().strip()
    text = re.sub(r'([a-zà-ỹ])\1{2,}', r'\1', text)
    text = re.sub(r'(\b[a-z])\s*[._*]\s*([a-z])\b', r'\1\2', text)
    for k, v in TEENCODE_DICT.items():
        text = re.sub(r'\b' + re.escape(k) + r'\b', v, text)
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = re.sub(r'[^\w\sà-ỹ]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

class ViHSDDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            str(self.texts[idx]),
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        item = {k: v.squeeze(0) for k, v in encoding.items()}
        if self.labels is not None:
            item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

class PhoBERTImproved(nn.Module):
    def __init__(self, model_id='vinai/phobert-base-v2', num_labels=3):
        super(PhoBERTImproved, self).__init__()
        self.phobert = AutoModel.from_pretrained(model_id)
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(768, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Dropout(0.2),
            nn.Linear(256, num_labels)
        )

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        kwargs = {'input_ids': input_ids, 'attention_mask': attention_mask}
        if token_type_ids is not None:
            kwargs['token_type_ids'] = token_type_ids
        outputs = self.phobert(**kwargs)
        cls_rep = outputs[0][:, 0, :]
        return self.classifier(cls_rep)

def main():
    parser = argparse.ArgumentParser(description="Huấn luyện đơn mô hình Transformer ViHSD (GPU/CPU)")
    parser.add_argument('--model', type=str, default='phobert-improved',
                        choices=['phobert-improved', 'phobert-baseline', 'xlm-r', 'vibert', 'mbert'],
                        help="Tên mô hình cần huấn luyện")
    parser.add_argument('--epochs', type=int, default=3, help="Số epoch (khuyến nghị: 3)")
    parser.add_argument('--batch_size', type=int, default=16, help="Batch size (RTX 3050 4GB khuyên dùng: 16)")
    parser.add_argument('--full_data', action='store_true', help="Train toàn bộ 24.048 mẫu thay vì 8.000 mẫu")
    parser.add_argument('--lr', type=float, default=2e-5, help="Learning rate (default: 2e-5)")
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("==================================================")
    print(f"THIẾT BỊ HUẤN LUYỆN: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
    else:
        print("Đang chạy trên CPU (chưa kích hoạt PyTorch CUDA).")
    print(f"MÔ HÌNH: {args.model} | EPOCHS: {args.epochs} | BATCH SIZE: {args.batch_size}")
    print("==================================================")

    # Tìm dataset
    candidates = [
        os.path.join(os.path.dirname(__file__), 'dataset', 'vihsd_train.csv'),
        os.path.join(os.path.dirname(__file__), '..', '02_Du_Lieu_Nghien_Cuu', 'vihsd_train.csv'),
        'vihsd_train.csv'
    ]
    csv_path = None
    for c in candidates:
        if os.path.exists(c):
            csv_path = os.path.abspath(c)
            break
    if not csv_path:
        print("LỖI: Không tìm thấy file vihsd_train.csv!")
        sys.exit(1)

    df = pd.read_csv(csv_path)
    train_df = df[df['type'] == 'train'].reset_index(drop=True)
    dev_df = df[df['type'] == 'dev'].reset_index(drop=True)
    test_df = df[df['type'] == 'test'].reset_index(drop=True)

    if not args.full_data and len(train_df) > 8000:
        train_df = train_df.groupby('label_id', group_keys=False).apply(
            lambda x: x.sample(n=int(8000 * len(x)/len(train_df)), random_state=42)
        ).reset_index(drop=True)

    print(f"Mẫu Train: {len(train_df)} | Dev: {len(dev_df)} | Test: {len(test_df)}")

    model_map = {
        'phobert-improved': ('vinai/phobert-base-v2', True),
        'phobert-baseline': ('vinai/phobert-base-v2', True),
        'xlm-r': ('xlm-roberta-base', False),
        'vibert': ('FPTAI/vibert-base-cased', True),
        'mbert': ('bert-base-multilingual-cased', False)
    }
    model_id, use_seg = model_map[args.model]
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    print("Chuẩn hóa dữ liệu...")
    def prep(texts):
        res = []
        for t in texts:
            c = normalize_text(t)
            if use_seg:
                c = ViTokenizer.tokenize(c)
            res.append(c)
        return res

    train_texts = prep(train_df['free_text'])
    dev_texts = prep(dev_df['free_text'])
    test_texts = prep(test_df['free_text'])

    train_ds = ViHSDDataset(train_texts, train_df['label_id'].values, tokenizer)
    dev_ds = ViHSDDataset(dev_texts, dev_df['label_id'].values, tokenizer)
    test_ds = ViHSDDataset(test_texts, test_df['label_id'].values, tokenizer)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    dev_loader = DataLoader(dev_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    if args.model == 'phobert-improved':
        model = PhoBERTImproved(model_id, num_labels=3)
        counts = np.bincount(train_df['label_id'].values, minlength=3)
        raw_w = np.sqrt(len(train_df) / (3 * counts.astype(float)))
        w = torch.tensor(raw_w / raw_w[0], dtype=torch.float32).to(device)
        criterion = nn.CrossEntropyLoss(weight=w)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=3)
        criterion = nn.CrossEntropyLoss()

    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(total_steps * 0.1), num_training_steps=total_steps)
    use_amp = (device.type == 'cuda')
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_dev_f1 = 0.0
    start_time = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0
        ep_t0 = time.time()
        for step, batch in enumerate(train_loader):
            optimizer.zero_grad()
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            with torch.cuda.amp.autocast(enabled=use_amp):
                if args.model == 'phobert-improved':
                    logits = model(input_ids=input_ids, attention_mask=attention_mask)
                else:
                    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = criterion(logits, labels)

            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        # Dev eval
        model.eval()
        dev_preds, dev_targets = [], []
        with torch.no_grad():
            for batch in dev_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                with torch.cuda.amp.autocast(enabled=use_amp):
                    if args.model == 'phobert-improved':
                        logits = model(input_ids=input_ids, attention_mask=attention_mask)
                    else:
                        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                preds = torch.argmax(logits, dim=1).cpu().numpy()
                dev_preds.extend(preds)
                dev_targets.extend(labels.cpu().numpy())

        dev_f1 = f1_score(dev_targets, dev_preds, average='macro')
        dev_acc = accuracy_score(dev_targets, dev_preds)
        print(f"Epoch [{epoch}/{args.epochs}] ({time.time()-ep_t0:.1f}s) | Train Loss: {total_loss/len(train_loader):.4f} | Dev Acc: {dev_acc*100:.2f}% | Dev Macro F1: {dev_f1*100:.2f}%")

        if dev_f1 > best_dev_f1:
            best_dev_f1 = dev_f1
            torch.save(model.state_dict(), f'best_{args.model}.pt')

    print(f"Huấn luyện xong trong: {(time.time()-start_time)/60:.2f} phút.")

if __name__ == '__main__':
    main()
