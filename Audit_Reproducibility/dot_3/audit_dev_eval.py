# -*- coding: utf-8 -*-
import os, re, json, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
from pyvi import ViTokenizer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

BASE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DEMO_DIR = os.path.join(BASE, "Nop_Code_Web_Demo")
DATA_DIR = os.path.join(BASE, "CNTT-KLCN268_TranThanhTram_TongHopDuLieu")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dev_overfit_audit.json")

torch.set_num_threads(4)
DEVICE = torch.device("cpu")

class VietnameseSocialNormalizer:
    def __init__(self, csv_path):
        self.slang_dict = {}
        df_t = pd.read_csv(csv_path, encoding="utf-8-sig")
        for _, r in df_t.iterrows():
            k = str(r["teencode"]).strip().lower()
            v = str(r["replacement"]).strip().lower()
            if k and v and k != "nan" and v != "nan":
                self.slang_dict[k] = v

    def normalize(self, text: str) -> str:
        if not isinstance(text, str) or not text:
            return ""
        t = text.lower().strip()
        t = re.sub(r"https?://\S+|www\.\S+", " ", t)
        t = re.sub(r"(\b\w)\.([\w\.]+)", r"\1\2", t)
        t = re.sub(r"(\b\w)_([\w_]+)", r"\1\2", t)
        t = re.sub(r"(\b\w)\*+([\w\*]+)", r"\1\2", t)
        t = re.sub(r"([a-zà-ỹ])\1{2,}", r"\1", t)
        for k, v in self.slang_dict.items():
            if " " in k and k in t:
                t = re.sub(rf"\b{re.escape(k)}\b", v, t)
        words = [self.slang_dict.get(w, w) for w in t.split()]
        return re.sub(r"\s+", " ", " ".join(words)).strip()

class EnhancedTransformerClassifier(nn.Module):
    def __init__(self, model_id="vinai/phobert-base-v2", num_labels=3, dropout_rate=0.3):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_id, local_files_only=True)
        hidden_size = self.encoder.config.hidden_size
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Dropout(0.2),
            nn.Linear(256, num_labels),
        )
    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return self.classifier(out.last_hidden_state[:, 0, :])

def metrics(y_true, y_pred):
    return {
        "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)) * 100, 2),
        "macro_p": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)) * 100, 2),
        "macro_r": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)) * 100, 2),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)) * 100, 2),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)) * 100, 2),
        "f1_per_class": [round(float(x) * 100, 2) for x in f1_score(y_true, y_pred, average=None, labels=[0,1,2], zero_division=0)],
        "r_per_class": [round(float(x) * 100, 2) for x in recall_score(y_true, y_pred, average=None, labels=[0,1,2], zero_division=0)],
    }

def infer_dynamic(model, texts, tokenizer, bs=64):
    model.eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    preds = np.zeros(len(texts), dtype=np.int64)
    with torch.no_grad():
        for i in range(0, len(order), bs):
            idxs = order[i:i+bs]
            batch_txt = [texts[j] for j in idxs]
            enc = tokenizer(batch_txt, truncation=True, padding=True, max_length=128, return_tensors="pt")
            logits = model(enc["input_ids"].to(DEVICE), enc["attention_mask"].to(DEVICE))
            p = logits.argmax(dim=-1).cpu().numpy()
            for j, val in zip(idxs, p):
                preds[j] = val
    return preds

t0 = time.time()
df = pd.read_csv(os.path.join(DATA_DIR, "01_Bo_Du_Lieu_Goc_ViHSD_33400_Mau_Binh_Luan [vihsd_train].csv"))
df = df.dropna(subset=["free_text"]).copy()
df["norm_raw"] = df["free_text"].astype(str).str.strip().str.lower()

tr = df[df["type"] == "train"]
dv = df[df["type"] == "dev"].reset_index(drop=True)
te = df[df["type"] == "test"].reset_index(drop=True)

s_tr = set(tr["norm_raw"])
s_dv = set(dv["norm_raw"])
mask_te_no_tr = ~te["norm_raw"].isin(s_tr)
mask_te_no_tr_dv = ~te["norm_raw"].isin(s_tr | s_dv)
mask_dv_no_tr = ~dv["norm_raw"].isin(s_tr)

norm = VietnameseSocialNormalizer(os.path.join(DEMO_DIR, "teencode_dictionary_v2.csv"))
tokenizer = AutoTokenizer.from_pretrained("vinai/phobert-base-v2", local_files_only=True)

dv_texts = [ViTokenizer.tokenize(norm.normalize(s)) for s in dv["free_text"].tolist()]
te_texts = [ViTokenizer.tokenize(norm.normalize(s)) for s in te["free_text"].tolist()]
print(f"Preprocessed in {time.time()-t0:.1f}s", flush=True)

y_dv = dv["label_id"].values
y_te = te["label_id"].values

res = {
    "counts": {
        "dev_total": int(len(dv)),
        "dev_no_train_overlap": int(mask_dv_no_tr.sum()),
        "test_total": int(len(te)),
        "test_no_train": int(mask_te_no_tr.sum()),
        "test_no_train_dev": int(mask_te_no_tr_dv.sum()),
    }
}

for tag, fn in [("v3", "best_phobert_ct1_ct2_ct3.pt"), ("v4", "best_phobert_ct1_ct2_ct3_ct4.pt")]:
    t1 = time.time()
    m = EnhancedTransformerClassifier().to(DEVICE)
    sd = torch.load(os.path.join(DEMO_DIR, fn), map_location="cpu", weights_only=True)
    m.load_state_dict(sd)
    p_dv = infer_dynamic(m, dv_texts, tokenizer)
    print(f"{tag} dev done in {time.time()-t1:.1f}s", flush=True)
    p_te = infer_dynamic(m, te_texts, tokenizer)
    print(f"{tag} test done in {time.time()-t1:.1f}s", flush=True)
    res[tag] = {
        "dev_full": metrics(y_dv, p_dv),
        "dev_dedup_no_train": metrics(y_dv[mask_dv_no_tr], p_dv[mask_dv_no_tr]),
        "test_full": metrics(y_te, p_te),
        "test_dedup_no_train": metrics(y_te[mask_te_no_tr], p_te[mask_te_no_tr]),
        "test_dedup_no_train_dev": metrics(y_te[mask_te_no_tr_dv], p_te[mask_te_no_tr_dv]),
    }
    del m

res["elapsed_sec"] = round(time.time() - t0, 1)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(res, f, indent=2, ensure_ascii=False)
print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)
