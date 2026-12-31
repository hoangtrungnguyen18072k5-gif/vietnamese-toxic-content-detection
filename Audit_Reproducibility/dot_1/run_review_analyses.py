# -*- coding: utf-8 -*-
"""
Chạy các phân tích thực nghiệm giải quyết góp ý trong Trâm-Review.docx (không cần GPU):
- B1: Xác minh chính xác công thức giải tích của PyTorch CrossEntropyLoss(weight, label_smoothing)
- B2: Thống kê sâu CT1 (1.533 quy tắc, 21 danh mục) trên ViHSD Train & Test
- 2.1 & 2.3 & Table 8: Trích xuất đầy đủ thông số 52 ablation & per-class P/R/F1
- 2.4: Benchmark latency thực tế trên CPU Apple M2 (batch_size=1 vs batch_size=32, warm-up, breakdown)
"""
import os, re, json, time, platform, subprocess
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
from pyvi import ViTokenizer

BASE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DATA_DIR = os.path.join(BASE, "CNTT-KLCN268_TranThanhTram_TongHopDuLieu")
WEB_DIR = os.path.join(BASE, "Nop_Code_Web_Demo")
OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "review_analyses.json")

results = {}

# =====================================================================
# 1. B1: Verify exact PyTorch CrossEntropyLoss(weight, label_smoothing)
# =====================================================================
torch.manual_seed(0)
B, C = 8, 3
logits = torch.randn(B, C)
targets = torch.tensor([0, 0, 1, 2, 0, 1, 0, 2], dtype=torch.long)
weights = torch.tensor([1.0, 3.57, 2.87], dtype=torch.float32)
eps = 0.1

pt_loss = nn.CrossEntropyLoss(weight=weights, label_smoothing=eps, reduction="mean")(logits, targets).item()

# Check exact mathematical formula implemented by PyTorch C++ (loss_nll + smooth_loss):
# In PyTorch (see aten/src/ATen/native/LossNLL.cpp & cross_entropy_loss):
#   log_p = log_softmax(logits, dim=-1)
#   nll_i = -w_{y_i} * log_p[i, y_i]
#   smooth_i = -(1/C) * sum_c w_c * log_p[i, c]
#   loss_unnorm_i = (1 - eps) * nll_i + eps * smooth_i   <-- Note: let's check both weighted-mean and batch-mean!
log_p = F.log_softmax(logits, dim=-1)
y_onehot = F.one_hot(targets, num_classes=C).float()
y_smooth = (1.0 - eps) * y_onehot + (eps / C)

# Formula A: (1/B) * sum_i [ -sum_c w_c * y_smooth[i, c] * log_p[i, c] ]
fA = (-(y_smooth * weights.unsqueeze(0) * log_p).sum(dim=-1)).mean().item()
# Formula B: (1 / sum_i w_{y_i}) * sum_i [ -sum_c w_c * y_smooth[i, c] * log_p[i, c] ]
fB = ((-(y_smooth * weights.unsqueeze(0) * log_p).sum(dim=-1)).sum() / weights[targets].sum()).item()
# Formula C: PyTorch exact:
#   nll = sum_i (-w_{y_i} * log_p[i, y_i]) / sum_i w_{y_i}
#   smooth = (1/B) * sum_i (-(1/C) * sum_c w_c * log_p[i, c]) ? OR divided by sum_i w_{y_i}?
nll_part = (-(weights[targets] * log_p[torch.arange(B), targets]).sum() / weights[targets].sum()).item()
smooth_part_meanB = (-(weights.unsqueeze(0) * log_p).mean(dim=-1)).mean().item()
fC1 = (1.0 - eps) * nll_part + eps * smooth_part_meanB
smooth_part_sumW = (-(weights.unsqueeze(0) * log_p).mean(dim=-1).sum() / weights[targets].sum()).item()
fC2 = (1.0 - eps) * nll_part + eps * smooth_part_sumW
# Formula D: weighted per-sample then divided by sum_i (sum_c w_c * y_smooth[i, c])
fD = (-(y_smooth * weights.unsqueeze(0) * log_p).sum() / (y_smooth * weights.unsqueeze(0)).sum()).item()
# Formula E: weight applied to sample by w_{y_i}: -(w_{y_i} * sum_c y_smooth[i,c] * log_p[i,c]) / sum w_{y_i}
fE = (-(weights[targets] * (y_smooth * log_p).sum(dim=-1)).sum() / weights[targets].sum()).item()

print("=== B1: PyTorch CrossEntropyLoss(weight, label_smoothing=0.1) Verification ===")
print(f"  PyTorch actual: {pt_loss:.8f}")
for name, val in [("A (1/B * sum w_c y~ logp)", fA),
                  ("B (1/sum(w_yi) * sum w_c y~ logp)", fB),
                  ("C1 ((1-e)*nll/sumW + e*smooth/B)", fC1),
                  ("C2 ((1-e)*nll/sumW + e*smooth/sumW)", fC2),
                  ("D (sum w_c y~ logp / sum w_c y~)", fD),
                  ("E (sum w_yi * sum y~ logp / sum w_yi)", fE)]:
    print(f"  {name:40s}: {val:.8f} | diff={abs(val - pt_loss):.2e}")

results["b1_loss_verification"] = {
    "pytorch_actual": pt_loss,
    "formula_A_diff": abs(fA - pt_loss),
    "formula_B_diff": abs(fB - pt_loss),
    "formula_C1_diff": abs(fC1 - pt_loss),
    "formula_C2_diff": abs(fC2 - pt_loss),
    "formula_D_diff": abs(fD - pt_loss),
    "formula_E_diff": abs(fE - pt_loss),
}

# =====================================================================
# 2. B2: Detailed CT1 rule activation analysis on ViHSD Train & Test
# =====================================================================
df_vihsd = pd.read_csv(os.path.join(DATA_DIR, "01_Bo_Du_Lieu_Goc_ViHSD_33400_Mau_Binh_Luan [vihsd_train].csv")).dropna(subset=["free_text", "label_id"])
df_dict = pd.read_csv(os.path.join(DATA_DIR, "06_Tu_Dien_Chuan_Hoa_Teencode_Cai_Tien_1_1533_Quy_Tac.csv"), encoding="utf-8-sig")
print("\n=== B2: CT1 Dictionary columns ===", list(df_dict.columns), "rows:", len(df_dict))

col_k = "teencode" if "teencode" in df_dict.columns else df_dict.columns[0]
col_v = "replacement" if "replacement" in df_dict.columns else df_dict.columns[1]
col_cat = "category" if "category" in df_dict.columns else (df_dict.columns[2] if len(df_dict.columns) > 2 else None)

slang_dict = {}
cat_map = {}
for _, r in df_dict.iterrows():
    k = str(r[col_k]).strip().lower()
    v = str(r[col_v]).strip().lower()
    cat = str(r[col_cat]).strip() if col_cat else "unknown"
    if k and v and k != "nan" and v != "nan":
        slang_dict[k] = v
        cat_map[k] = cat

multi_rules = [(k, v, re.compile(rf"\b{re.escape(k)}\b")) for k, v in slang_dict.items() if " " in k]
single_rules = {k: v for k, v in slang_dict.items() if " " not in k}

def analyze_split_ct1(texts):
    n = len(texts)
    changed_any = 0
    changed_url = 0
    changed_evasion = 0
    changed_elong = 0
    changed_dict = 0
    multi_rule_sents = 0
    rule_hit_counts = Counter()
    cat_sent_counts = Counter()
    rules_per_sent = Counter()
    ambiguous_examples = []

    for raw in texts:
        s0 = str(raw).lower().strip()
        base_clean = re.sub(r"\s+", " ", re.sub(r"https?://\S+|www\.\S+", " ", s0)).strip()

        s = s0
        s_url = re.sub(r"https?://\S+|www\.\S+", " ", s)
        if s_url != s:
            changed_url += 1
        s = s_url

        s_ev = re.sub(r"(\b\w)\.([\w\.]+)", r"\1\2", s)
        s_ev = re.sub(r"(\b\w)_([\w_]+)", r"\1\2", s_ev)
        s_ev = re.sub(r"(\b\w)\*+([\w\*]+)", r"\1\2", s_ev)
        if s_ev != s:
            changed_evasion += 1
        s = s_ev

        s_el = re.sub(r"([a-zà-ỹ])\1{2,}", r"\1", s)
        if s_el != s:
            changed_elong += 1
        s = s_el

        hits_in_sent = []
        cats_in_sent = set()
        for k, v, pat in multi_rules:
            if k in s:
                s_new, cnt = pat.subn(v, s)
                if cnt > 0 and s_new != s:
                    hits_in_sent.append(k)
                    cats_in_sent.add(cat_map[k])
                    rule_hit_counts[k] += cnt
                    s = s_new

        words = s.split()
        new_words = []
        for w in words:
            if w in single_rules and single_rules[w] != w:
                hits_in_sent.append(w)
                cats_in_sent.add(cat_map[w])
                rule_hit_counts[w] += 1
                new_words.append(single_rules[w])
            else:
                new_words.append(w)
        s_final = re.sub(r"\s+", " ", " ".join(new_words)).strip()

        if s_final != base_clean:
            changed_any += 1
        if hits_in_sent:
            changed_dict += 1
            for c in cats_in_sent:
                cat_sent_counts[c] += 1
        n_hits = len(hits_in_sent)
        rules_per_sent[n_hits if n_hits < 4 else "4+"] += 1
        if n_hits >= 2:
            multi_rule_sents += 1

        # Collect some interesting examples where short/ambiguous tokens changed
        if len(ambiguous_examples) < 15 and any(k in {"cc", "cl", "dm", "vl", "ko", "k", "dc", "ok", "c", "m", "t", "e", "a"} for k in hits_in_sent):
            ambiguous_examples.append((raw[:100], s_final[:100], hits_in_sent[:6]))

    return {
        "total_comments": n,
        "changed_any": changed_any,
        "changed_any_pct": round(changed_any / n * 100, 2),
        "changed_url": changed_url,
        "changed_evasion": changed_evasion,
        "changed_elong": changed_elong,
        "changed_dict": changed_dict,
        "changed_dict_pct": round(changed_dict / n * 100, 2),
        "unique_rules_activated": len(rule_hit_counts),
        "unique_rules_activated_pct": round(len(rule_hit_counts) / len(slang_dict) * 100, 2),
        "multi_rule_sents": multi_rule_sents,
        "multi_rule_sents_pct": round(multi_rule_sents / n * 100, 2),
        "rules_per_sent_dist": {str(k): v for k, v in rules_per_sent.items()},
        "cat_sent_counts": dict(cat_sent_counts.most_common()),
        "top_20_rules": rule_hit_counts.most_common(20),
        "sample_ambiguous": ambiguous_examples[:10],
    }

train_df = df_vihsd[df_vihsd["type"] == "train"].reset_index(drop=True)
dev_df = df_vihsd[df_vihsd["type"] == "dev"].reset_index(drop=True)
test_df = df_vihsd[df_vihsd["type"] == "test"].reset_index(drop=True)

ct1_train = analyze_split_ct1(train_df["free_text"].tolist())
ct1_test = analyze_split_ct1(test_df["free_text"].tolist())
# Count total rules per category in dictionary
cat_dict_sizes = Counter(cat_map.values())
# Check identity rules (k == v)
identity_rules = [k for k, v in slang_dict.items() if k == v]
# Check short 1-char / 2-char rules that could be ambiguous
short_rules = [(k, v, cat_map[k]) for k, v in slang_dict.items() if len(k) <= 2 and k != v]

print(f"Total unique dict rules: {len(slang_dict)} (identity k==v: {len(identity_rules)}, <=2-char rules: {len(short_rules)})")
print("Train CT1:", {k: ct1_train[k] for k in ["total_comments", "changed_any", "changed_any_pct", "changed_evasion", "changed_elong", "changed_dict", "changed_dict_pct", "unique_rules_activated", "unique_rules_activated_pct", "multi_rule_sents", "multi_rule_sents_pct", "rules_per_sent_dist"]})
print("Test  CT1:", {k: ct1_test[k] for k in ["total_comments", "changed_any", "changed_any_pct", "changed_evasion", "changed_elong", "changed_dict", "changed_dict_pct", "unique_rules_activated", "unique_rules_activated_pct", "multi_rule_sents", "multi_rule_sents_pct", "rules_per_sent_dist"]})
print("Top categories (Train):", list(ct1_train["cat_sent_counts"].items())[:12])
print("Top 15 rules (Train):", ct1_train["top_20_rules"][:15])
print("Short ambiguous rules sample:", short_rules[:20])

results["b2_ct1_analysis"] = {
    "dict_total_rows": len(df_dict),
    "dict_unique_keys": len(slang_dict),
    "identity_rules_count": len(identity_rules),
    "category_dict_sizes": dict(cat_dict_sizes.most_common()),
    "train": ct1_train,
    "test": ct1_test,
}

# =====================================================================
# 3. 2.1, 2.3 & Table 8: Extract full per-class metrics across JSON logs
# =====================================================================
d11 = json.load(open(os.path.join(DATA_DIR, "11_Ket_Qua_4_Mo_Hinh_Transformer_Goc_Tap_Day_Du_24048_Mau.json"), encoding="utf-8"))
d13 = json.load(open(os.path.join(DATA_DIR, "13_Ket_Qua_Tong_Hop_28_To_Hop_Cai_Tien_Va_Mo_Hinh_Tot_Nhat_PhoBERT_v4.json"), encoding="utf-8"))
d14 = json.load(open(os.path.join(DATA_DIR, "14_Ket_Qua_Chi_Tiet_16_To_Hop_Cai_Tien_4_CT4_Bo_Sung_Ngu_Canh_Tren_4_Mo_Hinh.json"), encoding="utf-8"))

print("\n=== Table 8 & 2.3 Per-Class Metrics Extraction ===")
print("Vanilla 4 models (JSON 11):")
t8_vanilla = {}
for m in d11:
    print(f"  {m['model_name']:18s}: Acc={m['accuracy']} F1={m['f1_macro']} R_macro={m['recall_macro']} per_class={m.get('per_class_pct')}")
    t8_vanilla[m["model_name"]] = m

print("\nPhase 1 ct1_ct2_ct3 (JSON 13):")
p1_v3 = {}
for e in d13["phase1_ablation_ct1_ct3"]["experiments"]:
    if e.get("combo_key") == "ct1_ct2_ct3":
        print(f"  {e['model_name']:18s}: keys={list(e.keys())}")
        print(f"    acc={e['accuracy']} f1={e['f1_macro']} cm={e.get('confusion_matrix')} per_class={e.get('per_class_pct')}")
        p1_v3[e["model_name"]] = e

print("\nPhase 2 ct1_ct2_ct3_ct4 (JSON 13):")
p2_v4 = {}
for e in d13["phase2_ablation_ct4"]["experiments"]:
    if e.get("combo_key") == "ct1_ct2_ct3_ct4":
        print(f"  {e['model_name']:18s}: acc={e['accuracy']} f1={e['f1_macro']} r_off={e.get('recall_offensive')} r_hate={e.get('recall_hate')} ctx={e.get('context_accuracy_pct')} cm={bool(e.get('confusion_matrix'))} per_class={e.get('per_class_pct')}")
        p2_v4[e["model_name"]] = e

results["json_summary"] = {
    "p1_count": len(d13["phase1_ablation_ct1_ct3"]["experiments"]),
    "p2_count": len(d13["phase2_ablation_ct4"]["experiments"]),
    "p1_v3": p1_v3,
    "p2_v4": p2_v4,
}

# =====================================================================
# 4. 2.4: Rigorous CPU latency benchmark on actual hardware
# =====================================================================
print("\n=== 2.4: Real CPU Latency Benchmark (batch=1 & batch=32, warm-up=20, N=200) ===")
cpu_brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"]).decode().strip()
ram_gb = round(int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]).decode().strip()) / (1024**3), 1)
cpu_cores = os.cpu_count()
torch_threads = torch.get_num_threads()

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
            nn.Linear(256, num_labels),
        )
    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return self.classifier(out.last_hidden_state[:, 0, :])

def ct1_norm(text):
    s = str(text).lower().strip()
    s = re.sub(r"https?://\S+|www\.\S+", " ", s)
    s = re.sub(r"(\b\w)\.([\w\.]+)", r"\1\2", s)
    s = re.sub(r"(\b\w)_([\w_]+)", r"\1\2", s)
    s = re.sub(r"(\b\w)\*+([\w\*]+)", r"\1\2", s)
    s = re.sub(r"([a-zà-ỹ])\1{2,}", r"\1", s)
    for k, v, pat in multi_rules:
        if k in s:
            s = pat.sub(v, s)
    s = " ".join(single_rules.get(w, w) for w in s.split())
    return re.sub(r"\s+", " ", s).strip()

tokenizer = AutoTokenizer.from_pretrained("vinai/phobert-base-v2", local_files_only=True)
model = EnhancedTransformerClassifier("vinai/phobert-base-v2", num_labels=3)
ckpt_path = os.path.join(WEB_DIR, "best_phobert_ct1_ct2_ct3_ct4.pt")
sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
model.load_state_dict(sd, strict=True)
model.eval()

# Deterministic 220 real samples from ViHSD Test (20 warm-up + 200 measured)
rng = np.random.default_rng(42)
sample_idx = rng.choice(len(test_df), size=220, replace=False)
sample_texts = test_df["free_text"].iloc[sample_idx].tolist()
warmup_texts = sample_texts[:20]
bench_texts = sample_texts[20:]

# Warm-up
with torch.no_grad():
    for t in warmup_texts:
        c = ViTokenizer.tokenize(ct1_norm(t))
        enc = tokenizer(c, max_length=128, padding=True, truncation=True, return_tensors="pt")
        _ = model(enc["input_ids"], enc["attention_mask"])

# Measure single-comment (batch_size=1) with dynamic padding vs fixed max_length=128
t_ct1, t_pyvi, t_inf_dyn, t_inf_fix, t_e2e_dyn, t_e2e_fix = [], [], [], [], [], []
with torch.no_grad():
    for t in bench_texts:
        t0 = time.perf_counter()
        c1 = ct1_norm(t)
        t1 = time.perf_counter()
        c2 = ViTokenizer.tokenize(c1)
        t2 = time.perf_counter()
        enc_dyn = tokenizer(c2, max_length=128, truncation=True, return_tensors="pt")
        _ = model(enc_dyn["input_ids"], enc_dyn["attention_mask"])
        t3 = time.perf_counter()
        enc_fix = tokenizer(c2, max_length=128, padding="max_length", truncation=True, return_tensors="pt")
        _ = model(enc_fix["input_ids"], enc_fix["attention_mask"])
        t4 = time.perf_counter()

        t_ct1.append((t1 - t0) * 1000)
        t_pyvi.append((t2 - t1) * 1000)
        t_inf_dyn.append((t3 - t2) * 1000)
        t_inf_fix.append((t4 - t3) * 1000)
        t_e2e_dyn.append((t3 - t0) * 1000)
        t_e2e_fix.append(((t2 - t0) + (t4 - t3)) * 1000)

# Measure batch_size=32 (dynamic padding within batch, plus fixed 128) on 192 comments (6 batches)
batch_texts = bench_texts[:192]
t0 = time.perf_counter()
pre_batch = [ViTokenizer.tokenize(ct1_norm(t)) for t in batch_texts]
t1 = time.perf_counter()
with torch.no_grad():
    for i in range(0, len(pre_batch), 32):
        enc = tokenizer(pre_batch[i:i+32], max_length=128, padding=True, truncation=True, return_tensors="pt")
        _ = model(enc["input_ids"], enc["attention_mask"])
t2 = time.perf_counter()
batch32_dyn_ms_per_sample = (t2 - t0) * 1000 / len(batch_texts)
batch32_dyn_throughput = len(batch_texts) / (t2 - t0)

t3 = time.perf_counter()
with torch.no_grad():
    for i in range(0, len(pre_batch), 32):
        enc = tokenizer(pre_batch[i:i+32], max_length=128, padding="max_length", truncation=True, return_tensors="pt")
        _ = model(enc["input_ids"], enc["attention_mask"])
t4 = time.perf_counter()
batch32_fix_ms_per_sample = ((t1 - t0) + (t4 - t3)) * 1000 / len(batch_texts)
batch32_fix_throughput = len(batch_texts) / ((t1 - t0) + (t4 - t3))

def stats(arr):
    a = np.array(arr)
    return {
        "mean_ms": round(float(a.mean()), 2),
        "std_ms": round(float(a.std()), 2),
        "median_ms": round(float(np.median(a)), 2),
        "p95_ms": round(float(np.percentile(a, 95)), 2),
        "min_ms": round(float(a.min()), 2),
        "max_ms": round(float(a.max()), 2),
    }

bench_summary = {
    "hardware": {
        "cpu": cpu_brand,
        "cores": cpu_cores,
        "ram_gb": ram_gb,
        "os": platform.platform(),
        "pytorch": torch.__version__,
        "torch_num_threads": torch_threads,
    },
    "protocol": {"warmup_samples": 20, "measured_samples_bs1": 200, "measured_samples_bs32": 192, "max_length": 128},
    "bs1_ct1_only": stats(t_ct1),
    "bs1_pyvi_only": stats(t_pyvi),
    "bs1_phobert_dynamic_pad": stats(t_inf_dyn),
    "bs1_phobert_fixed128": stats(t_inf_fix),
    "bs1_end_to_end_dynamic_pad": stats(t_e2e_dyn),
    "bs1_end_to_end_fixed128": stats(t_e2e_fix),
    "bs1_throughput_dynamic_cps": round(1000.0 / float(np.mean(t_e2e_dyn)), 2),
    "bs1_throughput_fixed128_cps": round(1000.0 / float(np.mean(t_e2e_fix)), 2),
    "bs32_end_to_end_dynamic_ms_per_sample": round(batch32_dyn_ms_per_sample, 2),
    "bs32_end_to_end_dynamic_cps": round(batch32_dyn_throughput, 2),
    "bs32_end_to_end_fixed128_ms_per_sample": round(batch32_fix_ms_per_sample, 2),
    "bs32_end_to_end_fixed128_cps": round(batch32_fix_throughput, 2),
}
print(json.dumps(bench_summary, indent=2, ensure_ascii=False))
results["b24_cpu_benchmark"] = bench_summary

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print("\nSaved full review analyses to:", OUT_JSON)
