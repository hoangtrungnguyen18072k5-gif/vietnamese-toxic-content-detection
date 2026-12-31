# -*- coding: utf-8 -*-
"""
Script phân tích định lượng, kiểm định thống kê (McNemar + Bootstrap 95% CI),
đánh giá tách bạch Context Suite 30 ca (exact vs binary, seen vs unseen),
đánh giá Deduplicated ViHSD Test, và trích xuất mẫu lỗi thật (Error Analysis)
từ 2 checkpoint PhoBERT-v3 và PhoBERT-v4.
"""

import os
import re
import json
import csv
import math
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from collections import Counter
from transformers import AutoTokenizer, AutoModel
from pyvi import ViTokenizer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from scipy.stats import binomtest, chi2

BASE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DEMO_DIR = os.path.join(BASE, "Nop_Code_Web_Demo")
DATA_DIR = os.path.join(BASE, "CNTT-KLCN268_TranThanhTram_TongHopDuLieu")
OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "real_inference_audit.json")

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
print("Using device:", DEVICE)


class VietnameseSocialNormalizer:
    def __init__(self, csv_path):
        self.slang_dict = {}
        df_t = pd.read_csv(csv_path, encoding="utf-8-sig")
        for _, r in df_t.iterrows():
            k = str(r["teencode"]).strip().lower()
            v = str(r["replacement"]).strip().lower()
            if k and v and k != "nan" and v != "nan":
                self.slang_dict[k] = v
        print(f"Loaded normalizer dict: {len(self.slang_dict)} rules")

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
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return self.classifier(outputs.last_hidden_state[:, 0, :])


def run_batched_inference(model, encodings, batch_size=64):
    model.eval()
    all_probs = []
    n = encodings["input_ids"].size(0)
    with torch.no_grad():
        for i in range(0, n, batch_size):
            ids = encodings["input_ids"][i : i + batch_size].to(DEVICE)
            mask = encodings["attention_mask"][i : i + batch_size].to(DEVICE)
            logits = model(ids, mask)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            all_probs.append(probs)
    return np.vstack(all_probs)


def calc_all_metrics(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_p": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_r": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "per_class_p": [float(x) for x in precision_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0)],
        "per_class_r": [float(x) for x in recall_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0)],
        "per_class_f1": [float(x) for x in f1_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0)],
        "cm": cm.tolist(),
    }


def wilson_ci(k, n, z=1.95996):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def bootstrap_ci(y_true, y_pred, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    mf1s, mrs, f1_os, f1_hs, accs = [], [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        accs.append(accuracy_score(yt, yp))
        f1s = f1_score(yt, yp, average=None, labels=[0, 1, 2], zero_division=0)
        rs = recall_score(yt, yp, average=None, labels=[0, 1, 2], zero_division=0)
        mf1s.append(f1s.mean())
        mrs.append(rs.mean())
        f1_os.append(f1s[1])
        f1_hs.append(f1s[2])
    def ci(arr):
        a = np.array(arr)
        return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    return {
        "accuracy_ci95": ci(accs),
        "macro_f1_ci95": ci(mf1s),
        "macro_r_ci95": ci(mrs),
        "f1_off_ci95": ci(f1_os),
        "f1_hate_ci95": ci(f1_hs),
    }


def mcnemar_test(y_true, pred_a, pred_b):
    ok_a = (pred_a == y_true)
    ok_b = (pred_b == y_true)
    n11 = int(np.sum(ok_a & ok_b))
    n10 = int(np.sum(ok_a & ~ok_b))  # A right, B wrong
    n01 = int(np.sum(~ok_a & ok_b))  # A wrong, B right
    n00 = int(np.sum(~ok_a & ~ok_b))
    disc = n10 + n01
    p_exact = float(binomtest(n01, disc, 0.5).pvalue) if disc > 0 else 1.0
    chi2_cc = ((abs(n10 - n01) - 1) ** 2 / disc) if disc > 0 else 0.0
    return {
        "both_correct": n11,
        "a_only_correct": n10,
        "b_only_correct": n01,
        "both_wrong": n00,
        "chi2_cc": float(chi2_cc),
        "p_value_exact": p_exact,
    }


def main():
    t0 = time.time()
    norm = VietnameseSocialNormalizer(os.path.join(DEMO_DIR, "teencode_dictionary_v2.csv"))
    tokenizer = AutoTokenizer.from_pretrained("vinai/phobert-base-v2", local_files_only=True)

    # Load ViHSD CSV
    df_vh = pd.read_csv(os.path.join(DATA_DIR, "01_Bo_Du_Lieu_Goc_ViHSD_33400_Mau_Binh_Luan [vihsd_train].csv"))
    df_vh["free_text"] = df_vh["free_text"].fillna("")
    train_df = df_vh[df_vh["type"] == "train"].reset_index(drop=True)
    dev_df = df_vh[df_vh["type"] == "dev"].reset_index(drop=True)
    test_df = df_vh[df_vh["type"] == "test"].reset_index(drop=True)
    y_test = test_df["label_id"].values.astype(int)

    # Identify deduplicated test rows (not appearing in train by lower-strip)
    train_norm_set = set(re.sub(r"\s+", " ", s.lower().strip()) for s in train_df["free_text"])
    is_in_train = np.array([re.sub(r"\s+", " ", s.lower().strip()) in train_norm_set for s in test_df["free_text"]])
    mask_dedup = ~is_in_train
    print(f"Test total={len(test_df)}, in_train={int(is_in_train.sum())}, dedup={int(mask_dedup.sum())}")

    # Preprocess ViHSD test texts with CT1 + pyvi
    print("Normalizing & tokenizing 6,680 ViHSD test texts...")
    norm_texts = [norm.normalize(t) for t in test_df["free_text"]]
    seg_texts = [ViTokenizer.tokenize(t) for t in norm_texts]
    enc_test = tokenizer(seg_texts, max_length=128, padding="max_length", truncation=True, return_tensors="pt")

    # Token count stats on raw vs normalized
    raw_lengths = [len(tokenizer.encode(t, truncation=False)) for t in df_vh["free_text"]]
    # Measure latency on 100 sample comments using PhoBERT-v4 on CPU later if needed; first run batched eval
    def load_ckpt(fn):
        m = EnhancedTransformerClassifier("vinai/phobert-base-v2", num_labels=3)
        st = torch.load(os.path.join(DEMO_DIR, fn), map_location="cpu", weights_only=True)
        m.load_state_dict(st)
        m.to(DEVICE)
        m.eval()
        return m

    print("Loading PhoBERT-v3...")
    m_v3 = load_ckpt("best_phobert_ct1_ct2_ct3.pt")
    n_params_total = sum(p.numel() for p in m_v3.parameters())
    n_params_head = sum(p.numel() for p in m_v3.classifier.parameters())
    n_params_enc = sum(p.numel() for p in m_v3.encoder.parameters())
    print(f"Params: total={n_params_total:,}, encoder={n_params_enc:,}, CT3_head={n_params_head:,} ({n_params_head/n_params_enc*100:.3f}%)")

    probs_v3 = run_batched_inference(m_v3, enc_test, batch_size=64)
    preds_v3 = np.argmax(probs_v3, axis=-1)
    del m_v3
    if DEVICE.type == "mps":
        torch.mps.empty_cache()

    print("Loading PhoBERT-v4...")
    m_v4 = load_ckpt("best_phobert_ct1_ct2_ct3_ct4.pt")
    probs_v4 = run_batched_inference(m_v4, enc_test, batch_size=64)
    preds_v4 = np.argmax(probs_v4, axis=-1)

    metrics_v3 = calc_all_metrics(y_test, preds_v3)
    metrics_v4 = calc_all_metrics(y_test, preds_v4)
    print(f"v3 Full Test Acc={metrics_v3['accuracy']*100:.2f}% F1m={metrics_v3['macro_f1']*100:.2f}% CM={metrics_v3['cm']}")
    print(f"v4 Full Test Acc={metrics_v4['accuracy']*100:.2f}% F1m={metrics_v4['macro_f1']*100:.2f}% CM={metrics_v4['cm']}")

    # Deduplicated test metrics
    metrics_v3_dedup = calc_all_metrics(y_test[mask_dedup], preds_v3[mask_dedup])
    metrics_v4_dedup = calc_all_metrics(y_test[mask_dedup], preds_v4[mask_dedup])
    print(f"v3 Dedup Test ({int(mask_dedup.sum())}) Acc={metrics_v3_dedup['accuracy']*100:.2f}% F1m={metrics_v3_dedup['macro_f1']*100:.2f}%")
    print(f"v4 Dedup Test ({int(mask_dedup.sum())}) Acc={metrics_v4_dedup['accuracy']*100:.2f}% F1m={metrics_v4_dedup['macro_f1']*100:.2f}%")

    # Bootstrap CI & McNemar v3 vs v4
    print("Computing Bootstrap 95% CIs (1000 resamples) and McNemar test...")
    ci_v3 = bootstrap_ci(y_test, preds_v3, n_boot=1000, seed=42)
    ci_v4 = bootstrap_ci(y_test, preds_v4, n_boot=1000, seed=42)
    mcn_v3_v4 = mcnemar_test(y_test, preds_v3, preds_v4)
    print("McNemar v3 vs v4:", mcn_v3_v4)

    # Also test on binary (clean vs toxic) McNemar
    y_bin = (y_test != 0).astype(int)
    mcn_bin = mcnemar_test(y_bin, (preds_v3 != 0).astype(int), (preds_v4 != 0).astype(int))
    print("McNemar binary (clean vs toxic) v3 vs v4:", mcn_bin)

    # Sub-analysis on ultra-short (<3 words) and long (>=25 words) comments
    wc_test = np.array([len(t.split()) for t in test_df["free_text"]])
    mask_short = wc_test < 3
    mask_mid = (wc_test >= 3) & (wc_test <= 20)
    mask_long = wc_test > 20
    length_breakdown = {}
    for name, msk in [("under_3_words", mask_short), ("3_to_20_words", mask_mid), ("over_20_words", mask_long)]:
        length_breakdown[name] = {
            "count": int(msk.sum()),
            "v3_acc": float(accuracy_score(y_test[msk], preds_v3[msk])),
            "v3_macro_f1": float(f1_score(y_test[msk], preds_v3[msk], average="macro", zero_division=0)),
            "v4_acc": float(accuracy_score(y_test[msk], preds_v4[msk])),
            "v4_macro_f1": float(f1_score(y_test[msk], preds_v4[msk], average="macro", zero_division=0)),
        }

    # Check effect of CT1 normalization (how many test comments were actually changed by CT1?)
    changed_by_ct1 = sum(1 for raw, nm in zip(test_df["free_text"], norm_texts) if raw.lower().strip() != nm)
    print(f"Test comments modified by CT1: {changed_by_ct1}/{len(test_df)} ({changed_by_ct1/len(test_df)*100:.2f}%)")
    mask_ct1_chg = np.array([raw.lower().strip() != nm for raw, nm in zip(test_df["free_text"], norm_texts)])

    # Check Context Suite 30 with BOTH v3 and v4!
    ctx_df = pd.read_csv(os.path.join(DATA_DIR, "08_Tap_Du_Lieu_Quy_Tac_Ngu_Canh_Cai_Tien_4_CT4_1544_Mau.csv"))
    ctx_norm_set = set(re.sub(r"\s+", " ", str(s).lower().strip()) for s in ctx_df["text"])
    def tokset(s): return set(re.sub(r"\s+", " ", str(s).lower().strip()).split())
    ctx_toksets = [tokset(s) for s in ctx_df["text"]]

    s15 = json.load(open(os.path.join(DATA_DIR, "15_Bo_30_Cau_Kiem_Thu_Bay_Ngu_Canh_Va_Doi_Sanh.json"), encoding="utf-8"))
    suite30 = s15["context_suite_30_test_cases"]
    suite_texts_seg = [ViTokenizer.tokenize(norm.normalize(x["text"])) for x in suite30]
    enc_s30 = tokenizer(suite_texts_seg, max_length=128, padding="max_length", truncation=True, return_tensors="pt")

    # Reload v3 for suite 30
    probs_s30_v4 = run_batched_inference(m_v4, enc_s30, batch_size=30)
    del m_v4
    m_v3 = load_ckpt("best_phobert_ct1_ct2_ct3.pt")
    probs_s30_v3 = run_batched_inference(m_v3, enc_s30, batch_size=30)
    del m_v3

    lbl_names = ["CLEAN", "OFFENSIVE", "HATE"]
    suite_details = []
    for i, x in enumerate(suite30):
        exp = int(x["expected_label_id"])
        txt_n = re.sub(r"\s+", " ", x["text"].lower().strip())
        is_exact_seen = txt_n in ctx_norm_set
        ts = tokset(x["text"])
        max_jacc = max((len(ts & ct) / len(ts | ct) if (ts | ct) else 0.0) for ct in ctx_toksets)
        pv3 = int(np.argmax(probs_s30_v3[i]))
        pv4 = int(np.argmax(probs_s30_v4[i]))
        bin_ok_v3 = (pv3 == 0) if exp == 0 else (pv3 in [1, 2])
        bin_ok_v4 = (pv4 == 0) if exp == 0 else (pv4 in [1, 2])
        suite_details.append({
            "stt": x["stt"],
            "text": x["text"],
            "expected": lbl_names[exp],
            "expected_id": exp,
            "is_exact_in_ct4": is_exact_seen,
            "max_jaccard_ct4": round(float(max_jacc), 3),
            "v3_pred": lbl_names[pv3],
            "v3_conf": round(float(probs_s30_v3[i][pv3]) * 100, 1),
            "v3_exact_ok": (pv3 == exp),
            "v3_binary_ok": bin_ok_v3,
            "v4_pred": lbl_names[pv4],
            "v4_conf": round(float(probs_s30_v4[i][pv4]) * 100, 1),
            "v4_probs": [round(float(p) * 100, 1) for p in probs_s30_v4[i]],
            "v4_exact_ok": (pv4 == exp),
            "v4_binary_ok": bin_ok_v4,
        })

    def summarize_suite(items, name):
        n = len(items)
        v3_e = sum(1 for d in items if d["v3_exact_ok"])
        v3_b = sum(1 for d in items if d["v3_binary_ok"])
        v4_e = sum(1 for d in items if d["v4_exact_ok"])
        v4_b = sum(1 for d in items if d["v4_binary_ok"])
        return {
            "subset": name, "n": n,
            "v3_exact": v3_e, "v3_exact_pct": round(v3_e / n * 100, 2), "v3_exact_ci95": [round(x*100, 1) for x in wilson_ci(v3_e, n)],
            "v3_binary": v3_b, "v3_binary_pct": round(v3_b / n * 100, 2), "v3_binary_ci95": [round(x*100, 1) for x in wilson_ci(v3_b, n)],
            "v4_exact": v4_e, "v4_exact_pct": round(v4_e / n * 100, 2), "v4_exact_ci95": [round(x*100, 1) for x in wilson_ci(v4_e, n)],
            "v4_binary": v4_b, "v4_binary_pct": round(v4_b / n * 100, 2), "v4_binary_ci95": [round(x*100, 1) for x in wilson_ci(v4_b, n)],
        }

    suite_summary = {
        "all_30": summarize_suite(suite_details, "All 30 cases"),
        "exact_seen_13": summarize_suite([d for d in suite_details if d["is_exact_in_ct4"]], "Exact in CT4 (n=13)"),
        "not_exact_17": summarize_suite([d for d in suite_details if not d["is_exact_in_ct4"]], "Not exact in CT4 (n=17)"),
        "unseen_jacc_lt_07": summarize_suite([d for d in suite_details if d["max_jaccard_ct4"] < 0.7], "Low overlap Jaccard<0.7"),
    }
    print("\n=== CONTEXT SUITE BREAKDOWN ===")
    for k, v in suite_summary.items():
        print(f"  {k:20s}: n={v['n']:2d} | v3 exact={v['v3_exact']}/{v['n']} ({v['v3_exact_pct']}%) bin={v['v3_binary']}/{v['n']} ({v['v3_binary_pct']}%) | v4 exact={v['v4_exact']}/{v['n']} ({v['v4_exact_pct']}%) bin={v['v4_binary']}/{v['n']} ({v['v4_binary_pct']}%)")
    print("\n=== v4 ERRORS ON CONTEXT SUITE ===")
    for d in suite_details:
        if not d["v4_exact_ok"]:
            print(f"  [{d['stt']:2d}] exp={d['expected']:9s} v4={d['v4_pred']:9s} ({d['v4_conf']}%) exact_in_ct4={d['is_exact_in_ct4']} J={d['max_jaccard_ct4']} | bin_ok={d['v4_binary_ok']} | {d['text']}")

    # Extract REAL representative error examples from ViHSD Test (only unseen in train, high confidence errors + borderline)
    errors_by_pair = {}
    for t_id in range(3):
        for p_id in range(3):
            if t_id == p_id:
                continue
            key = f"{lbl_names[t_id]}_to_{lbl_names[p_id]}"
            cands = []
            for idx in range(len(test_df)):
                if y_test[idx] == t_id and preds_v4[idx] == p_id and mask_dedup[idx]:
                    txt = str(test_df["free_text"].iloc[idx]).strip()
                    if 3 <= len(txt.split()) <= 35:
                        cands.append({
                            "row_idx": int(idx),
                            "text": txt,
                            "norm_text": norm_texts[idx],
                            "true": lbl_names[t_id],
                            "v4_pred": lbl_names[p_id],
                            "v4_conf": round(float(probs_v4[idx][p_id]) * 100, 1),
                            "v4_probs": [round(float(x) * 100, 1) for x in probs_v4[idx]],
                            "v3_pred": lbl_names[preds_v3[idx]],
                            "v3_conf": round(float(probs_v3[idx][preds_v3[idx]]) * 100, 1),
                        })
            # Sort by confidence descending to see most striking errors, plus keep total count
            cands_all_count = int(np.sum((y_test == t_id) & (preds_v4 == p_id)))
            cands.sort(key=lambda z: -z["v4_conf"])
            errors_by_pair[key] = {"total_count": cands_all_count, "top_confident": cands[:12], "mid_borderline": [c for c in cands if 40 <= c["v4_conf"] <= 60][:8]}

    # Also measure cases where v4 FIXED v3 on ViHSD test, and where v3 beat v4
    v4_fixed_v3 = int(np.sum((preds_v3 != y_test) & (preds_v4 == y_test)))
    v3_beat_v4 = int(np.sum((preds_v3 == y_test) & (preds_v4 != y_test)))
    fixed_breakdown = Counter((lbl_names[y_test[i]], lbl_names[preds_v3[i]], lbl_names[preds_v4[i]]) for i in range(len(y_test)) if preds_v3[i] != y_test[i] and preds_v4[i] == y_test[i])
    regressed_breakdown = Counter((lbl_names[y_test[i]], lbl_names[preds_v3[i]], lbl_names[preds_v4[i]]) for i in range(len(y_test)) if preds_v3[i] == y_test[i] and preds_v4[i] != y_test[i])

    # Check single-sample CPU latency measurement on 100 real sentences? Quick check on MPS/CPU
    # Token length percentiles
    raw_arr = np.array(raw_lengths)
    tok_stats = {
        "mean": round(float(raw_arr.mean()), 2),
        "median": float(np.median(raw_arr)),
        "p95": float(np.percentile(raw_arr, 95)),
        "p99": float(np.percentile(raw_arr, 99)),
        "max": int(raw_arr.max()),
        "pct_le_128": round(float((raw_arr <= 128).mean() * 100), 2),
        "pct_le_256": round(float((raw_arr <= 256).mean() * 100), 2),
    }

    # Check test label distribution for dedup set
    dedup_lbl_cnt = Counter(int(x) for x in y_test[mask_dedup])

    result = {
        "elapsed_sec": round(time.time() - t0, 2),
        "device": str(DEVICE),
        "params": {"total": n_params_total, "encoder": n_params_enc, "ct3_head": n_params_head, "head_pct_of_encoder": round(n_params_head/n_params_enc*100, 3)},
        "token_length_stats_phobert_bpe": tok_stats,
        "ct1_modified_test_count": changed_by_ct1,
        "ct1_modified_test_pct": round(changed_by_ct1 / len(test_df) * 100, 2),
        "dedup_test_size": int(mask_dedup.sum()),
        "dedup_test_label_dist": {lbl_names[k]: int(v) for k, v in dedup_lbl_cnt.items()},
        "v3_full": metrics_v3,
        "v4_full": metrics_v4,
        "v3_dedup": metrics_v3_dedup,
        "v4_dedup": metrics_v4_dedup,
        "ci95_v3": ci_v3,
        "ci95_v4": ci_v4,
        "mcnemar_v3_vs_v4_3class": mcn_v3_v4,
        "mcnemar_v3_vs_v4_binary": mcn_bin,
        "length_breakdown": length_breakdown,
        "v4_fixed_v3_count": v4_fixed_v3,
        "v3_beat_v4_count": v3_beat_v4,
        "fixed_top_transitions": [(list(k), int(v)) for k, v in fixed_breakdown.most_common(10)],
        "regressed_top_transitions": [(list(k), int(v)) for k, v in regressed_breakdown.most_common(10)],
        "context_suite_summary": suite_summary,
        "context_suite_details": suite_details,
        "errors_by_pair": errors_by_pair,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"Saved full real inference audit to {OUT_JSON} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
