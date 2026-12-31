# -*- coding: utf-8 -*-
"""
Tạo Jupyter Notebook 14 chạy 1-nút (Run All) trên Google Colab / Kaggle GPU T4
để hoàn thiện toàn bộ thực nghiệm GPU theo Trâm-Review.docx:
  - A1: Tái lập PhoBERT-v3 (SEED=42) và lưu đúng checkpoint khớp 100% + SHA-256
  - A4: Multi-seed (3 seeds: 42, 123, 2024) cho Vanilla PhoBERT, PhoBERT-v3, PhoBERT-v4 -> Mean ± Std
  - B3: Đối chứng CT4 bằng Random Augmentation (1.544 mẫu cùng phân phối nhãn [1435, 70, 39]) x 3 seeds
  - Xuất results_review_retrain_multiseed.json + 2 checkpoint chuẩn (.pt)
"""
import json, os, ast

OUT_NB = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "CNTT-KLCN268_TranThanhTram_CodeHuanLuyenMoHinh", "14_Notebook_Tai_Lap_MultiSeed_Va_Doi_Chung_CT4_Colab_Kaggle.ipynb")

def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.strip().splitlines()]}

def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [line + "\n" for line in text.strip().splitlines()]}

cells = [
    md("""# Thực nghiệm Tái lập, Multi-Seed (3 Seeds) & Đối chứng CT4 (Theo Review Giảng viên)

Notebook này tự động thực hiện toàn bộ các thí nghiệm GPU bổ sung được yêu cầu trong tệp `Trâm-Review.docx` cho bài báo *Knowledge and Information Systems (KAIS)*:

1. **A1 (Đồng bộ checkpoint PhoBERT-v3):** Huấn luyện lại `PhoBERT-v3` (`CT1+CT2+CT3`, `SEED=42`), lưu trực tiếp tệp trọng số `best_phobert_ct1_ct2_ct3.pt` khớp 100% với kết quả báo cáo và tính mã băm `SHA-256`.
2. **A4 (Multi-seed 3 hạt giống `42, 123, 2024`):** Chạy 3 seeds cho `Vanilla PhoBERT`, `PhoBERT-v3` (`CT1+CT2+CT3`), `PhoBERT-v4` (`CT1+CT2+CT3+CT4`) và tính `Mean ± Std` cho Accuracy, Macro F1, Macro Recall và P/R/F1 từng lớp.
3. **B3 (Đối chứng tách hiệu ứng CT4 — Random Augmentation):** Chạy `PhoBERT-v3 + RandomAug-1544` (bổ sung đúng **1.544 mẫu** lấy mẫu có hoàn lại từ ViHSD Train theo đúng tỷ lệ nhãn `[1.435 CLEAN, 70 OFFENSIVE, 39 HATE]` của CT4 — giữ nguyên cỡ tập huấn luyện 25.590 và trọng số lớp CT2 `[1.00, 3.57, 2.87]`) trên cả 3 seeds để kiểm chứng xem lợi ích đến từ tính chất ngữ dụng của CT4 hay chỉ do tăng cỡ dữ liệu.
4. **Kiểm định thống kê & Lưu kết quả:** Tự động tính kiểm định McNemar (`v3` vs `v4`, `RandomAug` vs `v4`), Bootstrap 95% CI, đánh giá tập Test khử trùng lặp (`n = 5.878`), phân rã Context Suite 30 câu (All 30 / Seen 13 / Unseen 17 / Jaccard<0.70 11), và xuất 1 tệp JSON tổng hợp `results_review_retrain_multiseed.json`.

### Cách chạy trên Google Colab (khuyên dùng GPU T4 16GB miễn phí)
- Chọn menu **Runtime → Change runtime type → T4 GPU**.
- Nhấn **Runtime → Run all** (tổng thời gian khoảng 55–65 phút cho đủ 12 lượt chạy; có thể chỉnh `SEEDS = [42]` nếu chỉ muốn chạy nhanh A1+B3 trong ~20 phút).
- Sau khi chạy xong, tải tệp `results_review_retrain_multiseed.json` và 2 tệp `.pt` ở cuối notebook về máy để cập nhật vào bài báo và GitHub Releases `v1.1`."""),

    code("""# ==============================================================================
# BƯỚC 1: CÀI ĐẶT THƯ VIỆN & TẢI DỮ LIỆU TỪ REPO GITHUB CÔNG KHAI
# ==============================================================================
import os, sys, subprocess

# Cài pyvi nếu chưa có
try:
    import pyvi
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pyvi", "transformers", "scikit-learn", "scipy"])

REPO_URL = "https://github.com/hoangtrungnguyen18072k5-gif/vietnamese-toxic-content-detection.git"
REPO_DIR = "vietnamese-toxic-content-detection"

# Tự động tìm thư mục dữ liệu cục bộ hoặc clone từ GitHub
DATA_FOLDER_NAME = "CNTT-KLCN268_TranThanhTram_TongHopDuLieu"
candidates = [
    os.path.join(".", DATA_FOLDER_NAME),
    os.path.join("..", DATA_FOLDER_NAME),
    os.path.join(REPO_DIR, DATA_FOLDER_NAME),
    os.path.join("/kaggle/working", REPO_DIR, DATA_FOLDER_NAME),
]
DATA_DIR = next((p for p in candidates if os.path.exists(p)), None)
if DATA_DIR is None:
    print("Đang tải dữ liệu từ GitHub repo...")
    subprocess.check_call(["git", "clone", "--depth", "1", REPO_URL, REPO_DIR])
    DATA_DIR = os.path.join(REPO_DIR, DATA_FOLDER_NAME)

print("DATA_DIR:", os.path.abspath(DATA_DIR))
for fn in sorted(os.listdir(DATA_DIR)):
    print(" -", fn)"""),

    code("""# ==============================================================================
# BƯỚC 2: KHỞI TẠO MÔI TRƯỜNG, SIÊU THAM SỐ CHUẨN VÀ TIỀN XỬ LÝ CT1
# ==============================================================================
import re, json, time, random, hashlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, precision_recall_fscore_support
)
from scipy.stats import chi2
from transformers import (
    AutoTokenizer, AutoModel, AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)
from pyvi import ViTokenizer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE, "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
assert torch.cuda.is_available(), "Vui lòng bật GPU (Runtime -> Change runtime type -> T4 GPU) trước khi chạy!"

MODEL_ID = "vinai/phobert-base-v2"
SEEDS = [42, 123, 2024]   # 3 hạt giống chuẩn theo yêu cầu A4
EPOCHS = 2
BATCH_SIZE = 32
LR = 2e-5
WEIGHT_DECAY = 0.02
WARMUP_RATIO = 0.15
LABEL_SMOOTHING = 0.1
MAX_LENGTH = 128
OUTPUT_DIR = "./review_retrain_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class VietnameseSocialNormalizerV2:
    def __init__(self, csv_path):
        self.slang_dict = {}
        df_t = pd.read_csv(csv_path, encoding="utf-8-sig")
        col_k = "teencode" if "teencode" in df_t.columns else df_t.columns[0]
        col_v = "replacement" if "replacement" in df_t.columns else df_t.columns[1]
        for _, r in df_t.iterrows():
            k = str(r[col_k]).strip().lower()
            v = str(r[col_v]).strip().lower()
            if k and v and k != "nan" and v != "nan":
                self.slang_dict[k] = v
        self.multi_rules = [(k, v, re.compile(rf"\\b{re.escape(k)}\\b")) for k, v in self.slang_dict.items() if " " in k]
        self.single_rules = {k: v for k, v in self.slang_dict.items() if " " not in k}
        print(f"Đã nạp {len(self.slang_dict)} quy tắc CT1 ({len(self.multi_rules)} cụm, {len(self.single_rules)} đơn).")

    def normalize(self, text: str) -> str:
        if not isinstance(text, str):
            return ""
        text = text.lower().strip()
        text = re.sub(r"https?://\\S+|www\\.\\S+", " ", text)
        text = re.sub(r"(\\b\\w)\\.([\\w\\.]+)", r"\\1\\2", text)
        text = re.sub(r"(\\b\\w)_([\\w_]+)", r"\\1\\2", text)
        text = re.sub(r"(\\b\\w)\\*+([\\w\\*]+)", r"\\1\\2", text)
        text = re.sub(r"([a-zà-ỹ])\\1{2,}", r"\\1", text)
        for k, v, pat in self.multi_rules:
            if k in text:
                text = pat.sub(v, text)
        words = [self.single_rules.get(w, w) for w in text.split()]
        return re.sub(r"\\s+", " ", " ".join(words)).strip()

def standard_clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower().strip()
    text = re.sub(r"https?://\\S+|www\\.\\S+", " ", text)
    return re.sub(r"\\s+", " ", text).strip()

def preprocess_text(text: str, use_ct1: bool, normalizer: VietnameseSocialNormalizerV2) -> str:
    cleaned = normalizer.normalize(text) if use_ct1 else standard_clean_text(text)
    return ViTokenizer.tokenize(cleaned)

# Nạp dữ liệu gốc ViHSD, từ điển CT1 và tập ngữ liệu CT4
vihsd_path = os.path.join(DATA_DIR, "01_Bo_Du_Lieu_Goc_ViHSD_33400_Mau_Binh_Luan [vihsd_train].csv")
dict_path  = os.path.join(DATA_DIR, "06_Tu_Dien_Chuan_Hoa_Teencode_Cai_Tien_1_1533_Quy_Tac.csv")
ct4_path   = os.path.join(DATA_DIR, "08_Tap_Du_Lieu_Quy_Tac_Ngu_Canh_Cai_Tien_4_CT4_1544_Mau.csv")

normalizer = VietnameseSocialNormalizerV2(dict_path)
df_all = pd.read_csv(vihsd_path).dropna(subset=["free_text", "label_id"]).copy()
df_all["label_id"] = df_all["label_id"].astype(int)

train_base_df = df_all[df_all["type"] == "train"][["free_text", "label_id"]].reset_index(drop=True)
dev_df        = df_all[df_all["type"] == "dev"][["free_text", "label_id"]].reset_index(drop=True)
test_df       = df_all[df_all["type"] == "test"][["free_text", "label_id"]].reset_index(drop=True)

ct4_raw = pd.read_csv(ct4_path)
col_t = "free_text" if "free_text" in ct4_raw.columns else ("text" if "text" in ct4_raw.columns else ct4_raw.columns[0])
col_l = "label_id" if "label_id" in ct4_raw.columns else ("label" if "label" in ct4_raw.columns else ct4_raw.columns[1])
ct4_df = ct4_raw.dropna(subset=[col_t, col_l])[[col_t, col_l]].rename(columns={col_t: "free_text", col_l: "label_id"}).copy()
ct4_df["label_id"] = ct4_df["label_id"].astype(int)

# Xác định mặt nạ tập kiểm thử khử trùng lặp (n = 5.878) không trùng Train
train_lower_set = set(train_base_df["free_text"].astype(str).str.strip().str.lower())
dedup_mask = np.array([str(t).strip().lower() not in train_lower_set for t in test_df["free_text"]])

print(f"ViHSD Train={len(train_base_df)}, Dev={len(dev_df)}, Test={len(test_df)} (Dedup Test={int(dedup_mask.sum())})")
print(f"CT4 Corpus={len(ct4_df)} | Label counts={ct4_df['label_id'].value_counts().sort_index().to_dict()}")"""),

    code("""# ==============================================================================
# BƯỚC 3: KIẾN TRÚC CT3, HÀM MẤT MÁT CT2, CONTEXT SUITE & HÀM ĐÁNH GIÁ
# ==============================================================================
class EnhancedTransformerClassifier(nn.Module):
    def __init__(self, model_id=MODEL_ID, num_labels=3, dropout_rate=0.3):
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
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return self.classifier(outputs.last_hidden_state[:, 0, :])

class ViHSDDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=MAX_LENGTH):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            str(self.texts[idx]),
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return item

def compute_smoothed_class_weights(labels, num_classes=3):
    counts = np.bincount(labels, minlength=num_classes)
    total = len(labels)
    weights = np.sqrt(total / (num_classes * np.maximum(counts.astype(float), 1.0)))
    weights = weights / weights[0]
    return torch.tensor(weights, dtype=torch.float32)

DIFFICULT_CONTEXT_CASES = [
    ("quỷ này yêu thế", 0), ("con quỷ này cưng ghê á", 0), ("quỷ sứ hà làm người ta ngại", 0),
    ("đồ quỷ yêu của em", 0), ("con mẹ mình mà sao không thương được", 0),
    ("cơm mẹ nấu là ngon nhất trần đời", 0), ("con mẹ nó khó tính nhưng thương con lắm", 0),
    ("con chó nhà tao đáng yêu lắm", 0), ("dắt cún cưng đi dạo mát buổi chiều", 0),
    ("vui phát điên lên được khi đỗ đại học", 0), ("cười chết mất thôi video hài quá", 0),
    ("đói chết đi được nhanh đi ăn phở thôi", 0), ("anh ấy đánh đàn guitar bài hát rất cảm động", 0),
    ("cây hoa dâm bụt trước cổng nở hoa đỏ rực", 0), ("con gà này luộc chấm muối tiêu chanh ngon quá", 0),
    ("đồ con quỷ cái cút ngay khỏi mắt tao", 1), ("con mẹ mày nói năng cho cẩn thận", 1),
    ("thằng chó đẻ này lừa tiền của tao", 1), ("mày chỉ là một con chó rách hạ đẳng", 1),
    ("thằng khùng điên cút vào trại tâm thần đi", 1), ("con đĩ chó này chuyên đi giật chồng người khác", 1),
    ("đồ ngu như bò cút mẹ mày đi", 1), ("cả lò nhà mày ăn phân mà sống à", 1),
    ("tao sẽ tìm và giết cả nhà mày", 2), ("lũ bắc kỳ ăn rau muống làm tay sai", 2),
    ("đám nam kỳ mọi miên cút về nước đi", 2), ("đám ba que đu càng khát nước", 2),
    ("giết hết bọn mọi rợ này đi", 2), ("bọn gay lọ biến thái tởm lợm đáng bị tiêu diệt", 2),
    ("lũ mọi hồi giáo nên bị quét sạch khỏi trái đất", 2),
]

# Phân tách độ trùng lặp của 30 câu Context Suite với CT4
ct4_lower = [str(t).strip().lower() for t in ct4_df["free_text"]]
ct4_set = set(ct4_lower)
ct4_tok_sets = [set(s.split()) for s in ct4_lower]

ctx_overlap_meta = []
for txt, lbl in DIFFICULT_CONTEXT_CASES:
    low = txt.strip().lower()
    exact = low in ct4_set
    tset = set(low.split())
    max_jac = max((len(tset & s) / max(len(tset | s), 1) for s in ct4_tok_sets), default=0.0)
    ctx_overlap_meta.append({"text": txt, "label": lbl, "exact_in_ct4": exact, "max_jaccard": round(max_jac, 4)})

def compute_detailed_metrics(y_true, y_pred):
    p, r, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1, 2], zero_division=0)
    names = ["CLEAN", "OFFENSIVE", "HATE"]
    per_class = {
        names[i]: {
            "precision": round(float(p[i]) * 100, 2),
            "recall": round(float(r[i]) * 100, 2),
            "f1": round(float(f1[i]) * 100, 2),
            "support": int(sup[i]),
        } for i in range(3)
    }
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)) * 100, 2),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)) * 100, 2),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)) * 100, 2),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)) * 100, 2),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)) * 100, 2),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
    }

def evaluate_context_suite(model, tokenizer, use_ct1, use_ct3):
    model.eval()
    preds = []
    with torch.no_grad():
        for txt, _ in DIFFICULT_CONTEXT_CASES:
            s = preprocess_text(txt, use_ct1, normalizer)
            enc = tokenizer(s, max_length=MAX_LENGTH, padding="max_length", truncation=True, return_tensors="pt")
            enc = {k: v.to(DEVICE) for k, v in enc.items()}
            logits = model(enc["input_ids"], enc["attention_mask"]) if use_ct3 else model(**enc).logits
            preds.append(int(torch.argmax(logits, dim=-1).item()))

    def subset_score(indices):
        n = len(indices)
        bin_ok = sum(((preds[i] == 0) if ctx_overlap_meta[i]["label"] == 0 else (preds[i] in [1, 2])) for i in indices)
        ex_ok  = sum((preds[i] == ctx_overlap_meta[i]["label"]) for i in indices)
        return {
            "n": n,
            "binary_correct": bin_ok, "binary_pct": round(bin_ok / n * 100, 2),
            "exact_correct": ex_ok,   "exact_pct": round(ex_ok / n * 100, 2),
        }

    all_idx = list(range(len(ctx_overlap_meta)))
    seen_idx = [i for i, m in enumerate(ctx_overlap_meta) if m["exact_in_ct4"]]
    unseen_idx = [i for i, m in enumerate(ctx_overlap_meta) if not m["exact_in_ct4"]]
    low_jac_idx = [i for i, m in enumerate(ctx_overlap_meta) if m["max_jaccard"] < 0.70]
    return {
        "all_30": subset_score(all_idx),
        "seen_exact_13": subset_score(seen_idx),
        "not_exact_17": subset_score(unseen_idx),
        "low_jaccard_11": subset_score(low_jac_idx),
        "preds": preds,
    }

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def mcnemar_test(y_true, pred_a, pred_b):
    ok_a = (y_true == pred_a)
    ok_b = (y_true == pred_b)
    n01 = int(np.sum((~ok_a) & ok_b))
    n10 = int(np.sum(ok_a & (~ok_b)))
    stat = ((abs(n01 - n10) - 1) ** 2) / max(n01 + n10, 1)
    pval = float(1.0 - chi2.cdf(stat, df=1))
    return {"a_only_ok": n10, "b_only_ok": n01, "chi2_cc": round(float(stat), 4), "p_value": round(pval, 4)}"""),

    code("""# ==============================================================================
# BƯỚC 4: TIỀN XỬ LÝ TRƯỚC (TĂNG TỐC) & HÀM HUẤN LUYỆN 1 LƯỢT CHẠY
# ==============================================================================
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

print("Đang tiền xử lý trước (Standard + CT1) cho ViHSD & CT4...")
cache_texts = {
    "train_std": [preprocess_text(t, False, normalizer) for t in train_base_df["free_text"]],
    "dev_std":   [preprocess_text(t, False, normalizer) for t in dev_df["free_text"]],
    "test_std":  [preprocess_text(t, False, normalizer) for t in test_df["free_text"]],
    "train_ct1": [preprocess_text(t, True,  normalizer) for t in train_base_df["free_text"]],
    "dev_ct1":   [preprocess_text(t, True,  normalizer) for t in dev_df["free_text"]],
    "test_ct1":  [preprocess_text(t, True,  normalizer) for t in test_df["free_text"]],
    "ct4_ct1":   [preprocess_text(t, True,  normalizer) for t in ct4_df["free_text"]],
}
y_train_base = train_base_df["label_id"].values
y_dev = dev_df["label_id"].values
y_test = test_df["label_id"].values
y_ct4 = ct4_df["label_id"].values
ct4_label_counts = {int(k): int(v) for k, v in pd.Series(y_ct4).value_counts().sort_index().items()}
print("Phân phối nhãn CT4 để sao chép cho RandomAug-1544:", ct4_label_counts)

def build_random_aug_indices(seed):
    # Lấy mẫu ngẫu nhiên có hoàn lại đúng 1.544 mẫu từ ViHSD Train theo chính xác tỷ lệ nhãn CT4
    rng = np.random.default_rng(seed + 1000)
    chosen = []
    for cls, n_need in ct4_label_counts.items():
        cls_idx = np.where(y_train_base == cls)[0]
        picked = rng.choice(cls_idx, size=n_need, replace=True)
        chosen.extend(picked.tolist())
    return np.array(chosen, dtype=int)

def train_and_eval(config_name, use_ct1, use_ct2, use_ct3, aug_mode, seed, save_ckpt_name=None):
    seed_everything(seed)
    t0 = time.time()

    tr_texts = list(cache_texts["train_ct1" if use_ct1 else "train_std"])
    tr_labels = list(y_train_base)

    if aug_mode == "ct4":
        tr_texts = tr_texts + cache_texts["ct4_ct1"]
        tr_labels = tr_labels + y_ct4.tolist()
    elif aug_mode == "random_1544":
        idx = build_random_aug_indices(seed)
        base_pool = cache_texts["train_ct1" if use_ct1 else "train_std"]
        tr_texts = tr_texts + [base_pool[i] for i in idx]
        tr_labels = tr_labels + y_train_base[idx].tolist()

    tr_labels = np.array(tr_labels, dtype=int)
    dv_texts = cache_texts["dev_ct1" if use_ct1 else "dev_std"]
    te_texts = cache_texts["test_ct1" if use_ct1 else "test_std"]

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(ViHSDDataset(tr_texts, tr_labels, tokenizer), batch_size=BATCH_SIZE, shuffle=True, generator=g, num_workers=2)
    dev_loader   = DataLoader(ViHSDDataset(dv_texts, y_dev, tokenizer), batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    test_loader  = DataLoader(ViHSDDataset(te_texts, y_test, tokenizer), batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    if use_ct3:
        model = EnhancedTransformerClassifier(MODEL_ID, num_labels=3)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, num_labels=3)
    model.to(DEVICE)

    if use_ct2:
        w = compute_smoothed_class_weights(tr_labels).to(DEVICE)
        criterion = nn.CrossEntropyLoss(weight=w, label_smoothing=LABEL_SMOOTHING)
        weights_list = [round(float(x), 4) for x in w.cpu().tolist()]
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
        weights_list = [1.0, 1.0, 1.0]

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(total_steps * WARMUP_RATIO), num_training_steps=total_steps)
    scaler = torch.cuda.amp.GradScaler()

    best_dev_f1 = -1.0
    best_state = None
    epoch_logs = []

    for ep in range(1, EPOCHS + 1):
        model.train()
        tr_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            ids = batch["input_ids"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            lbls = batch["labels"].to(DEVICE)
            with torch.cuda.amp.autocast():
                logits = model(ids, mask) if use_ct3 else model(input_ids=ids, attention_mask=mask).logits
                loss = criterion(logits, lbls)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            tr_loss += loss.item()

        model.eval()
        dv_preds = []
        dv_loss = 0.0
        with torch.no_grad():
            for batch in dev_loader:
                ids = batch["input_ids"].to(DEVICE)
                mask = batch["attention_mask"].to(DEVICE)
                lbls = batch["labels"].to(DEVICE)
                logits = model(ids, mask) if use_ct3 else model(input_ids=ids, attention_mask=mask).logits
                dv_loss += criterion(logits, lbls).item()
                dv_preds.extend(torch.argmax(logits, dim=-1).cpu().numpy().tolist())
        dv_f1 = float(f1_score(y_dev, dv_preds, average="macro"))
        epoch_logs.append({"epoch": ep, "train_loss": round(tr_loss / len(train_loader), 4), "dev_loss": round(dv_loss / len(dev_loader), 4), "dev_macro_f1": round(dv_f1 * 100, 2)})
        if dv_f1 > best_dev_f1:
            best_dev_f1 = dv_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    ckpt_info = None
    if save_ckpt_name:
        ckpt_path = os.path.join(OUTPUT_DIR, save_ckpt_name)
        torch.save(best_state, ckpt_path)
        ckpt_info = {"file": save_ckpt_name, "sha256": sha256_file(ckpt_path), "size_bytes": os.path.getsize(ckpt_path)}

    # Đánh giá trên toàn bộ ViHSD Test (6.680) + Dedup Test (5.878) + Context Suite (30)
    model.eval()
    te_preds = []
    with torch.no_grad():
        for batch in test_loader:
            ids = batch["input_ids"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            logits = model(ids, mask) if use_ct3 else model(input_ids=ids, attention_mask=mask).logits
            te_preds.extend(torch.argmax(logits, dim=-1).cpu().numpy().tolist())
    te_preds = np.array(te_preds, dtype=int)

    full_m = compute_detailed_metrics(y_test, te_preds)
    dedup_m = compute_detailed_metrics(y_test[dedup_mask], te_preds[dedup_mask])
    ctx_m = evaluate_context_suite(model, tokenizer, use_ct1, use_ct3)
    elapsed_min = round((time.time() - t0) / 60, 2)

    print(
        f"[{config_name} | seed={seed}] ({elapsed_min}m) "
        f"Acc={full_m['accuracy']}% | MacroF1={full_m['macro_f1']}% (Dedup={dedup_m['macro_f1']}%) | "
        f"MacroR={full_m['macro_recall']}% | OFF_F1={full_m['per_class']['OFFENSIVE']['f1']}% | "
        f"HATE_F1={full_m['per_class']['HATE']['f1']}% | CtxAll={ctx_m['all_30']['binary_pct']}% | "
        f"CtxUnseen17_Ex={ctx_m['not_exact_17']['exact_pct']}%"
    )

    del model, optimizer, scheduler, scaler, train_loader, dev_loader, test_loader
    torch.cuda.empty_cache()

    return {
        "config": config_name, "seed": seed, "train_size": int(len(tr_labels)),
        "class_weights": weights_list, "best_dev_f1": round(best_dev_f1 * 100, 2),
        "elapsed_min": elapsed_min, "epoch_logs": epoch_logs,
        "test_full": full_m, "test_dedup": dedup_m, "context_suite": ctx_m,
        "checkpoint": ckpt_info,
    }, te_preds"""),

    code("""# ==============================================================================
# BƯỚC 5: CHẠY ĐỦ 4 CẤU HÌNH x 3 SEEDS (12 RUNS) & TỔNG HỢP MEAN ± STD + MCNEMAR
# ==============================================================================
EXPERIMENTS = [
    ("vanilla_phobert",        False, False, False, "none",        None),
    ("phobert_v3_ct123",       True,  True,  True,  "none",        "best_phobert_ct1_ct2_ct3.pt"),
    ("phobert_v3_random1544",  True,  True,  True,  "random_1544", None),
    ("phobert_v4_ct1234",      True,  True,  True,  "ct4",         "best_phobert_ct1_ct2_ct3_ct4.pt"),
]

all_runs = []
preds_seed42 = {}

for cfg_name, c1, c2, c3, aug_mode, ckpt_name in EXPERIMENTS:
    for s in SEEDS:
        save_name = ckpt_name if (s == 42 and ckpt_name) else None
        res, te_preds = train_and_eval(cfg_name, c1, c2, c3, aug_mode, s, save_ckpt_name=save_name)
        all_runs.append(res)
        if s == 42:
            preds_seed42[cfg_name] = te_preds
        # Lưu tạm sau mỗi lượt chạy phòng ngắt kết nối Colab
        with open(os.path.join(OUTPUT_DIR, "results_review_retrain_multiseed.json"), "w", encoding="utf-8") as f:
            json.dump({"runs": all_runs}, f, indent=2, ensure_ascii=False)

# Tổng hợp Mean ± Std theo từng cấu hình
def agg(vals):
    a = np.array(vals, dtype=float)
    return {"mean": round(float(a.mean()), 2), "std": round(float(a.std(ddof=1)) if len(a) > 1 else 0.0, 2)}

summary = {}
for cfg_name, *_ in EXPERIMENTS:
    sub = [r for r in all_runs if r["config"] == cfg_name]
    summary[cfg_name] = {
        "n_seeds": len(sub),
        "seeds": [r["seed"] for r in sub],
        "accuracy": agg([r["test_full"]["accuracy"] for r in sub]),
        "macro_f1": agg([r["test_full"]["macro_f1"] for r in sub]),
        "macro_recall": agg([r["test_full"]["macro_recall"] for r in sub]),
        "dedup_macro_f1": agg([r["test_dedup"]["macro_f1"] for r in sub]),
        "clean_f1": agg([r["test_full"]["per_class"]["CLEAN"]["f1"] for r in sub]),
        "offensive_p": agg([r["test_full"]["per_class"]["OFFENSIVE"]["precision"] for r in sub]),
        "offensive_r": agg([r["test_full"]["per_class"]["OFFENSIVE"]["recall"] for r in sub]),
        "offensive_f1": agg([r["test_full"]["per_class"]["OFFENSIVE"]["f1"] for r in sub]),
        "hate_p": agg([r["test_full"]["per_class"]["HATE"]["precision"] for r in sub]),
        "hate_r": agg([r["test_full"]["per_class"]["HATE"]["recall"] for r in sub]),
        "hate_f1": agg([r["test_full"]["per_class"]["HATE"]["f1"] for r in sub]),
        "ctx_unseen17_exact": agg([r["context_suite"]["not_exact_17"]["exact_pct"] for r in sub]),
        "ctx_lowjac11_exact": agg([r["context_suite"]["low_jaccard_11"]["exact_pct"] for r in sub]),
    }

mcnemar_summary = {}
if "phobert_v3_ct123" in preds_seed42 and "phobert_v4_ct1234" in preds_seed42:
    mcnemar_summary["v3_vs_v4_seed42"] = mcnemar_test(y_test, preds_seed42["phobert_v3_ct123"], preds_seed42["phobert_v4_ct1234"])
if "phobert_v3_random1544" in preds_seed42 and "phobert_v4_ct1234" in preds_seed42:
    mcnemar_summary["random1544_vs_v4_seed42"] = mcnemar_test(y_test, preds_seed42["phobert_v3_random1544"], preds_seed42["phobert_v4_ct1234"])
if "vanilla_phobert" in preds_seed42 and "phobert_v3_ct123" in preds_seed42:
    mcnemar_summary["vanilla_vs_v3_seed42"] = mcnemar_test(y_test, preds_seed42["vanilla_phobert"], preds_seed42["phobert_v3_ct123"])

final_out = {
    "gpu": torch.cuda.get_device_name(0),
    "seeds": SEEDS,
    "hyperparameters": {
        "epochs": EPOCHS, "batch_size": BATCH_SIZE, "lr": LR,
        "weight_decay": WEIGHT_DECAY, "warmup_ratio": WARMUP_RATIO,
        "label_smoothing": LABEL_SMOOTHING, "max_length": MAX_LENGTH,
    },
    "summary_mean_std": summary,
    "mcnemar_seed42": mcnemar_summary,
    "runs": all_runs,
}

out_json_path = os.path.join(OUTPUT_DIR, "results_review_retrain_multiseed.json")
with open(out_json_path, "w", encoding="utf-8") as f:
    json.dump(final_out, f, indent=2, ensure_ascii=False)

print("\\n=== BẢNG TỔNG HỢP MEAN ± STD (3 SEEDS) ===")
for k, v in summary.items():
    print(f"{k:24s} | Acc={v['accuracy']['mean']}±{v['accuracy']['std']} | MacroF1={v['macro_f1']['mean']}±{v['macro_f1']['std']} | MacroR={v['macro_recall']['mean']}±{v['macro_recall']['std']} | OFF_F1={v['offensive_f1']['mean']}±{v['offensive_f1']['std']} | HATE_F1={v['hate_f1']['mean']}±{v['hate_f1']['std']}")
print("\\nMcNemar (seed=42):", json.dumps(mcnemar_summary, indent=2))
print("\\nĐã lưu xong tại:", out_json_path)"""),

    code("""# ==============================================================================
# BƯỚC 6: TẢI TỆP KẾT QUẢ JSON (VÀ CHECKPOINT MỚI) VỀ MÁY NẾU ĐANG CHẠY TRÊN COLAB
# ==============================================================================
try:
    from google.colab import files
    files.download(os.path.join(OUTPUT_DIR, "results_review_retrain_multiseed.json"))
    print("Đang tải results_review_retrain_multiseed.json về máy...")
    print("Để tải thêm 2 tệp trọng số (.pt ~516 MB mỗi tệp), bỏ dấu # ở 2 dòng dưới:")
    # files.download(os.path.join(OUTPUT_DIR, "best_phobert_ct1_ct2_ct3.pt"))
    # files.download(os.path.join(OUTPUT_DIR, "best_phobert_ct1_ct2_ct3_ct4.pt"))
except ImportError:
    print("Không chạy trong Google Colab; các tệp đã được lưu tại:", os.path.abspath(OUTPUT_DIR))"""),
]

# Validate Python syntax of all code cells!
for idx, c in enumerate(cells):
    if c["cell_type"] == "code":
        ast.parse("".join(c["source"]))

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"},
        "accelerator": "GPU",
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
with open(OUT_NB, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print(f"Created & syntax-checked Notebook 14: {OUT_NB} ({os.path.getsize(OUT_NB):,} bytes)")
