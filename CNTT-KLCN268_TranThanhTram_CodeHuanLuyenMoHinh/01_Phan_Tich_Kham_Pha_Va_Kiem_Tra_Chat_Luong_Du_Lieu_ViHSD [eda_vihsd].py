# -*- coding: utf-8 -*-
"""
=================================================================
PHÂN TÍCH KHÁM PHÁ DỮ LIỆU (EDA) - BỘ DỮ LIỆU ViHSD
Tải trực tiếp từ GitHub raw (không cần HuggingFace token)
=================================================================
"""
import sys, os, json, re, urllib.request
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

# ============================================================
# 1. TẢI DỮ LIỆU TỪ GITHUB
# ============================================================
print("=" * 70)
print("BƯỚC 1: TẢI BỘ DỮ LIỆU ViHSD")
print("=" * 70)

# Thử nhiều nguồn khác nhau
urls = {
    'train': [
        'https://raw.githubusercontent.com/sonlam1102/vihsd/main/data/train.csv',
        'https://raw.githubusercontent.com/sonlam1102/vihsd/master/data/train.csv',
    ],
    'dev': [
        'https://raw.githubusercontent.com/sonlam1102/vihsd/main/data/dev.csv',
        'https://raw.githubusercontent.com/sonlam1102/vihsd/master/data/dev.csv',
    ],
    'test': [
        'https://raw.githubusercontent.com/sonlam1102/vihsd/main/data/test.csv',
        'https://raw.githubusercontent.com/sonlam1102/vihsd/master/data/test.csv',
    ]
}

dfs = {}
for split_name, url_list in urls.items():
    csv_path = os.path.join(OUTPUT_DIR, f'vihsd_{split_name}.csv')
    downloaded = False
    for url in url_list:
        try:
            print(f"  Đang tải {split_name} từ {url}...")
            urllib.request.urlretrieve(url, csv_path)
            df = pd.read_csv(csv_path, encoding='utf-8')
            if len(df) > 0:
                dfs[split_name] = df
                print(f"  ✅ {split_name}: {len(df)} mẫu | Cột: {list(df.columns)}")
                downloaded = True
                break
        except Exception as e:
            print(f"  ⚠️ Không tải được từ URL trên: {e}")
    if not downloaded:
        print(f"  ❌ Không tải được tập {split_name} từ bất kỳ nguồn nào.")

if not dfs:
    print("\n❌ Không tải được dataset. Thử tải từ HuggingFace datasets CLI...")
    # Fallback: try pip install + datasets
    try:
        from datasets import load_dataset
        # Try alternative public repos
        for repo in ['visolex/ViHSD', 'phusinhngoc/ViHSD']:
            try:
                dataset = load_dataset(repo)
                for split in dataset:
                    dfs[split] = dataset[split].to_pandas()
                    csv_path = os.path.join(OUTPUT_DIR, f'vihsd_{split}.csv')
                    dfs[split].to_csv(csv_path, index=False, encoding='utf-8-sig')
                print(f"  ✅ Tải thành công từ {repo}")
                break
            except:
                continue
    except:
        pass

if not dfs:
    print("❌ KHÔNG THỂ TẢI DATASET. Vui lòng tải thủ công từ:")
    print("   https://huggingface.co/datasets/uitnlp/vihsd")
    print("   và đặt file train.csv, dev.csv, test.csv vào thư mục 02_Du_Lieu_Nghien_Cuu/")
    sys.exit(1)

# ============================================================
# 2. CHUẨN BỊ DATAFRAME
# ============================================================
print("\n" + "=" * 70)
print("BƯỚC 2: CHUẨN BỊ VÀ CHUẨN HÓA DATAFRAME")
print("=" * 70)

# Xác định tên cột
sample_df = list(dfs.values())[0]
print(f"  Các cột hiện có: {list(sample_df.columns)}")
print(f"  5 dòng đầu:")
print(sample_df.head().to_string())

# Tìm cột text và label
text_col = None
label_col = None
for c in sample_df.columns:
    cl = c.lower()
    if any(k in cl for k in ['free_text', 'text', 'comment', 'sentence', 'content']):
        text_col = c
    if any(k in cl for k in ['label_id', 'label', 'class']):
        label_col = c

# Fallback
if text_col is None:
    for c in sample_df.columns:
        if sample_df[c].dtype == 'object':
            text_col = c
            break
if label_col is None:
    for c in sample_df.columns:
        if c != text_col and sample_df[c].dtype in ['int64', 'int32', 'float64']:
            label_col = c
            break

print(f"\n  → Cột văn bản: '{text_col}'")
print(f"  → Cột nhãn:   '{label_col}'")

# Gộp tất cả thành 1 DF
all_parts = []
for split_name, df in dfs.items():
    df_copy = df.copy()
    df_copy['split'] = split_name
    all_parts.append(df_copy)
df_all = pd.concat(all_parts, ignore_index=True)
print(f"\n  Tổng số mẫu toàn bộ dataset: {len(df_all)}")

# ============================================================
# 3. KIỂM TRA CHẤT LƯỢNG DỮ LIỆU
# ============================================================
print("\n" + "=" * 70)
print("BƯỚC 3: KIỂM TRA CHẤT LƯỢNG DỮ LIỆU")
print("=" * 70)

report = {}

# 3.1. Missing values
print("\n--- 3.1. Kiểm tra dữ liệu thiếu (Missing Values) ---")
missing_text = df_all[text_col].isna().sum()
missing_label = df_all[label_col].isna().sum()
empty_text = (df_all[text_col].astype(str).str.strip() == '').sum()
print(f"  Số mẫu thiếu cột văn bản (NaN):  {missing_text}")
print(f"  Số mẫu thiếu cột nhãn (NaN):     {missing_label}")
print(f"  Số mẫu có văn bản rỗng (empty):  {empty_text}")
report['missing_text'] = int(missing_text)
report['missing_label'] = int(missing_label)
report['empty_text'] = int(empty_text)

# 3.2. Duplicates
print("\n--- 3.2. Kiểm tra dữ liệu trùng lặp (Duplicates) ---")
dup_text_only = df_all.duplicated(subset=[text_col], keep=False).sum()
dup_exact = df_all.duplicated(subset=[text_col], keep='first').sum()
# Trùng lặp xuyên split (cùng text nhưng nằm ở Train và Test)
cross_split_dup = 0
if 'train' in dfs and 'test' in dfs:
    train_texts = set(dfs['train'][text_col].astype(str).str.strip())
    test_texts = set(dfs['test'][text_col].astype(str).str.strip())
    cross_split_dup = len(train_texts & test_texts)

print(f"  Tổng dòng có văn bản xuất hiện > 1 lần:       {dup_text_only}")
print(f"  Số mẫu trùng lặp cần loại bỏ (giữ 1, bỏ dư): {dup_exact}")
print(f"  Số câu trùng giữa tập Train và Test:           {cross_split_dup}")
report['dup_text_total_involved'] = int(dup_text_only)
report['dup_to_remove'] = int(dup_exact)
report['cross_split_dup_train_test'] = int(cross_split_dup)

# Lưu mẫu trùng
if dup_exact > 0:
    dup_samples = df_all[df_all.duplicated(subset=[text_col], keep=False)].sort_values(text_col).head(20)
    dup_samples.to_csv(os.path.join(OUTPUT_DIR, 'duplicate_samples.csv'), index=False, encoding='utf-8-sig')
    print(f"  💾 Đã lưu mẫu trùng lặp vào duplicate_samples.csv")

# 3.3. Invalid data
print("\n--- 3.3. Kiểm tra dữ liệu không hợp lệ ---")
df_all['text_str'] = df_all[text_col].astype(str).str.strip()
df_all['word_count'] = df_all['text_str'].str.split().str.len()

too_short = (df_all['word_count'] < 3).sum()
only_special = df_all['text_str'].apply(lambda x: bool(re.fullmatch(r'[^a-zA-ZÀ-ỹ0-9]*', x))).sum()
too_long = (df_all['word_count'] > 500).sum()
valid_labels = {0, 1, 2}
invalid_labels = (~df_all[label_col].isin(valid_labels)).sum()

print(f"  Số mẫu quá ngắn (< 3 từ):               {too_short}")
print(f"  Số mẫu chỉ chứa ký tự đặc biệt:         {only_special}")
print(f"  Số mẫu quá dài (> 500 từ):               {too_long}")
print(f"  Số mẫu có nhãn ngoài phạm vi (0,1,2):   {invalid_labels}")
report['too_short'] = int(too_short)
report['only_special_chars'] = int(only_special)
report['too_long'] = int(too_long)
report['invalid_labels'] = int(invalid_labels)

if too_short > 0:
    short_df = df_all[df_all['word_count'] < 3][[text_col, label_col, 'split', 'word_count']].head(30)
    short_df.to_csv(os.path.join(OUTPUT_DIR, 'short_samples.csv'), index=False, encoding='utf-8-sig')
    print(f"  💾 Đã lưu mẫu quá ngắn vào short_samples.csv")

# ============================================================
# 4. THỐNG KÊ PHÂN BỐ NHÃN
# ============================================================
print("\n" + "=" * 70)
print("BƯỚC 4: THỐNG KÊ PHÂN BỐ NHÃN")
print("=" * 70)

label_names = {0: 'CLEAN (Sạch)', 1: 'OFFENSIVE (Phản cảm)', 2: 'HATE (Thù ghét)'}
total = len(df_all)
label_stats = {}

print("\n--- Phân bố nhãn toàn bộ dataset ---")
for label_id in sorted(df_all[label_col].unique()):
    count = (df_all[label_col] == label_id).sum()
    pct = count / total * 100
    name = label_names.get(int(label_id), f'Unknown({label_id})')
    print(f"  Nhãn {int(label_id)} - {name}: {count:,} mẫu ({pct:.2f}%)")
    label_stats[str(int(label_id))] = {'name': name, 'count': int(count), 'percent': round(pct, 2)}

report['total_samples'] = int(total)
report['label_distribution'] = label_stats

print("\n--- Phân bố nhãn theo từng split ---")
split_stats = {}
for split_name in dfs:
    df_s = dfs[split_name]
    st = len(df_s)
    print(f"\n  [{split_name.upper()}] - Tổng: {st:,} mẫu")
    split_info = {'total': int(st), 'labels': {}}
    for label_id in sorted(df_s[label_col].unique()):
        count = (df_s[label_col] == label_id).sum()
        pct = count / st * 100
        name = label_names.get(int(label_id), f'Unknown({label_id})')
        print(f"    Nhãn {int(label_id)} - {name}: {count:,} mẫu ({pct:.2f}%)")
        split_info['labels'][str(int(label_id))] = {'count': int(count), 'percent': round(pct, 2)}
    split_stats[split_name] = split_info
report['split_distribution'] = split_stats

# ============================================================
# 5. THỐNG KÊ ĐỘ DÀI VĂN BẢN
# ============================================================
print("\n" + "=" * 70)
print("BƯỚC 5: THỐNG KÊ ĐỘ DÀI VĂN BẢN")
print("=" * 70)

ws = df_all['word_count'].describe()
pct80 = (df_all['word_count'] <= 80).sum() / total * 100
pct128 = (df_all['word_count'] <= 128).sum() / total * 100
pct256 = (df_all['word_count'] <= 256).sum() / total * 100

print(f"  Số từ trung bình:     {ws['mean']:.2f}")
print(f"  Số từ trung vị:       {ws['50%']:.1f}")
print(f"  Số từ tối thiểu:      {ws['min']:.0f}")
print(f"  Số từ tối đa:         {ws['max']:.0f}")
print(f"  Độ lệch chuẩn:        {ws['std']:.2f}")
print(f"  % mẫu ≤ 80 từ:        {pct80:.2f}%")
print(f"  % mẫu ≤ 128 từ:       {pct128:.2f}%")
print(f"  % mẫu ≤ 256 từ:       {pct256:.2f}%")

report['text_length'] = {
    'mean_words': round(float(ws['mean']), 2),
    'median_words': round(float(ws['50%']), 1),
    'min_words': int(ws['min']),
    'max_words': int(ws['max']),
    'std_words': round(float(ws['std']), 2),
    'pct_under_80': round(pct80, 2),
    'pct_under_128': round(pct128, 2),
    'pct_under_256': round(pct256, 2)
}

print("\n--- Độ dài trung bình theo nhãn ---")
for label_id in sorted(df_all[label_col].unique()):
    subset = df_all[df_all[label_col] == label_id]
    name = label_names.get(int(label_id), f'Unknown')
    print(f"  Nhãn {int(label_id)} - {name}: TB {subset['word_count'].mean():.2f} từ | Trung vị {subset['word_count'].median():.1f} từ")

# ============================================================
# 6. LƯU BÁO CÁO
# ============================================================
report_path = os.path.join(OUTPUT_DIR, 'eda_report.json')
with open(report_path, 'w', encoding='utf-8') as f:
    json.dump(report, f, ensure_ascii=False, indent=2)

# Tạo báo cáo TXT dạng text dễ đọc
txt_path = os.path.join(OUTPUT_DIR, 'eda_report.txt')
with open(txt_path, 'w', encoding='utf-8') as f:
    f.write("BÁO CÁO PHÂN TÍCH KHÁM PHÁ DỮ LIỆU (EDA) - BỘ DỮ LIỆU ViHSD\n")
    f.write("=" * 70 + "\n\n")
    f.write(f"Tổng số mẫu: {report['total_samples']:,}\n\n")
    f.write("1. KIỂM TRA CHẤT LƯỢNG DỮ LIỆU\n")
    f.write(f"   - Mẫu thiếu văn bản (NaN): {report['missing_text']}\n")
    f.write(f"   - Mẫu thiếu nhãn (NaN): {report['missing_label']}\n")
    f.write(f"   - Mẫu văn bản rỗng: {report['empty_text']}\n")
    f.write(f"   - Mẫu trùng lặp cần loại: {report['dup_to_remove']}\n")
    f.write(f"   - Trùng lặp xuyên Train-Test: {report['cross_split_dup_train_test']}\n")
    f.write(f"   - Mẫu quá ngắn (<3 từ): {report['too_short']}\n")
    f.write(f"   - Mẫu chỉ ký tự đặc biệt: {report['only_special_chars']}\n")
    f.write(f"   - Mẫu quá dài (>500 từ): {report['too_long']}\n")
    f.write(f"   - Nhãn ngoài phạm vi: {report['invalid_labels']}\n")
    f.write("\n2. PHÂN BỐ NHÃN\n")
    for lid, info in report['label_distribution'].items():
        f.write(f"   - {info['name']}: {info['count']:,} mẫu ({info['percent']}%)\n")
    f.write("\n3. THỐNG KÊ ĐỘ DÀI VĂN BẢN\n")
    tl = report['text_length']
    f.write(f"   - Trung bình: {tl['mean_words']} từ/câu\n")
    f.write(f"   - Trung vị: {tl['median_words']} từ/câu\n")
    f.write(f"   - Min: {tl['min_words']} từ | Max: {tl['max_words']} từ\n")
    f.write(f"   - % mẫu ≤ 80 từ: {tl['pct_under_80']}%\n")
    f.write(f"   - % mẫu ≤ 128 từ: {tl['pct_under_128']}%\n")
    f.write(f"   - % mẫu ≤ 256 từ: {tl['pct_under_256']}%\n")

print("\n" + "=" * 70)
print(f"✅ HOÀN THÀNH! Toàn bộ kết quả đã lưu vào: {OUTPUT_DIR}")
print(f"   📊 eda_report.json  - Báo cáo dạng JSON")
print(f"   📄 eda_report.txt   - Báo cáo dạng text dễ đọc")
print(f"   📁 vihsd_*.csv      - Dữ liệu gốc các tập")
print("=" * 70)
