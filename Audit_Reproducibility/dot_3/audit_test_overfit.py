import os, json, csv

root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
data_dir = os.path.join(root, "CNTT-KLCN268_TranThanhTram_TongHopDuLieu")
code_dir = os.path.join(root, "CNTT-KLCN268_TranThanhTram_CodeHuanLuyenMoHinh")

print("=== 1. CT4 OVERLAP WITH TRAIN / DEV / TEST ===")
with open(os.path.join(data_dir, "08_Tap_Du_Lieu_Quy_Tac_Ngu_Canh_Cai_Tien_4_CT4_1544_Mau.csv"), encoding="utf-8-sig") as f:
    r = csv.DictReader(f)
    print("CT4 cols:", r.fieldnames)
    ct4_rows = list(r)
col_txt = r.fieldnames[0]
ct4_norm = [str(x[col_txt]).strip().lower() for x in ct4_rows if str(x[col_txt]).strip()]

tr, dv, te = [], [], []
with open(os.path.join(data_dir, "01_Bo_Du_Lieu_Goc_ViHSD_33400_Mau_Binh_Luan [vihsd_train].csv"), encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        txt = (row.get("free_text") or "").strip()
        if not txt:
            continue
        t = row["type"].strip().lower()
        if t == "train":
            tr.append(txt.lower())
        elif t == "dev":
            dv.append(txt.lower())
        elif t == "test":
            te.append(txt.lower())

s_tr, s_dv, s_te, s_ct4 = set(tr), set(dv), set(te), set(ct4_norm)
print(f"Counts: train={len(tr)}, dev={len(dv)}, test={len(te)}, ct4={len(ct4_norm)}")
print(f"CT4 exact in Test:  {sum(x in s_te for x in ct4_norm)} rows ({len(s_ct4 & s_te)} unique) -> {list(s_ct4 & s_te)[:10]}")
print(f"CT4 exact in Dev:   {sum(x in s_dv for x in ct4_norm)} rows ({len(s_ct4 & s_dv)} unique) -> {list(s_ct4 & s_dv)[:10]}")
print(f"CT4 exact in Train: {sum(x in s_tr for x in ct4_norm)} rows ({len(s_ct4 & s_tr)} unique) -> {list(s_ct4 & s_tr)[:10]}")
print(f"Test rows in Train: {sum(x in s_tr for x in te)} | Test rows in Dev: {sum(x in s_dv for x in te)} | Test rows in Train|Dev: {sum(x in (s_tr|s_dv) for x in te)}")

print("\n=== 2. DEV vs TEST F1 ACROSS ALL JSON LOGS (11, 13, 14) ===")
j11 = json.load(open(os.path.join(data_dir, "11_Ket_Qua_4_Mo_Hinh_Transformer_Goc_Tap_Day_Du_24048_Mau.json")))
print("-- JSON 11 (Baselines 24k) --")
for m in j11:
    eh = m.get("epoch_history", [])
    last = eh[-1] if eh else {}
    mn = m["model_name"]
    bd = m.get("best_dev_f1", 0) * 100
    tf = m["f1_macro"] * 100
    print(f"  {mn:8s} | dev_f1={bd:5.2f}% | test_f1={tf:5.2f}% | dev-test={bd-tf:+5.2f} | tr_loss={last.get('train_loss')} dv_loss={last.get('dev_loss')} gap={last.get('gap')}")

j13 = json.load(open(os.path.join(data_dir, "13_Ket_Qua_Tong_Hop_28_To_Hop_Cai_Tien_Va_Mo_Hinh_Tot_Nhat_PhoBERT_v4.json")))
print("\n-- JSON 13 (results count:", len(j13.get("results", [])), ") --")
for item in j13.get("results", []):
    eh = item.get("epoch_history", [])
    best_dv = max((e.get("dev_f1", 0) for e in eh), default=item.get("best_dev_f1", 0))
    last = eh[-1] if eh else {}
    tf1 = item.get("f1_macro", 0)
    if tf1 <= 1.0: tf1 *= 100
    if best_dv <= 1.0: best_dv *= 100
    mn = item.get("model_name", "?")
    ck = item.get("combo_key", "?")
    print(f"  {mn:8s} {ck:16s} | dev_f1={best_dv:5.2f}% | test_f1={tf1:5.2f}% | dev-test={best_dv-tf1:+5.2f} | tr={last.get('train_loss')} dv={last.get('dev_loss')} gap={last.get('gap')} | saved={item.get('saved_checkpoint')}")

j14 = json.load(open(os.path.join(data_dir, "14_Ket_Qua_Chi_Tiet_16_To_Hop_Cai_Tien_4_CT4_Bo_Sung_Ngu_Canh_Tren_4_Mo_Hinh.json")))
print("\n-- JSON 14 (Phase 2 CT4 16 combos) --")
for item in j14:
    eh = item.get("epoch_history", [])
    best_dv = max((e.get("dev_f1", 0) for e in eh), default=0) * 100
    last = eh[-1] if eh else {}
    tf1 = item["f1_macro"] * 100
    mn = item["model_name"]
    ck = item["combo_key"]
    print(f"  {mn:8s} {ck:16s} | dev_f1={best_dv:5.2f}% | test_f1={tf1:5.2f}% | dev-test={best_dv-tf1:+5.2f} | tr={last.get('train_loss')} dv={last.get('dev_loss')} gap={last.get('gap')} | saved={item.get('saved_checkpoint')}")

print("\n=== 3. CHECK SAVE CONDITION IN 09, 10, 11, 12, 13 ===")
for fn in sorted(os.listdir(code_dir)):
    if not any(fn.startswith(p) for p in ["08_", "09_", "10_", "11_", "12_", "13_"]):
        continue
    p = os.path.join(code_dir, fn)
    if fn.endswith(".ipynb"):
        nb = json.load(open(p))
        src = "\n".join("".join(c.get("source", [])) for c in nb.get("cells", []) if c.get("cell_type") == "code")
    else:
        src = open(p, errors="ignore").read()
    print(f"\n--- {fn} ---")
    for i, line in enumerate(src.splitlines(), 1):
        low = line.lower()
        if any(k in low for k in ["is_improved", "baseline_f1", "saved_checkpoint", "best_dev", "test_f1", "torch.save", "dev_loader", "test_loader", "f1_macro"]):
            if any(k in low for k in ["if ", "save", "is_improved", "best_dev", "eval"]):
                print(f"  L{i}: {line.strip()[:150]}")
