# -*- coding: utf-8 -*-
"""
Regenerate all 5 grayscale academic figures (BOTH Vietnamese and English)
at MUCH larger effective readability: tighter widths, taller aspect ratios,
2-row layout for Architecture (Fig 1), stacked vertical layout for EDA (Fig 2),
and 1.4x-1.8x larger Times New Roman labels throughout.
"""

import os
import math
from PIL import Image, ImageDraw, ImageFont

_SELF_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_VI = os.path.join(_SELF_DIR, "figures")
OUT_EN = os.path.join(_SELF_DIR, "figures_en")
OUT_OL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures_overleaf")
for d in (OUT_VI, OUT_EN, OUT_OL):
    os.makedirs(d, exist_ok=True)

FONT_REG = "/System/Library/Fonts/Supplemental/Times New Roman.ttf"
FONT_BOLD = "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf"
FONT_ITAL = "/System/Library/Fonts/Supplemental/Times New Roman Italic.ttf"

BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GRAY_DARK = (55, 55, 55)
GRAY_MID = (125, 125, 125)
GRAY_LIGHT = (200, 200, 200)
GRAY_VLIGHT = (238, 238, 238)


def fnt(path, size):
    return ImageFont.truetype(path, size)


def draw_centered_text(draw, box, text, font, fill=BLACK, line_gap=8):
    x1, y1, x2, y2 = box
    lines = text.split("\n")
    heights, widths = [], []
    for ln in lines:
        bb = draw.textbbox((0, 0), ln, font=font)
        widths.append(bb[2] - bb[0])
        heights.append(bb[3] - bb[1])
    total_h = sum(heights) + line_gap * (len(lines) - 1)
    cy = (y1 + y2 - total_h) / 2
    for ln, w, h in zip(lines, widths, heights):
        cx = (x1 + x2 - w) / 2
        draw.text((cx, cy), ln, font=font, fill=fill)
        cy += h + line_gap


def draw_arrow(draw, x1, y1, x2, y2, width=5, head=22, fill=BLACK):
    draw.line([(x1, y1), (x2, y2)], fill=fill, width=width)
    ang = math.atan2(y2 - y1, x2 - x1)
    lx = x2 - head * math.cos(ang - 0.42)
    ly = y2 - head * math.sin(ang - 0.42)
    rx = x2 - head * math.cos(ang + 0.42)
    ry = y2 - head * math.sin(ang + 0.42)
    draw.polygon([(x2, y2), (lx, ly), (rx, ry)], fill=fill)


def draw_hatched_bar(draw, x1, y1, x2, y2, fill=WHITE, hatch=None, outline=BLACK, width=4, spacing=20):
    draw.rectangle([x1, y1, x2, y2], fill=fill, outline=outline, width=width)
    if hatch == "diag":
        w, h = int(x2 - x1), int(y2 - y1)
        if w <= 2 or h <= 2:
            return
        for offset in range(-h, w + h, spacing):
            px1, py1, px2, py2 = x1 + offset, y2, x1 + offset + h, y1
            pts = []
            for t_i in range(200):
                t = t_i / 199.0
                px = px1 + (px2 - px1) * t
                py = py1 + (py2 - py1) * t
                if x1 + 1 <= px <= x2 - 1 and y1 + 1 <= py <= y2 - 1:
                    pts.append((px, py))
            if len(pts) >= 2:
                draw.line([pts[0], pts[-1]], fill=BLACK, width=3)


def save_img(img, lang, base_name):
    out = img.resize((img.size[0] // 2, img.size[1] // 2), Image.Resampling.LANCZOS)
    if lang == "vi":
        p = os.path.join(OUT_VI, f"{base_name}.png")
        out.save(p, dpi=(300, 300))
        print("Saved:", p, out.size)
    else:
        for d in (OUT_EN, OUT_OL):
            p = os.path.join(d, f"{base_name}_en.png")
            out.save(p, dpi=(300, 300))
            print("Saved:", p, out.size)


# =============================================================================
# FIG 1: 2-ROW SNAKE ARCHITECTURE (MUCH LARGER BOXES & TEXT!)
# =============================================================================
def make_fig1(lang):
    W, H = 2600, 1780
    img = Image.new("RGB", (W, H), WHITE)
    d = ImageDraw.Draw(img)

    ft_title = fnt(FONT_BOLD, 46)
    ft_box_t = fnt(FONT_BOLD, 39)
    ft_body = fnt(FONT_REG, 33)
    ft_tag = fnt(FONT_BOLD, 32)
    ft_small = fnt(FONT_ITAL, 30)

    if lang == "vi":
        hdr = "Kiến trúc tổng thể khung học sâu đề xuất (PhoBERT-v4)"
        r1 = [
            (70, 185, 760, 680, WHITE, "1. Đầu vào (Raw Text)",
             "Bình luận thô mạng xã hội\ntiếng Việt (teencode, tiếng lóng,\nchữ kéo dài, ký tự chèn né lọc)", None),
            (890, 185, 1690, 680, GRAY_VLIGHT, "2. Chuẩn hóa & Tách từ",
             "Bỏ URL & nén chữ lặp (nguuuu → ngu)\nKhử né lọc (đ.é.o → đéo, b.ắ.c k.ỳ)\nÁnh xạ từ điển 1.533 quy tắc\nTách từ ghép PyVi / BPE", "CT1"),
            (1820, 185, 2530, 680, WHITE, "3. PhoBERT-base-v2",
             "12 tầng Transformer (d=768, h=12)\n64.000 BPE subwords tiếng Việt\nmax_length = 128 (~135,0M tham số)\nTrích xuất vector h_CLS (768 chiều)", None),
        ]
        # Bottom row flows RIGHT -> LEFT from PhoBERT down to CT3 -> Softmax -> Output
        r2 = [
            (1820, 810, 2530, 1280, GRAY_VLIGHT, "4. Deep Classification Head",
             "Dropout(0,3) → Linear(768→256)\n→ GELU → LayerNorm(256)\n→ Dropout(0,2) → Linear(256→3)\n(+198.147 tham số ≈ 0,147%)", "CT3"),
            (890, 810, 1690, 1280, WHITE, "5. Softmax & Dự đoán",
             "Phân phối xác suất 3 lớp:\np = Softmax(z)\n0: CLEAN (An toàn)\n1: OFFENSIVE  |  2: HATE", None),
            (70, 810, 760, 1280, GRAY_VLIGHT, "6. Suy luận thực tế",
             "Chốt nhãn bằng Argmax(p)\nĐộ trễ: 34,3 ms/câu (bs=1, CPU M2)\nBatch-32: 15,1 ms/câu (~66 câu/s)\nTích hợp kiểm duyệt & ghi log", None),
        ]
        train_lbl = "GIAI ĐOẠN HUẤN LUYỆN"
        ct4_txt = "Tăng cường dữ liệu nhận thức ngữ cảnh ngữ dụng\nViHSD Train (24.046 hợp lệ) + Context Rules (1.544) = 25.590 mẫu\nBổ sung ngữ cảnh thân mật/nhạy cảm (tỷ lệ 6,03%)"
        ct2_txt = "Smoothed Class-Weighted Cross-Entropy Loss\nTrọng số căn bậc hai: w' = [1,00; 3,52; 2,79] (CT4: [1,00; 3,57; 2,87])\nLabel Smoothing ε = 0,1 | AdamW (lr = 2e-5, Linear Warmup 15%)"
        note = "Ghi chú: CT1 và CT3 vận hành trong cả huấn luyện lẫn suy luận; CT2 và CT4 chỉ tác động trong lúc huấn luyện."
    else:
        hdr = "Overall Architecture of the Proposed Framework (PhoBERT-v4)"
        r1 = [
            (70, 185, 760, 680, WHITE, "1. Input (Raw Comment)",
             "Raw Vietnamese social media\ncomments (teencode, slang,\nelongated chars, obfuscation)", None),
            (890, 185, 1690, 680, GRAY_VLIGHT, "2. Social Text Normalizer",
             "Strip URLs & compress repeats\nDe-obfuscate (đ.é.o → đéo)\n1,533-rule mapping dictionary\nPyVi word segmentation / BPE", "CT1"),
            (1820, 185, 2530, 680, WHITE, "3. PhoBERT-base-v2",
             "12 Transformer layers (d=768, h=12)\n64,000 Vietnamese BPE subwords\nmax_length = 128 (~135.0M params)\nExtract h_CLS vector (768-d)", None),
        ]
        r2 = [
            (1820, 810, 2530, 1280, GRAY_VLIGHT, "4. Deep Classification Head",
             "Dropout(0.3) → Linear(768→256)\n→ GELU → LayerNorm(256)\n→ Dropout(0.2) → Linear(256→3)\n(+198,147 params ≈ 0.147%)", "CT3"),
            (890, 810, 1690, 1280, WHITE, "5. Softmax & Prediction",
             "3-class probability vector:\np = Softmax(z)\n0: CLEAN (Safe)\n1: OFFENSIVE  |  2: HATE", None),
            (70, 810, 760, 1280, GRAY_VLIGHT, "6. Live Inference",
             "Final label via Argmax(p)\nLatency: 34.3 ms/comment (bs=1, M2)\nBatch-32: 15.1 ms/comment (~66/s)\nModeration UI & SQLite log", None),
        ]
        train_lbl = "TRAINING PHASE ONLY"
        ct4_txt = "Pragmatic Context-Aware Data Augmentation\nViHSD Train (24,046 valid) + Context Rules (1,544) = 25,590 samples\nAdds benign/sensitive pragmatic examples (6.03% ratio)"
        ct2_txt = "Smoothed Class-Weighted Cross-Entropy Loss\nSqrt weights: w' = [1.00, 3.52, 2.79] (CT4: [1.00, 3.57, 2.87])\nLabel Smoothing ε = 0.1 | AdamW (lr = 2e-5, Linear Warmup 15%)"
        note = "Note: CT1 and CT3 run during both training and inference; CT2 and CT4 act solely during training."

    d.text((70, 38), hdr, font=ft_title, fill=BLACK)
    d.line([(70, 102), (W - 70, 102)], fill=BLACK, width=4)

    for box_list in (r1, r2):
        for x1, y1, x2, y2, bg, title, body, badge in box_list:
            d.rectangle([x1, y1, x2, y2], fill=bg, outline=BLACK, width=5)
            d.rectangle([x1, y1, x2, y1 + 100], fill=WHITE if bg == GRAY_VLIGHT else GRAY_VLIGHT, outline=BLACK, width=4)
            draw_centered_text(d, (x1 + 12, y1 + 6, x2 - 12, y1 + 96), title, ft_box_t)
            draw_centered_text(d, (x1 + 20, y1 + 114, x2 - 20, y2 - 14), body, ft_body, line_gap=14)
            if badge:
                d.rectangle([x1, y1 - 52, x1 + 126, y1], fill=BLACK)
                draw_centered_text(d, (x1, y1 - 52, x1 + 126, y1), badge, ft_tag, fill=WHITE)

    # Arrows row 1 (left -> right)
    draw_arrow(d, 764, 432, 886, 432, width=7, head=28)
    draw_arrow(d, 1694, 432, 1816, 432, width=7, head=28)
    # Vertical down arrow from PhoBERT (3) to Deep Head (4) — leave room above CT3 badge? Shift arrow to right side x=2280
    draw_arrow(d, 2280, 684, 2280, 806, width=7, head=28)
    # Arrows row 2 (right -> left)
    draw_arrow(d, 1816, 1045, 1694, 1045, width=7, head=28)
    draw_arrow(d, 886, 1045, 764, 1045, width=7, head=28)

    # Training-only enclosure row 3
    d.rectangle([70, 1405, 2530, 1695], fill=WHITE, outline=GRAY_DARK, width=4)
    d.rectangle([900, 1378, 1700, 1430], fill=WHITE)
    draw_centered_text(d, (900, 1378, 1700, 1430), train_lbl, fnt(FONT_BOLD, 28), fill=BLACK)

    # CT4 box left, CT2 box right (pushed below the enclosure top border + clear of centered label)
    d.rectangle([120, 1472, 1235, 1665], fill=GRAY_VLIGHT, outline=BLACK, width=4)
    d.rectangle([120, 1422, 246, 1472], fill=BLACK)
    draw_centered_text(d, (120, 1422, 246, 1472), "CT4", ft_tag, fill=WHITE)
    draw_centered_text(d, (135, 1482, 1220, 1656), ct4_txt, fnt(FONT_REG, 29), line_gap=11)

    d.rectangle([1365, 1472, 2480, 1665], fill=GRAY_VLIGHT, outline=BLACK, width=4)
    d.rectangle([1365, 1422, 1491, 1472], fill=BLACK)
    draw_centered_text(d, (1365, 1422, 1491, 1472), "CT2", ft_tag, fill=WHITE)
    draw_centered_text(d, (1380, 1482, 2465, 1656), ct2_txt, fnt(FONT_REG, 29), line_gap=11)

    # Upward connectors from CT4 & CT2 to bottom row
    draw_arrow(d, 1070, 1470, 1070, 1285, width=5, head=22)
    draw_arrow(d, 1980, 1470, 1980, 1285, width=5, head=22)
    d.text((860, 1310), "Fine-tuning" if lang == "en" else "Huấn luyện", font=ft_small, fill=BLACK)
    d.text((2002, 1310), "dL/dθ", font=ft_small, fill=BLACK)

    d.text((70, 1716), note, font=ft_small, fill=BLACK)
    save_img(img, lang, "fig1_architecture")


# =============================================================================
# FIG 2: STACKED VERTICAL 2-PANEL EDA (HUGE READABLE LABELS!)
# =============================================================================
def make_fig2(lang):
    W, H = 2600, 1980
    img = Image.new("RGB", (W, H), WHITE)
    d = ImageDraw.Draw(img)

    ft_title = fnt(FONT_BOLD, 42)
    ft_axis = fnt(FONT_REG, 34)
    ft_axis_b = fnt(FONT_BOLD, 35)
    ft_val = fnt(FONT_BOLD, 31)
    ft_leg = fnt(FONT_REG, 34)

    # --- Panel (a): TOP FULL WIDTH ---
    px1, py1, px2, py2 = 210, 135, 2500, 860
    t_a = "(a) Phân bố 3 nhãn trên các tập ViHSD hợp lệ (n = 33.398; loại 2 dòng NaN)" if lang == "vi" else "(a) Class Distribution Across Valid ViHSD Splits (n = 33,398; 2 NaN dropped)"
    d.text((px1, 42), t_a, font=ft_title, fill=BLACK)
    d.line([(px1, py2), (px2, py2)], fill=BLACK, width=5)
    d.line([(px1, py1), (px1, py2)], fill=BLACK, width=5)

    max_y = 23500
    for val in [0, 5000, 10000, 15000, 20000]:
        yy = py2 - (val / max_y) * (py2 - py1)
        d.line([(px1 - 14, yy), (px1, yy)], fill=BLACK, width=4)
        if val > 0:
            for xx in range(px1 + 8, px2, 26):
                d.line([(xx, yy), (min(xx + 12, px2), yy)], fill=GRAY_LIGHT, width=3)
        lbl = f"{val:,}".replace(",", ".") if lang == "vi" else f"{val:,}"
        bb = d.textbbox((0, 0), lbl, font=ft_axis)
        d.text((px1 - 24 - (bb[2] - bb[0]), yy - 19), lbl, font=ft_axis, fill=BLACK)

    if lang == "vi":
        splits = [
            ("Train hợp lệ (72%) — n = 24.046", [19885, 1605, 2556], ["82,7%", "6,7%", "10,6%"]),
            ("Dev (8%) — n = 2.672", [2190, 212, 270], ["82,0%", "7,9%", "10,1%"]),
            ("Test (20%) — n = 6.680", [5548, 444, 688], ["83,1%", "6,6%", "10,3%"]),
        ]
        leg_names = ["CLEAN (An toàn)", "OFFENSIVE (Xúc phạm)", "HATE (Thù ghét)"]
    else:
        splits = [
            ("Valid Train (72%) — n = 24,046", [19885, 1605, 2556], ["82.7%", "6.7%", "10.6%"]),
            ("Dev (8%) — n = 2,672", [2190, 212, 270], ["82.0%", "7.9%", "10.1%"]),
            ("Test (20%) — n = 6,680", [5548, 444, 688], ["83.1%", "6.6%", "10.3%"]),
        ]
        leg_names = ["CLEAN (Safe)", "OFFENSIVE", "HATE"]

    bar_styles = [(WHITE, None), (GRAY_LIGHT, "diag"), (GRAY_DARK, None)]
    grp_w = (px2 - px1) / 3.0
    bw, gap = 165, 28
    for gi, (sname, vals, pcts) in enumerate(splits):
        cx = px1 + grp_w * (gi + 0.5)
        sx = cx - (3 * bw + 2 * gap) / 2
        for bi, (v, pct) in enumerate(zip(vals, pcts)):
            bx1, bx2 = sx + bi * (bw + gap), sx + bi * (bw + gap) + bw
            by1 = py2 - (v / max_y) * (py2 - py1)
            fc, ht = bar_styles[bi]
            draw_hatched_bar(d, bx1, by1, bx2, py2, fill=fc, hatch=ht, width=4, spacing=20)
            v_str = f"{v:,}".replace(",", ".") if lang == "vi" else f"{v:,}"
            draw_centered_text(d, (bx1 - 30, by1 - 90, bx2 + 30, by1 - 8), f"{v_str}\n({pct})", fnt(FONT_BOLD, 28), line_gap=3)
        draw_centered_text(d, (cx - 260, py2 + 20, cx + 260, py2 + 78), sname, ft_axis_b)

    # Legend top-right of Panel (a)
    lx, ly = px2 - 535, py1 + 22
    d.rectangle([lx - 20, ly - 16, px2 - 14, ly + 188], fill=WHITE, outline=BLACK, width=3)
    for i, nm in enumerate(leg_names):
        yy = ly + i * 60
        fc, ht = bar_styles[i]
        draw_hatched_bar(d, lx, yy, lx + 74, yy + 42, fill=fc, hatch=ht, width=3, spacing=13)
        d.text((lx + 92, yy + 2), nm, font=ft_leg, fill=BLACK)

    # --- Panel (b): BOTTOM FULL WIDTH ---
    qx1, qy1, qx2, qy2 = 210, 1110, 2500, 1810
    t_b = "(b) Phân bố độ dài bình luận theo số từ (n = 33.400)" if lang == "vi" else "(b) Comment Length Distribution in Words (n = 33,400)"
    d.text((qx1, 1018), t_b, font=ft_title, fill=BLACK)
    d.line([(qx1, qy2), (qx2, qy2)], fill=BLACK, width=5)
    d.line([(qx1, qy1), (qx1, qy2)], fill=BLACK, width=5)

    max_p = 39.0
    for val in [0, 10, 20, 30]:
        yy = qy2 - (val / max_p) * (qy2 - qy1)
        d.line([(qx1 - 14, yy), (qx1, yy)], fill=BLACK, width=4)
        if val > 0:
            for xx in range(qx1 + 8, qx2, 26):
                d.line([(xx, yy), (min(xx + 12, qx2), yy)], fill=GRAY_LIGHT, width=3)
        lbl = f"{val}%"
        bb = d.textbbox((0, 0), lbl, font=ft_axis)
        d.text((qx1 - 24 - (bb[2] - bb[0]), yy - 19), lbl, font=ft_axis, fill=BLACK)

    bins = [
        ("1–5", 30.90), ("6–10", 32.67), ("11–15", 16.93), ("16–20", 7.56),
        ("21–30", 6.34), ("31–50", 3.75), ("51–80", 1.58), ("81–128", 0.22), (">128", 0.04)
    ]
    slot_w = (qx2 - qx1) / len(bins)
    bw2 = slot_w * 0.66
    for i, (blbl, pct) in enumerate(bins):
        cx = qx1 + slot_w * (i + 0.5)
        bx1, bx2 = cx - bw2 / 2, cx + bw2 / 2
        by1 = qy2 - (pct / max_p) * (qy2 - qy1)
        d.rectangle([bx1, by1, bx2, qy2], fill=GRAY_LIGHT if i < 8 else BLACK, outline=BLACK, width=4)
        ptxt = f"{pct:.1f}%" if pct >= 1.0 else f"{pct:.2f}%"
        if lang == "vi":
            ptxt = ptxt.replace(".", ",")
        bb = d.textbbox((0, 0), ptxt, font=ft_val)
        d.text((cx - (bb[2] - bb[0]) / 2, by1 - 44), ptxt, font=ft_val, fill=BLACK)
        bb2 = d.textbbox((0, 0), blbl, font=ft_axis)
        d.text((cx - (bb2[2] - bb2[0]) / 2, qy2 + 20), blbl, font=ft_axis, fill=BLACK)

    cut_x = qx1 + slot_w * 8.0
    for yy in range(qy1 + 10, qy2, 28):
        d.line([(cut_x, yy), (cut_x, min(yy + 14, qy2))], fill=BLACK, width=4)
    cut_txt = (
        "Ngưỡng max_length = 128\n(Bao phủ 99,96% bình luận;\ntrung bình 11,5 từ; trung vị 8 từ)"
        if lang == "vi"
        else "max_length = 128 cutoff\n(Covers 99.96% of comments;\nmean 11.5 words; median 8 words)"
    )
    d.text((cut_x - 530, qy1 + 26), cut_txt, font=fnt(FONT_ITAL, 32), fill=BLACK)
    xlbl = "Số từ mỗi bình luận" if lang == "vi" else "Number of words per comment"
    bb_xl = d.textbbox((0, 0), xlbl, font=ft_axis_b)
    d.text(((qx1 + qx2 - (bb_xl[2] - bb_xl[0])) / 2, qy2 + 78), xlbl, font=ft_axis_b, fill=BLACK)

    save_img(img, lang, "fig2_eda")


# =============================================================================
# FIG 3: MODEL COMPARISON BAR CHART (TALLER & BIGGER FONTS!)
# =============================================================================
def make_fig3(lang):
    W, H = 2600, 1460
    img = Image.new("RGB", (W, H), WHITE)
    d = ImageDraw.Draw(img)

    ft_title = fnt(FONT_BOLD, 42)
    ft_axis = fnt(FONT_REG, 32)
    ft_axis_b = fnt(FONT_BOLD, 34)
    ft_lbl = fnt(FONT_BOLD, 28)
    ft_val = fnt(FONT_BOLD, 24)
    ft_leg = fnt(FONT_REG, 32)

    title = (
        "So sánh Macro F1, F1-OFFENSIVE và F1-HATE trên ViHSD Test (n = 6.680)"
        if lang == "vi"
        else "Macro F1, F1-OFFENSIVE, and F1-HATE on ViHSD Test (n = 6,680)"
    )
    d.text((155, 42), title, font=ft_title, fill=BLACK)

    px1, py1, px2, py2 = 170, 210, 2530, 1170
    d.line([(px1, py2), (px2, py2)], fill=BLACK, width=5)
    d.line([(px1, py1), (px1, py2)], fill=BLACK, width=5)

    min_y, max_y = 20.0, 80.0
    for val in [20, 30, 40, 50, 60, 70, 80]:
        yy = py2 - ((val - min_y) / (max_y - min_y)) * (py2 - py1)
        d.line([(px1 - 14, yy), (px1, yy)], fill=BLACK, width=4)
        if val > 20:
            for xx in range(px1 + 8, px2, 26):
                d.line([(xx, yy), (min(xx + 12, px2), yy)], fill=GRAY_LIGHT, width=3)
        lbl = f"{val}%"
        bb = d.textbbox((0, 0), lbl, font=ft_axis)
        d.text((px1 - 24 - (bb[2] - bb[0]), yy - 18), lbl, font=ft_axis, fill=BLACK)

    ref_y = py2 - ((62.69 - min_y) / (max_y - min_y)) * (py2 - py1)
    for xx in range(px1 + 4, px2, 28):
        d.line([(xx, ref_y), (min(xx + 16, px2), ref_y)], fill=BLACK, width=4)

    models = [
        ("TF-IDF\nCNB", 57.29, 31.73, 49.53),
        ("TF-IDF\nLogReg", 60.83, 39.72, 53.01),
        ("TF-IDF\nLinSVM", 62.42, 40.78, 53.83),
        ("XLM-R\n(Base)", 61.48, 34.76, 55.96),
        ("mBERT\n(Base)", 62.29, 36.03, 56.97),
        ("viBERT\n(Base)", 63.98, 40.10, 57.67),
        ("PhoBERT\nv2", 66.66, 43.02, 62.65),
        ("PhoBERT\nv3", 68.10, 48.19, 62.62),
        ("PhoBERT\nv4", 68.26, 47.73, 63.78),
    ]
    models[7] = ("PhoBERT\nv3 (CT1–3)", 68.10, 48.19, 62.62)
    models[8] = ("PhoBERT\nv4 (CT1–4)", 68.26, 47.73, 63.78)
    if lang == "vi":
        models[3] = ("XLM-R\n(Gốc)", 61.48, 34.76, 55.96)
        models[4] = ("mBERT\n(Gốc)", 62.29, 36.03, 56.97)
        models[5] = ("viBERT\n(Gốc)", 63.98, 40.10, 57.67)
        models[6] = ("PhoBERT\nv2 (Gốc)", 66.66, 43.02, 62.65)
        models[7] = ("PhoBERT\nv3 (CT1–3)", 68.10, 48.19, 62.62)
        models[8] = ("PhoBERT\nv4 (CT1–4)", 68.26, 47.73, 63.78)

    styles = [(BLACK, None), (WHITE, "diag"), (GRAY_MID, None)]
    slot_w = (px2 - px1) / len(models)
    bw, gap = 64, 8

    for i, (mname, mf1, f1o, f1h) in enumerate(models):
        cx = px1 + slot_w * (i + 0.5)
        sx = cx - (3 * bw + 2 * gap) / 2
        for j, v in enumerate([mf1, f1o, f1h]):
            bx1, bx2 = sx + j * (bw + gap), sx + j * (bw + gap) + bw
            by1 = py2 - ((v - min_y) / (max_y - min_y)) * (py2 - py1)
            fc, ht = styles[j]
            draw_hatched_bar(d, bx1, by1, bx2, py2, fill=fc, hatch=ht, width=3, spacing=15)
            vtxt = f"{v:.1f}".replace(".", ",") if lang == "vi" else f"{v:.1f}"
            bb = d.textbbox((0, 0), vtxt, font=ft_val)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            tx = bx1 + (bw - tw) / 2
            ty = by1 - 36
            d.rectangle([tx - 4, ty - 2, tx + tw + 4, ty + th + 4], fill=WHITE)
            d.text((tx, ty), vtxt, font=ft_val, fill=BLACK)
        draw_centered_text(d, (cx - 125, py2 + 18, cx + 125, py2 + 112), mname, ft_lbl, line_gap=5)

    ref_lbl = (
        "Đường nét đứt: Mốc cao nhất ViHSD gốc [3] (mBERT: 62,69%)"
        if lang == "vi"
        else "Dashed line: Best original ViHSD benchmark [3] (mBERT: 62.69%)"
    )
    rbb = d.textbbox((0, 0), ref_lbl, font=fnt(FONT_ITAL, 28))
    d.rectangle([px1 + 24, py1 + 20, px1 + 48 + (rbb[2] - rbb[0]), py1 + 64], fill=WHITE, outline=BLACK, width=3)
    d.text((px1 + 36, py1 + 26), ref_lbl, font=fnt(FONT_ITAL, 28), fill=BLACK)
    draw_arrow(d, px1 + 330, py1 + 64, px1 + 330, ref_y - 4, width=3, head=18, fill=BLACK)

    for idx in [3, 7]:
        gx = px1 + slot_w * idx
        for yy in range(py1, py2, 24):
            d.line([(gx, yy), (gx, min(yy + 10, py2))], fill=GRAY_MID, width=3)

    g_lbls = (
        ["Học máy cổ điển", "Transformer tiền huấn luyện gốc", "Đề xuất cải tiến"]
        if lang == "vi"
        else ["Classical ML Baselines", "Vanilla Pre-trained Transformers", "Proposed Models"]
    )
    d.text((px1 + slot_w * 0.8, py2 + 128), g_lbls[0], font=fnt(FONT_ITAL, 30), fill=BLACK)
    d.text((px1 + slot_w * 4.15, py2 + 128), g_lbls[1], font=fnt(FONT_ITAL, 30), fill=BLACK)
    d.text((px1 + slot_w * 7.45, py2 + 128), g_lbls[2], font=fnt(FONT_ITAL, 30), fill=BLACK)

    lx, ly = px2 - 1040, py1 - 74
    cur_x = lx
    leg_items = [("Macro F1 (Chính)", 0), ("F1-OFFENSIVE", 1), ("F1-HATE", 2)] if lang == "vi" else [("Macro F1 (Primary)", 0), ("F1-OFFENSIVE", 1), ("F1-HATE", 2)]
    for nm, si in leg_items:
        fc, ht = styles[si]
        draw_hatched_bar(d, cur_x, ly, cur_x + 56, ly + 34, fill=fc, hatch=ht, width=3, spacing=11)
        d.text((cur_x + 70, ly + 1), nm, font=ft_leg, fill=BLACK)
        cur_x += 365

    d.text((px1 - 125, py1 - 58), "F1 (%)", font=ft_axis_b, fill=BLACK)
    fn_note = (
        "Ghi chú: PhoBERT-v3 và PhoBERT-v4 sử dụng số liệu đo trực tiếp trên hai tệp checkpoint tái lập công bố (68,10% và 68,26%)."
        if lang == "vi"
        else "Note: PhoBERT-v3 and PhoBERT-v4 report verified scores from the two publicly released checkpoints (68.10% and 68.26%)."
    )
    d.text((px1, py2 + 188), fn_note, font=fnt(FONT_ITAL, 25), fill=BLACK)
    save_img(img, lang, "fig3_model_comparison")


# =============================================================================
# FIG 4: CROSS-BACKBONE LINE PLOT (BIGGER MARKERS & LABELS!)
# =============================================================================
def make_fig4(lang):
    W, H = 2600, 1440
    img = Image.new("RGB", (W, H), WHITE)
    d = ImageDraw.Draw(img)

    ft_title = fnt(FONT_BOLD, 41)
    ft_axis = fnt(FONT_REG, 32)
    ft_axis_b = fnt(FONT_BOLD, 34)
    ft_leg = fnt(FONT_REG, 32)
    ft_val = fnt(FONT_BOLD, 27)

    title = (
        "Độ bền vững xuyên 4 kiến trúc Transformer trên ViHSD (Macro F1, Test n = 6.680)"
        if lang == "vi"
        else "Cross-Backbone Consistency Across 4 Transformers on ViHSD (Macro F1, Test n = 6,680)"
    )
    d.text((155, 40), title, font=ft_title, fill=BLACK)

    px1, py1, px2, py2 = 185, 225, 2530, 1140
    d.line([(px1, py2), (px2, py2)], fill=BLACK, width=5)
    d.line([(px1, py1), (px1, py2)], fill=BLACK, width=5)

    min_y, max_y = 60.0, 70.6
    for val in [60, 62, 64, 66, 68, 70]:
        yy = py2 - ((val - min_y) / (max_y - min_y)) * (py2 - py1)
        d.line([(px1 - 14, yy), (px1, yy)], fill=BLACK, width=4)
        if val > 60:
            for xx in range(px1 + 8, px2, 26):
                d.line([(xx, yy), (min(xx + 12, px2), yy)], fill=GRAY_LIGHT, width=3)
        lbl = f"{val}%"
        bb = d.textbbox((0, 0), lbl, font=ft_axis)
        d.text((px1 - 24 - (bb[2] - bb[0]), yy - 18), lbl, font=ft_axis, fill=BLACK)

    configs = (
        ["Gốc\n(Base)", "+CT1\n(Chuẩn hóa)", "+CT2\n(CWCE)", "+CT3\n(Head sâu)", "CT1+\nCT2", "CT1+\nCT4", "CT1+2+3\n(v3)", "CT1+2\n+CT4", "CT1–4\n(v4)"]
        if lang == "vi"
        else ["Vanilla\nBase", "+CT1\n(Norm.)", "+CT2\n(CWCE)", "+CT3\n(Head)", "CT1+\nCT2", "CT1+\nCT4", "CT1+2+3\n(v3)", "CT1+2\n+CT4", "CT1–4\n(v4)"]
    )

    series = [
        ("PhoBERT-base-v2", [66.66, 66.07, 66.87, 67.22, 67.74, 66.81, 68.10, 68.22, 68.26], "solid", "circle", BLACK),
        ("viBERT-base-cased", [63.98, 65.25, 65.42, 63.82, 65.84, 62.44, 65.79, 62.63, 62.51], "dashed", "square", GRAY_DARK),
        ("mBERT-cased", [62.29, 63.26, 64.25, 63.35, 63.58, 64.91, 63.51, 63.97, 63.35], "dotted", "triangle", BLACK),
        ("XLM-RoBERTa-base", [61.48, 62.68, 61.71, 61.56, 63.09, 62.95, 65.09, 64.26, 64.96], "dashdot", "diamond", GRAY_DARK),
    ]

    xs = [px1 + (i + 0.5) * (px2 - px1) / len(configs) for i in range(len(configs))]

    def draw_styled_line(p1, p2, style, color, width=7):
        x1, y1 = p1; x2, y2 = p2
        dist = math.hypot(x2 - x1, y2 - y1)
        if style == "solid":
            d.line([p1, p2], fill=color, width=width); return
        pat = (26, 15) if style == "dashed" else ((7, 13) if style == "dotted" else (26, 11, 7, 11))
        pos, idx = 0.0, 0
        while pos < dist:
            nxt = min(dist, pos + pat[idx % len(pat)])
            if idx % 2 == 0:
                d.line([(x1 + (x2 - x1) * (pos / dist), y1 + (y2 - y1) * (pos / dist)),
                        (x1 + (x2 - x1) * (nxt / dist), y1 + (y2 - y1) * (nxt / dist))], fill=color, width=width)
            pos = nxt; idx += 1

    def draw_marker(cx, cy, mtype, r=17):
        if mtype == "circle":
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=BLACK, outline=BLACK, width=3)
        elif mtype == "square":
            d.rectangle([cx - r, cy - r, cx + r, cy + r], fill=WHITE, outline=BLACK, width=5)
        elif mtype == "triangle":
            d.polygon([(cx, cy - r - 4), (cx - r - 3, cy + r), (cx + r + 3, cy + r)], fill=BLACK, outline=BLACK)
        elif mtype == "diamond":
            d.polygon([(cx, cy - r - 4), (cx + r + 3, cy), (cx, cy + r + 4), (cx - r - 3, cy)], fill=WHITE, outline=BLACK, width=5)

    for sname, vals, lstyle, mtype, col in series:
        pts = [(xs[i], py2 - ((v - min_y) / (max_y - min_y)) * (py2 - py1)) for i, v in enumerate(vals)]
        for i in range(len(pts) - 1):
            draw_styled_line(pts[i], pts[i + 1], lstyle, col, width=7)
        for i, (px, py) in enumerate(pts):
            draw_marker(px, py, mtype, r=17)
            if i in (0, 6, 8) or (sname == "mBERT-cased" and i == 5) or (sname == "viBERT-base-cased" and i == 4):
                vt = f"{vals[i]:.2f}".replace(".", ",") if lang == "vi" else f"{vals[i]:.2f}"
                dy = -50
                if (sname == "viBERT-base-cased" and i == 8) or (sname == "mBERT-cased" and i in (6, 8)) or (sname == "XLM-RoBERTa-base" and i in (0, 6)):
                    dy = 26
                if sname == "PhoBERT-base-v2" and i == 6:
                    dy = -54
                if sname == "viBERT-base-cased" and i == 6:
                    dy = -54
                bb = d.textbbox((0, 0), vt, font=ft_val)
                tw, th = bb[2] - bb[0], bb[3] - bb[1]
                tx = px - tw / 2
                d.rectangle([tx - 4, py + dy - 2, tx + tw + 4, py + dy + th + 4], fill=WHITE)
                d.text((tx, py + dy), vt, font=ft_val, fill=BLACK)

    for i, cname in enumerate(configs):
        draw_centered_text(d, (xs[i] - 135, py2 + 22, xs[i] + 135, py2 + 120), cname, ft_axis_b, line_gap=5)

    cur_x, ly = px1 + 30, 140
    for sname, _, lstyle, mtype, col in series:
        draw_styled_line((cur_x, ly + 18), (cur_x + 100, ly + 18), lstyle, col, width=7)
        draw_marker(cur_x + 50, ly + 18, mtype, r=14)
        d.text((cur_x + 118, ly), sname, font=ft_leg, fill=BLACK)
        cur_x += 590

    d.text((px1 - 140, py1 - 56), "Macro F1", font=ft_axis_b, fill=BLACK)
    nt = (
        "Ghi chú: viBERT tăng tốt đến CT1+CT2 (+1,86%) nhưng giảm khi thêm ngữ liệu khẩu ngữ CT4 (−1,35% đến −1,54%)."
        if lang == "vi"
        else "Note: viBERT improves up to CT1+CT2 (+1.86%) but drops under CT4 colloquial data (−1.35% to −1.54%)."
    )
    d.text((px1 + 10, py2 + 148), nt, font=fnt(FONT_ITAL, 28), fill=BLACK)
    save_img(img, lang, "fig4_cross_backbone")


# =============================================================================
# FIG 5: 3 NORMALIZED CONFUSION MATRICES (BIGGER CELLS & FONTS!)
# =============================================================================
def make_fig5(lang):
    W, H = 2600, 1180
    img = Image.new("RGB", (W, H), WHITE)
    d = ImageDraw.Draw(img)

    ft_title = fnt(FONT_BOLD, 34)
    ft_sub = fnt(FONT_ITAL, 26)
    ft_lbl = fnt(FONT_BOLD, 28)
    ft_cell_big = fnt(FONT_BOLD, 38)
    ft_cell_sm = fnt(FONT_REG, 27)

    if lang == "vi":
        cms = [
            ("PhoBERT-v2 (Gốc)", "Acc: 88,11% | M-F1: 66,66% | R-H: 61,19%", [[5297, 102, 149], [190, 168, 86], [200, 67, 421]]),
            ("PhoBERT-v3 (CT1–3, Ckpt)", "Acc: 87,07% | M-F1: 68,10% | R-H: 63,81%", [[5151, 193, 204], [147, 226, 71], [174, 75, 439]]),
            ("PhoBERT-v4 (CT1–4, Ckpt)", "Acc: 86,59% | M-F1: 68,26% | R-H: 69,48%", [[5069, 229, 250], [124, 237, 83], [127, 83, 478]]),
        ]
        pred_lbl, true_lbl, cb_lbl = "Nhãn dự đoán", "Nhãn\nthực\ntế", "Tỷ lệ theo hàng (%):"
    else:
        cms = [
            ("PhoBERT-v2 (Vanilla)", "Acc: 88.11% | M-F1: 66.66% | R-H: 61.19%", [[5297, 102, 149], [190, 168, 86], [200, 67, 421]]),
            ("PhoBERT-v3 (CT1–3, Ckpt)", "Acc: 87.07% | M-F1: 68.10% | R-H: 63.81%", [[5151, 193, 204], [147, 226, 71], [174, 75, 439]]),
            ("PhoBERT-v4 (CT1–4, Ckpt)", "Acc: 86.59% | M-F1: 68.26% | R-H: 69.48%", [[5069, 229, 250], [124, 237, 83], [127, 83, 478]]),
        ]
        pred_lbl, true_lbl, cb_lbl = "Predicted label", "True\nlabel", "Row-normalized (%):"

    cls_names = ["CLEAN", "OFF.", "HATE"]
    cell_w, cell_h = 225, 220
    panel_starts = [215, 1035, 1855]
    y0 = 250

    for pi, (title, sub, cm) in enumerate(cms):
        x0 = panel_starts[pi]
        tw = 3 * cell_w
        draw_centered_text(d, (x0 - 20, 42, x0 + tw + 20, 102), title, ft_title)
        draw_centered_text(d, (x0 - 20, 104, x0 + tw + 20, 150), sub, ft_sub)
        draw_centered_text(d, (x0, 160, x0 + tw, 198), pred_lbl, fnt(FONT_BOLD, 27))
        for ci, cn in enumerate(cls_names):
            draw_centered_text(d, (x0 + ci * cell_w, 202, x0 + (ci + 1) * cell_w, y0 - 4), cn, ft_lbl)
        for ri in range(3):
            rs = sum(cm[ri])
            rs_str = f"{rs:,}".replace(",", ".") if lang == "vi" else f"{rs:,}"
            draw_centered_text(d, (x0 - 135, y0 + ri * cell_h, x0 - 8, y0 + (ri + 1) * cell_h), f"{cls_names[ri]}\n({rs_str})", ft_lbl, line_gap=5)
            for ci in range(3):
                val = cm[ri][ci]
                pct = val / rs * 100.0
                shade = int(252 - (pct / 100.0) * 187)
                fill_c = (shade, shade, shade)
                txt_c = WHITE if shade < 135 else BLACK
                bx1, by1 = x0 + ci * cell_w, y0 + ri * cell_h
                d.rectangle([bx1, by1, bx1 + cell_w, by1 + cell_h], fill=fill_c, outline=BLACK, width=4)
                ptxt = f"{pct:.1f}%".replace(".", ",") if lang == "vi" else f"{pct:.1f}%"
                bb_p = d.textbbox((0, 0), ptxt, font=ft_cell_big)
                d.text((bx1 + (cell_w - (bb_p[2] - bb_p[0])) / 2, by1 + 58), ptxt, font=ft_cell_big, fill=txt_c)
                ct = f"({val:,})".replace(",", ".") if lang == "vi" else f"({val:,})"
                bb_c = d.textbbox((0, 0), ct, font=ft_cell_sm)
                d.text((bx1 + (cell_w - (bb_c[2] - bb_c[0])) / 2, by1 + 122), ct, font=ft_cell_sm, fill=txt_c)

    draw_centered_text(d, (6, y0 + 200, 76, y0 + 420), true_lbl, fnt(FONT_BOLD, 28), line_gap=8)

    cb_x1, cb_x2, cb_y1, cb_y2 = 920, 1920, 990, 1042
    for i in range(cb_x2 - cb_x1):
        sh = int(252 - (i / (cb_x2 - cb_x1 - 1)) * 187)
        d.line([(cb_x1 + i, cb_y1), (cb_x1 + i, cb_y2)], fill=(sh, sh, sh), width=1)
    d.rectangle([cb_x1, cb_y1, cb_x2, cb_y2], outline=BLACK, width=4)
    for t_pct in [0, 25, 50, 75, 100]:
        tx = cb_x1 + (t_pct / 100.0) * (cb_x2 - cb_x1)
        d.line([(tx, cb_y2), (tx, cb_y2 + 12)], fill=BLACK, width=3)
        lbl = f"{t_pct}%"
        bb = d.textbbox((0, 0), lbl, font=ft_cell_sm)
        d.text((tx - (bb[2] - bb[0]) / 2, cb_y2 + 18), lbl, font=ft_cell_sm, fill=BLACK)
    d.text((cb_x1 - 300, cb_y1 + 8), cb_lbl, font=fnt(FONT_BOLD, 29), fill=BLACK)

    save_img(img, lang, "fig5_confusion_matrices")


if __name__ == "__main__":
    for lg in ("vi", "en"):
        make_fig1(lg)
        make_fig2(lg)
        make_fig3(lg)
        make_fig4(lg)
        make_fig5(lg)
    print("All 10 large high-readability figures generated!")
