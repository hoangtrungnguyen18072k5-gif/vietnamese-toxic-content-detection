# -*- coding: utf-8 -*-
"""
ocr_engine.py - Bộ nhận dạng ký tự quang học tiếng Việt (OCR Engine)
Tích hợp Tesseract OCR (vie + eng) phục vụ trích xuất văn bản từ hình ảnh bình luận.
"""

import os
import io
import re
import sys
import shutil
import base64
import numpy as np
from PIL import Image, ImageOps, ImageFilter

try:
    import pytesseract
except ImportError:
    pytesseract = None

try:
    import cv2
except ImportError:
    cv2 = None

try:
    import Vision
    from Foundation import NSData
    _HAS_MACOS_VISION = (sys.platform == 'darwin')
except ImportError:
    Vision = None
    NSData = None
    _HAS_MACOS_VISION = False

TESSERACT_CANDIDATES = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    "/opt/homebrew/bin/tesseract",
    "/usr/local/bin/tesseract",
    "/usr/bin/tesseract",
]
TESSDATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tessdata')

_TESSERACT_AVAILABLE = False
if pytesseract is not None:
    if shutil.which('tesseract'):
        _TESSERACT_AVAILABLE = True
    else:
        for exe_path in TESSERACT_CANDIDATES:
            if os.path.exists(exe_path):
                pytesseract.pytesseract.tesseract_cmd = exe_path
                _TESSERACT_AVAILABLE = True
                break

if os.path.exists(TESSDATA_DIR):
    os.environ['TESSDATA_PREFIX'] = TESSDATA_DIR


def _extract_text_macos_vision(pil_img: Image.Image) -> str:
    """
    Nhận dạng ký tự tiếng Việt / tiếng Anh bằng Apple Vision Framework tích hợp sẵn trên macOS.
    """
    buf = io.BytesIO()
    pil_img.save(buf, format='PNG')
    ns_data = NSData.dataWithBytes_length_(buf.getvalue(), len(buf.getvalue()))

    request = Vision.VNRecognizeTextRequest.alloc().init()
    request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    request.setUsesLanguageCorrection_(True)
    request.setRecognitionLanguages_(['vi-VN', 'en-US'])

    handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(ns_data, None)
    ok, err = handler.performRequests_error_([request], None)
    if not ok:
        raise RuntimeError(f"Apple Vision OCR lỗi: {err}")

    observations = request.results() or []
    lines = []
    for obs in observations:
        candidates = obs.topCandidates_(1)
        if candidates and len(candidates) > 0:
            text = str(candidates[0].string()).strip()
            if text:
                lines.append(text)
    return '\n'.join(lines)


def preprocess_image_for_ocr(pil_img: Image.Image):
    """
    Tiền xử lý ảnh chụp màn hình mạng xã hội để tăng độ sắc nét ký tự tiếng Việt có dấu.
    Hỗ trợ OpenCV (nếu có) và tự động chuyển sang Pillow thuần nếu môi trường chưa cài OpenCV.
    """
    if cv2 is not None:
        cv_image = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        if h < 300 or w < 300:
            scale = max(2.0, 600.0 / max(h, w))
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        denoised = cv2.fastNlMeansDenoising(gray, h=10)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(denoised)

    gray_pil = ImageOps.grayscale(pil_img)
    w, h = gray_pil.size
    if h < 300 or w < 300:
        scale = max(2.0, 600.0 / max(h, w))
        gray_pil = gray_pil.resize((int(w * scale), int(h * scale)), Image.Resampling.BICUBIC)
    gray_pil = ImageOps.autocontrast(gray_pil)
    return gray_pil.filter(ImageFilter.SHARPEN)


def extract_text_from_image(image_input, lang='vie+eng'):
    """
    Trích xuất văn bản tiếng Việt từ đường dẫn ảnh, chuỗi base64, bytes hoặc PIL.Image.
    Ưu tiên Tesseract OCR (nếu đã cài binary), tự động dùng Apple Vision Framework trên macOS.
    """
    if not _TESSERACT_AVAILABLE and not _HAS_MACOS_VISION:
        return {
            'success': False,
            'error': 'Chưa cài đặt bộ máy OCR (Tesseract OCR hoặc Apple Vision trên macOS).',
            'text': ''
        }

    try:
        pil_img = None
        if isinstance(image_input, str):
            if image_input.startswith('data:image') or ';base64,' in image_input:
                _, encoded = image_input.split(';base64,', 1)
                img_bytes = base64.b64decode(encoded)
                pil_img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
            elif os.path.exists(image_input):
                pil_img = Image.open(image_input).convert('RGB')
            else:
                try:
                    img_bytes = base64.b64decode(image_input)
                    pil_img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
                except Exception:
                    return {'success': False, 'error': 'Đường dẫn tệp hoặc dữ liệu ảnh không hợp lệ.', 'text': ''}
        elif isinstance(image_input, bytes):
            pil_img = Image.open(io.BytesIO(image_input)).convert('RGB')
        elif hasattr(image_input, 'read'):
            pil_img = Image.open(image_input).convert('RGB')
        elif isinstance(image_input, Image.Image):
            pil_img = image_input.convert('RGB')
        else:
            return {'success': False, 'error': 'Định dạng ảnh đầu vào không được hỗ trợ.', 'text': ''}

        if _TESSERACT_AVAILABLE:
            processed = preprocess_image_for_ocr(pil_img)
            raw_text = pytesseract.image_to_string(processed, lang=lang, config='--psm 3')
        else:
            raw_text = _extract_text_macos_vision(pil_img)

        noise_patterns = [
            r'^\d{1,2}:\d{2}(?:\s*(?:am|pm|ti\)|@))?',
            r'^(phù hợp nhất|tất cả bình luận|bình luận|viết bình luận|top comments?)',
            r'^(trả lời|thích|reply|like|share)(\s+\d+.*)?$',
            r'^(tali|ob)\s*\d+',
            r'^\d+\s+(ob|thích|lượt|reactions|phản hồi)',
            r'^[^\w\s]{2,}$',
            r'^@;\s*$'
        ]
        all_lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
        meaningful_lines = [
            l for l in all_lines
            if not any(re.search(pat, l, re.IGNORECASE) for pat in noise_patterns)
        ]
        lines = meaningful_lines if meaningful_lines else all_lines
        cleaned_text = '\n'.join(lines)

        return {
            'success': True,
            'text': cleaned_text,
            'lines': lines,
            'raw_text': raw_text,
            'char_count': len(cleaned_text),
            'line_count': len(lines)
        }
    except Exception as e:
        return {
            'success': False,
            'error': str(e),
            'text': ''
        }
