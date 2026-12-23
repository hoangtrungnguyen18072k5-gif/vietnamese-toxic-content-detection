# -*- coding: utf-8 -*-
"""
run_web.py - Khởi chạy ứng dụng Web Demo phát hiện nội dung độc hại tiếng Việt
Tự động mở trình duyệt web tại địa chỉ http://127.0.0.1:5000
"""

import sys
import os
import time
import webbrowser
import threading

script_dir = os.path.dirname(os.path.abspath(__file__))
_venv_dir = os.path.join(script_dir, '.venv')
_venv_py = os.path.join(_venv_dir, 'bin', 'python')
if os.path.exists(_venv_py) and os.path.abspath(sys.prefix) != os.path.abspath(_venv_dir):
    os.execv(_venv_py, [_venv_py] + sys.argv)

if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

from app import app, CHAMPION_MODEL, CT123_MODEL


def open_browser():
    time.sleep(1.2)
    print("-> Đang mở trình duyệt Web tại http://127.0.0.1:5000 ...")
    webbrowser.open("http://127.0.0.1:5000")


if __name__ == '__main__':
    print("=" * 75)
    print("  ỨNG DỤNG WEB DEMO PHÁT HIỆN NỘI DUNG ĐỘC HẠI TIẾNG VIỆT (ViHSD)")
    print(f"  [Mô hình chính]   {CHAMPION_MODEL['name']}")
    print(f"  [Mô hình đối sánh] {CT123_MODEL['name']}")
    print("  Khóa luận cử nhân CNTT - Trường Đại học Công Thương TP.HCM (HUIT)")
    print("  Địa chỉ truy cập: http://127.0.0.1:5000")
    print("=" * 75)

    threading.Thread(target=open_browser, daemon=True).start()
    app.run(host='127.0.0.1', port=5000, debug=False)
