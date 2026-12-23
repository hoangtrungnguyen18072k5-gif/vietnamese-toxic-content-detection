@echo off
chcp 65001 > nul
title Khoi Chay Ung Dung Web Demo - PhoBERT-v4 (ViHSD)
cd /d "%~dp0"
echo ===========================================================================
echo   UNG DUNG PHAT HIEN NOI DUNG DOC HAI TIENG VIET (PhoBERT-v4 ^& PhoBERT-v3)
echo   Truong Dai hoc Cong Thuong TP.HCM (HUIT)
echo   Dia chi truy cap: http://127.0.0.1:5000
echo ===========================================================================

python -c "import flask, torch, transformers, pyvi" 2>nul
if %errorlevel% neq 0 (
    echo [THONG BAO] Dang kiem tra va cai dat cac thu vien Python can thiet...
    pip install -r requirements.txt
)

python app.py
pause
