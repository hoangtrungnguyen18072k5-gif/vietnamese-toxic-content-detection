# -*- coding: utf-8 -*-
"""
db_manager.py - SQLite Database Manager for Vietnamese Hate Speech Detection
Luu tru nhat ky kiem dinh (Audit Log) tu Web, OCR, Screen Capture va Telegram Bot.
"""

import sqlite3
import os
import json
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'history.db')

def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS scan_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source TEXT NOT NULL,          -- 'Web', 'Telegram', 'OCR', 'ScreenCapture', 'Batch'
            content TEXT NOT NULL,
            label TEXT NOT NULL,           -- 'CLEAN', 'OFFENSIVE', 'HATE'
            label_vn TEXT NOT NULL,
            confidence REAL NOT NULL,
            prob_clean REAL NOT NULL,
            prob_offensive REAL NOT NULL,
            prob_hate REAL NOT NULL,
            detected_keywords TEXT,        -- JSON list or comma separated
            model_name TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    ''')
    conn.commit()
    conn.close()

def add_scan_log(source, content, label, label_vn, confidence, prob_clean, prob_offensive, prob_hate, detected_keywords=None, model_name="PhoBERT (Cải tiến)"):
    if not content or not content.strip():
        return None
    
    conn = get_connection()
    cursor = conn.cursor()
    
    kw_str = json.dumps(detected_keywords or [], ensure_ascii=False) if isinstance(detected_keywords, list) else str(detected_keywords or '')
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    cursor.execute('''
        INSERT INTO scan_history (
            source, content, label, label_vn, confidence,
            prob_clean, prob_offensive, prob_hate,
            detected_keywords, model_name, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        source, content.strip(), label, label_vn, float(confidence),
        float(prob_clean), float(prob_offensive), float(prob_hate),
        kw_str, model_name, now_str
    ))
    
    inserted_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return inserted_id

def get_recent_history(limit=50, label_filter=None, source_filter=None):
    conn = get_connection()
    cursor = conn.cursor()
    
    query = "SELECT * FROM scan_history WHERE 1=1"
    params = []
    
    if label_filter and label_filter.upper() in ['CLEAN', 'OFFENSIVE', 'HATE']:
        query += " AND label = ?"
        params.append(label_filter.upper())
        
    if source_filter:
        query += " AND source LIKE ?"
        params.append(f"{source_filter}%")
        
    query += " ORDER BY id DESC LIMIT ?"
    params.append(limit)
    
    cursor.execute(query, params)
    rows = cursor.fetchall()
    
    result = []
    for r in rows:
        kw = []
        try:
            kw = json.loads(r['detected_keywords']) if r['detected_keywords'] else []
        except:
            kw = [k.strip() for k in str(r['detected_keywords']).split(',') if k.strip()]
            
        result.append({
            'id': r['id'],
            'source': r['source'],
            'content': r['content'],
            'label': r['label'],
            'label_vn': r['label_vn'],
            'confidence': r['confidence'],
            'prob_clean': r['prob_clean'],
            'prob_offensive': r['prob_offensive'],
            'prob_hate': r['prob_hate'],
            'detected_keywords': kw,
            'model_name': r['model_name'],
            'created_at': r['created_at']
        })
        
    conn.close()
    return result

def get_statistics():
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute("SELECT COUNT(*) AS total FROM scan_history")
    total = cursor.fetchone()['total'] or 0
    
    cursor.execute("SELECT label, COUNT(*) as cnt FROM scan_history GROUP BY label")
    rows = cursor.fetchall()
    counts = {'CLEAN': 0, 'OFFENSIVE': 0, 'HATE': 0}
    for r in rows:
        lbl = r['label']
        if lbl in counts:
            counts[lbl] = r['cnt']
            
    cursor.execute("SELECT source, COUNT(*) as cnt FROM scan_history GROUP BY source")
    source_rows = cursor.fetchall()
    sources = {r['source']: r['cnt'] for r in source_rows}
    
    conn.close()
    
    clean_pct = round((counts['CLEAN'] / total) * 100, 1) if total > 0 else 0.0
    off_pct = round((counts['OFFENSIVE'] / total) * 100, 1) if total > 0 else 0.0
    hate_pct = round((counts['HATE'] / total) * 100, 1) if total > 0 else 0.0
    
    return {
        'total_scans': total,
        'counts': counts,
        'percentages': {
            'CLEAN': clean_pct,
            'OFFENSIVE': off_pct,
            'HATE': hate_pct
        },
        'sources': sources
    }

def clear_history():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM scan_history")
    conn.commit()
    conn.close()
    return True

if __name__ == '__main__':
    init_db()
    print("Database initialized successfully at:", DB_PATH)
