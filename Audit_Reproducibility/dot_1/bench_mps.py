import os
# -*- coding: utf-8 -*-
"""Đo nhanh tốc độ 10 bước huấn luyện PhoBERT trên Apple M2 MPS (RAM 8GB)."""
import time, torch, torch.nn as nn
from transformers import AutoModel

print("MPS available:", torch.backends.mps.is_available())
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Using device:", device)

model = AutoModel.from_pretrained("vinai/phobert-base-v2", local_files_only=True).to(device)
head = nn.Linear(768, 3).to(device)
opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=2e-5)
crit = nn.CrossEntropyLoss()

for bs in [16, 32]:
    try:
        model.train()
        # 2 warmup steps
        for _ in range(2):
            x = torch.randint(4, 1000, (bs, 128), device=device)
            m = torch.ones((bs, 128), dtype=torch.long, device=device)
            y = torch.randint(0, 3, (bs,), device=device)
            opt.zero_grad()
            out = head(model(input_ids=x, attention_mask=m).last_hidden_state[:, 0, :])
            loss = crit(out, y)
            loss.backward()
            opt.step()
            if device.type == "mps":
                torch.mps.synchronize()
        t0 = time.perf_counter()
        n_steps = 10
        for _ in range(n_steps):
            x = torch.randint(4, 1000, (bs, 128), device=device)
            m = torch.ones((bs, 128), dtype=torch.long, device=device)
            y = torch.randint(0, 3, (bs,), device=device)
            opt.zero_grad()
            out = head(model(input_ids=x, attention_mask=m).last_hidden_state[:, 0, :])
            loss = crit(out, y)
            loss.backward()
            opt.step()
            if device.type == "mps":
                torch.mps.synchronize()
        dt = time.perf_counter() - t0
        ms_step = dt / n_steps * 1000
        steps_per_ep = 24048 // bs
        ep_min = (ms_step * steps_per_ep) / 60000
        print(f"bs={bs:2d}: {ms_step:.1f} ms/step -> ~{ep_min:.2f} min/epoch ({ep_min*2:.2f} min for 2 epochs)")
        if device.type == "mps":
            torch.mps.empty_cache()
    except Exception as e:
        print(f"bs={bs:2d} FAILED: {e}")
