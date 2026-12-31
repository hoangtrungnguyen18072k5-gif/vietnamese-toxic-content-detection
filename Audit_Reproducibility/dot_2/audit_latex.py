# -*- coding: utf-8 -*-
import os, re
from collections import Counter

base = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "overleaf_en")
tex = open(os.path.join(base, "main.tex"), encoding="utf-8").read()
bib = open(os.path.join(base, "references.bib"), encoding="utf-8").read()

# Check unescaped % inside body (skip comment-only lines)
unesc_pct = []
clean_lines = []
for i, ln in enumerate(tex.splitlines(), 1):
    s = ln.lstrip()
    if s.startswith("%"):
        continue
    m = re.search(r"(?<!\\)%", ln)
    if m:
        unesc_pct.append((i, ln[:120]))
        clean_lines.append(ln[:m.start()])
    else:
        clean_lines.append(ln)

tex_nc = "\n".join(clean_lines)
b_open = len(re.findall(r"(?<!\\)\{", tex_nc))
b_close = len(re.findall(r"(?<!\\)\}", tex_nc))
begins = re.findall(r"\\begin\{([^}]+)\}", tex_nc)
ends = re.findall(r"\\end\{([^}]+)\}", tex_nc)
env_diff = {k: Counter(begins)[k] - Counter(ends)[k] for k in set(begins) | set(ends) if Counter(begins)[k] != Counter(ends)[k]}

bib_keys = set(re.findall(r"@\w+\{([^,\s]+)", bib))
cited_keys = set()
for grp in re.findall(r"\\cite\{([^}]+)\}", tex_nc):
    for k in grp.split(","):
        cited_keys.add(k.strip())

labels = set(re.findall(r"\\label\{([^}]+)\}", tex_nc))
refs = set(re.findall(r"\\ref\{([^}]+)\}", tex_nc))
figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex_nc)
missing_figs = [f for f in figs if not os.path.exists(os.path.join(base, f))]

print("Braces:", b_open, "vs", b_close, "| balanced:", b_open == b_close)
print("Env mismatch:", env_diff)
print("Bib entries:", len(bib_keys), "| Cited:", len(cited_keys))
print("Missing in .bib:", sorted(cited_keys - bib_keys))
print("Unused in .bib:", sorted(bib_keys - cited_keys))
print("Labels:", len(labels), "| Missing \\ref:", sorted(refs - labels))
print("Figures:", len(figs), "| Missing figs:", missing_figs)
print("Unescaped % lines:", len(unesc_pct))
for ln_no, sn in unesc_pct[:10]:
    print(f"  L{ln_no}: {sn}")
# Also check unescaped _ outside math/texttt/label/ref/cite/includegraphics
print("\nChecking literal unescaped '68.77%' or similar in main.tex...")
for i, ln in enumerate(clean_lines, 1):
    for mm in re.finditer(r"(\d+\.\d+%|\d+%)", ln):
        pos = mm.start() + len(mm.group(0)) - 1
        if pos > 0 and ln[pos - 1] != "\\":
            print(f"  REAL UNESCAPED % -> {ln[max(0,pos-15):pos+10]}")
