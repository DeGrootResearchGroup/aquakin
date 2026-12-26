"""Print the coverage table (markdown) from ref5000_*.jsonl."""
import json, glob
from cases import CASES
d = {}
for f in glob.glob("ref5000_*.jsonl"):
    for l in open(f): r = json.loads(l); d[r["case"]] = r
print("| case | quantity | intervals() default | Gauss-Newton | profile | 1.96 x uncorrected sd |\n|---|---|---|---|---|---|")
for n in CASES:
    r = d[n]
    for i, p in enumerate(r["params"]):
        print(f"| {n} | {p} | {r['fd'][i]} | {r['gauss_newton'][i]} | {r['profile'][i] if 'profile' in r else '-'} | {r['naive 1.96'][i]} |")
