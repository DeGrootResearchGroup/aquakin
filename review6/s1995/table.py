import json, os, sys
import numpy as np
from math import comb
ref = json.load(open("out/ref.json"))
def load(p, c, T, crit="D"):
    f = f"out/{p}_{c}_{crit}_{T}.jsonl"; L = [json.loads(x) for x in open(f)] if os.path.exists(f) else []; return L if len(L) == 60 else None
def eff(L, v): return np.array([0. if "err" in r else min(1., np.exp((r["ld"]-(r["vref"] if v is None else v))/2)) for r in L])
def mc(b, c): n = b+c; return min(1., 2*sum(comb(n, k) for k in range(min(b, c)+1))/2**n) if n else 1.
tags = sys.argv[1].split(","); clocks = sys.argv[2].split(","); tot = {}
print("| problem | clock | tree | within 1 % | median eff | p10 eff | mean eval / iter | raised / not success / poorer with success | lost, gained vs first | McNemar p |\n|"+"---|"*10)
for p in list(ref)+["ens_a_abc2", "ens_f_issue", "ens_c_monod3", "ens_e_abc3"]:
    for c in clocks:
        LL = {T: load(p, c, T) for T in tags}
        if p.startswith("ens_"): v = None    # each row has its own reference; main in seconds is compared with the others per day
        else: v = max([ref[p]["v"]]+[r["ld"] for L in LL.values() if L for r in L if "err" not in r])
        if v is not None and v > ref[p]["v"]+2e-3: print("   (a run beats the reference by", v-ref[p]["v"], p, ")")
        good0 = None
        for T, L in LL.items():
            if not L: continue
            e = eff(L, v); g = e >= .99; ok = [r for r in L if "err" not in r]
            if good0 is None: good0 = g; cmp = "| |"
            else:
                b, k = int((good0 & ~g).sum()), int((g & ~good0).sum()); cmp = f"| {b}, {k} | {mc(b, k):.2g} |"; q = tot.setdefault((c, "random parameters" if v is None else "fixed", T), [0, 0, 0, 0]); q[0] += b; q[1] += k; q[2] += good0.sum(); q[3] += g.sum()
            if cmp == "| |": cmp = "| | |"
            print(f"| {p} | {c} | {T} | {g.sum()}/60 | {np.median(e):.3f} | {np.percentile(e, 10):.3f} | {np.mean([r['nfev'] for r in ok] or [0]):.0f} / {np.mean([r['nit'] for r in ok] or [0]):.0f} | {60-len(ok)} / {sum(not r['ok'] for r in ok)} / {sum(r['ok'] and x < .99 for r, x in zip(L, e) if 'err' not in r)} {cmp}")
for k, q in tot.items(): print(k, "all problems: lost", q[0], "gained", q[1], "| good first tree", q[2], "good this", q[3], "| p", mc(q[0], q[1]))
