import json,numpy as np,collections
R={t:[json.loads(l) for l in open(f"rnd_{t}.jsonl")] for t in ("drbase","dr")}; best={}
for t in R:
    for r in R[t]:
        if "err" in r: print(t,r); continue
        if r["g"]<1+2e-4: best[r["i"]]=min(best.get(r["i"],np.inf),r["obj"])
for lab in ("own","units"):
    for t in R:
        c=collections.Counter(); w=[]
        for r in R[t]:
            if r["lab"]!=lab or "err" in r: continue
            gap=(r["obj"]-best[r["i"]])/r["s"]; c["n"]+=1; c["not ok"]+=not r["ok"]; c["infeasible"]+=not r["feas"]; c["claims feasible, over by >.02%"]+=r["feas"] and r["g"]>1.0002; c["gap>1e-3"]+=gap>1e-3; c["gap>1e-5"]+=gap>1e-5; w.append((round(gap,6),r["i"],r["kind"],r["ns"],r["ok"]))
        print(lab,t,dict(c),"worst",sorted(w)[-4:])
b,n=({r["i"]:r for r in R[t] if r["lab"]=="own"} for t in ("drbase","dr")); print("branch worse than base by >1e-3 (own units):",[(i,b[i]["obj"],n[i]["obj"],n[i]["kind"],n[i]["ns"],n[i]["ok"]) for i in b if (n[i]["obj"]-b[i]["obj"])/b[i]["s"]>1e-3 and b[i]["g"]<1.0002][:10])
