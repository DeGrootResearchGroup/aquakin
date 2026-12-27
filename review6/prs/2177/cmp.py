import json,sys,collections,numpy as np
T=sys.argv[1]; a,b=([json.loads(l) for l in open(f"{T}_{t}.jsonl")] for t in ("dsbase","ds")); S=collections.OrderedDict(); n=min(len(a),len(b)); print(len(a),len(b))
low=lambda l:l.split()[0] in ("A","modified_E"); logd=lambda l:l.startswith("D ")
for x,y in zip(a[:n],b[:n]):
    assert x["lab"]==y["lab"]; k=" ".join(w for w in x["lab"].split() if not w[0] in "Tg" ); s=S.setdefault(k,collections.Counter()); s["n"]+=1
    if "error" in x or "error" in y: s["err"]+=1; s["errdiff"]+=("error" in x)!=("error" in y); continue
    g=(y["value"]-x["value"])*(-1 if low(x["lab"]) else 1); g=g if logd(x["lab"]) else g/max(abs(x["value"]),1e-300)
    s["better"]+=g>1e-3; s["worse"]+=g<-1e-3; s["tinyworse"]+=-1e-3<=g<-1e-6
    s["T->F"]+=x["success"] and not y["success"]; s["F->T"]+=y["success"] and not x["success"]; s["F base"]+=not x["success"]; s["F br"]+=not y["success"]
    s["srch"]=(s["srch"]+x["searches"]); s["srch_b"]+=y["searches"]; s["ev"]+=x["nfev"]; s["ev_b"]+=y["nfev"]; s["maxsrch_b"]=max(s["maxsrch_b"],y["searches"]); s["ms"]+=int(1e3*x["dt"]); s["ms_b"]+=int(1e3*y["dt"])
    if g<-1e-3 or (x["success"] and not y["success"]): print("!!",x["lab"],"value",x["value"],"->",y["value"],"success",x["success"],y["success"],y["message"][:50],"status",x["status"],y["status"])
for k,s in S.items(): print(f"{k:34s}",dict((i,v) for i,v in s.items() if v))
