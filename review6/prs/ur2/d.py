import json,sys
a,b=[json.load(open(f"{sys.argv[1]}_{t}.json")) for t in("urbase","ur")]; n=0; from collections import Counter; c=Counter()
def f(v): return [float.fromhex(x) for x in v]
for k in sorted(set(a)|set(b)):
    x,y=a.get(k),b.get(k)
    if x==y: c["same number" if isinstance(x,list) else "same error"]+=1; continue
    if isinstance(x,list) and isinstance(y,list):
        r=max((abs(p-q)/(abs(p)+1e-300) for p,q in zip(f(x),f(y))),default=0) if len(x)==len(y) else -1; c["moved <1e-13" if r<1e-13 else "MOVED"]+=1
        if r>=1e-13 or "-v" in sys.argv: print(k,f"rel {r:.2g}",f(x)[:3],f(y)[:3])
    else: print(k,"| base",str(x)[:130] if not isinstance(x,list) else f(x)[:2],"| branch",str(y)[:190] if not isinstance(y,list) else f(y)[:2]); c["kind changed"]+=1
print(dict(c))
