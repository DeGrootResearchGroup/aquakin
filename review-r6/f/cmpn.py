import json
o,n=json.load(open("n_old.json")),json.load(open("n_new.json"))
for b in n:
    if b not in o or not isinstance(n[b],dict) or not isinstance(o[b],dict): print(b,"only/err",str(o.get(b))[:160],str(n[b])[:160]); continue
    c=0
    for u in {**o[b],**n[b]}:
        A,B=o[b].get(u),n[b].get(u)
        if A is None or B is None: print(b,u,"missing in", "old" if A is None else "new"); continue
        d1=[k for k in B if k not in A]; d2=[k for k in A if k not in B]; d3=[(k,A[k],B[k]) for k in A if k in B and A[k]!=B[k]]
        if d1 or d2 or d3: print(b,u,"added",d1[:6],"gone",d2[:6],"changed",d3[:4],len(d3))
    print(b,"compared",len(n[b]))
