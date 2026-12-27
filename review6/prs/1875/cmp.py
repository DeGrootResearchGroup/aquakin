import json,sys; a,b=(json.load(open(f"1875/{t}.json")) for t in ("v060",sys.argv[1])); n=0
for k in sorted(set(a)&set(b)):
    x=[p[0] for p in a[k]]; y=[p[0] for p in b[k]]
    if y[:len(x)]!=x:
        i=next((i for i,(p,q) in enumerate(zip(x,y+[None]*len(x))) if p!=q)); kind="moved/inserted" if x[i] in y else "gone or keyword-only"
        n+=1; print(k,"| position",i,"0.6.0",x[i],"now",y[i] if i<len(y) else None,"|",kind)
print(n,"of",len(set(a)&set(b)))
