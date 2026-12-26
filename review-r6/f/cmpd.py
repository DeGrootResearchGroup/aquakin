import json,sys,numpy as np
o,n=[json.load(open(f)) for f in sys.argv[1:3]]
c=0
for k in n:
    a,b=o.get(k),n[k]
    if a==b: continue
    if not isinstance(a,(str,type(None),bool)) and not isinstance(b,(str,type(None),bool)):
        x,y=np.asarray(a,float),np.asarray(b,float)
        if x.shape==y.shape and np.allclose(x,y,rtol=1e-9,atol=1e-12,equal_nan=True): continue
    c+=1; print(k,"\n    OLD",str(a)[:170],"\n    NEW",str(b)[:170])
print(c,"of",len(n))
