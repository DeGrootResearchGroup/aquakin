import numpy as np,sys
for g in sys.argv[1:]:
    a,b=[np.load(f"off_{t}_{g}.npz") for t in ("main6","2144")]; bad=0
    for k in a:
        if k not in b: print("missing",k); continue
        x,y=a[k],b[k]
        if x.shape!=y.shape or not (np.array_equal(x,y,equal_nan=True) if x.dtype.kind in "fi" else np.array_equal(x,y)):
            bad+=1; d=np.abs(x-y).max()/np.abs(x).max() if x.shape==y.shape and x.dtype.kind=="f" else (x.tolist(),y.tolist()); print("DIFFERS",g,k,d)
    print(g,"compared",len(a.files),"differ",bad)
