import numpy as np,sys
w=sys.argv[1]; a,b=(np.load(f'd_{w}_{x}.npy',allow_pickle=True).item() for x in ('2133b','main5'))
for k in b:
    x,y=a.get(k),b[k]; s='both none' if x is None and y is None else 'main refused only' if y is None else 'PR refused only <<<' if x is None else 'identical' if all(p.shape==q.shape and np.array_equal(p,q) for p,q in zip(x,y)) else 'near' if all(p.shape==q.shape and np.allclose(p,q,rtol=1e-12) for p,q in zip(x,y)) else 'DIFFERS'
    if s!='identical': print(w,k,s)
print(w,'compared',len(b))
