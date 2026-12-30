import pickle,numpy as np
for w in ("bsm1","n2o","a2o","bsm2"):
  a,b=[pickle.load(open(f"2262/l_{w}_{t}.pkl","rb")) for t in ("b2262","p2262")]; t={}
  for i in b:
    A,B=a[i],b[i]
    if B[0] is None: continue
    m=np.abs(B[3]).max(); d=np.max(np.abs(A[3]-B[3])/(np.maximum(np.abs(A[3]),np.abs(B[3]))+1e-5*m)); k=(f"main {'conv' if A[0] else 'no'}, new {'conv' if B[0] else 'no'}"+(", same" if d<1e-2 else ", differ") if A[0] and B[0] else f"main {'conv' if A[0] else 'no'}, new {'conv' if B[0] else 'no'}"); t.setdefault(k,[]).append(i)
  print(w,{k:len(v) for k,v in t.items()},{k:v for k,v in t.items() if "same" not in k})
