import numpy as np,glob
for f in sorted(glob.glob("v_*_2139.npy")):
    try: a=np.load(f.replace("2139","main5"))
    except FileNotFoundError: continue
    b=np.load(f); n=min(len(a),len(b)); a,b=a[:n],b[:n]; t=.01*np.abs(a) if "_D_" not in f else np.full(n,.01); a0=np.nan_to_num(a,nan=-1e9)
    print(f[2:-9],"n",n,"better",int((b>a0+t).sum()),"worse",int((b<a0-t).sum()),[(int(i),float(a[i]),float(b[i])) for i in np.flatnonzero(b<a0-t)])
