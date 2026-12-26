import numpy as np,glob
S=dict(better=0,worse=0,n=0)
for ref,d in (("main7","."),("main5","../2134")):
    tot=[0,0,0]
    for f in sorted(glob.glob("v_*_2147.npy")):
        n=f.split("/")[-1][2:-9]
        try: a=np.load(f"{d}/v_{n}_{ref}.npy")
        except FileNotFoundError: continue
        b=np.load(f); k=min(len(a),len(b)); a,b=a[:k],b[:k]; t=np.full(k,.001) if n.endswith("_D") or n=="one_base" else .001*np.abs(a); a0=np.nan_to_num(a,nan=-1e9); b0=np.nan_to_num(b,nan=-1e9)
        w=np.flatnonzero(b0<a0-t); g=int((b0>a0+t).sum()); tot[0]+=k; tot[1]+=g; tot[2]+=len(w); print(ref,n,"n",k,"better",g,"worse",len(w),[(int(i),float(np.round(a[i],6)),float(np.round(b[i],6))) for i in w])
    print(ref,"total n, better, worse",tot)
