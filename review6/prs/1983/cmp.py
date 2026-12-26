import pickle,sys,numpy as np
a,b=[pickle.load(open(f"{sys.argv[1]}_{t}.pkl","rb")) for t in("main","pr")]
for k in a:
    x,y=a[k],b.get(k)
    if y is None: print("missing",k); continue
    if x[0] is None or y[0] is None:
        if not(x[0] is None and y[0] is None): print(k,"STATUS main",x[1:],"pr",y[1:])
        else: BF=globals().get("BF",0)+1
        continue
    d=np.max(np.abs(x[0]-y[0])/(np.abs(x[0])+1e-12*np.max(np.abs(x[0]))+1e-300)) if x[0].size else 0
    same=np.array_equal(x[0],y[0])
    if len(x)==3 and isinstance(x[1],list): info=f"steps {x[1][:2]} -> {y[1][:2]} time {x[2]:.3f}->{y[2]:.3f}"
    else: info=f"err {x[1]:.3g}->{y[1]:.3g} steps {x[2]}->{y[2]}"
    if not same: print(k,f"maxrel {d:.2e}",info)
    else: print(k,"identical",info) if len(sys.argv)>2 else None
print(sys.argv[1],"cases",len(a),"both fail",globals().get("BF",0))
