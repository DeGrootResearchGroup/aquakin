"""Compare wet.py outputs: python wetcmp.py a.pkl b.pkl"""
import sys,pickle,numpy as np
def L(f): return pickle.load(open(f,'rb'))[0][3]
a,b=map(L,sys.argv[1:3]); ks=[k for k in a if k.startswith(('hand','bev','lim','gas.','eff.C','eff.Q','state','age.S','age.solids','age.mlss','cod','ev.effluent','ev.sludge','ev.digester'))]
D=[]
for k in ks:
    if k not in b: print('missing',k); continue
    u,v=a[k],b[k]
    if isinstance(u,(float,np.ndarray)) and isinstance(v,(float,np.ndarray)):
        u,v=np.asarray(u,float),np.asarray(v,float)
        if u.shape!=v.shape: print('shape',k); continue
        if u.ndim==2: sc=np.maximum(np.abs(u).max(0),1e-6); d=(np.abs(u-v)/sc); j=np.unravel_index(d.argmax(),d.shape); D.append((d.max(),k,f'col {j[1]} row {j[0]}: {u[j]:.7g} -> {v[j]:.7g}'))
        elif u.ndim==1: D.append((np.abs(u-v).max()/max(np.abs(u).max(),1e-12),k,'series'))
        elif abs(u-v)>0: D.append((abs(u-v)/max(abs(u),abs(v),1e-9),k,f'{u:.8g} -> {v:.8g}'))
D.sort(key=lambda z:-z[0]); 
for r,k,s in D[:int(sys.argv[3]) if len(sys.argv)>3 else 14]: print(f'  {r:.2e} {k} {s}')
