"""Reachable optimum of the four wide-window cases, without aquakin: ODE sensitivities by SciPy, sample exchange on a grid of times and doses.
Saves ref.npz. d(O3)/d(log k1), d(O3)/d(log k2), sigma 1."""
import numpy as np
from scipy.integrate import solve_ivp
def rhs(t,y,k1,k2):
    O,D,M=y[:3]; a,b=k1*O*D,k2*O*M; f=[-a-b,-a,-b]
    for i in (3,6):
        o,d,m=y[i:i+3]; da=k1*(o*D+O*d)+(a if i==3 else 0); db=k2*(o*M+O*m)+(b if i==6 else 0); f+=[-da-db,-da,-db]
    return f
def sens(dose,t,k1=.01,k2=2e-6):
    t=np.asarray(t,float); u,inv=np.unique(t,return_inverse=True); s=solve_ivp(rhs,(0,max(u[-1],1e-9)*(1+1e-12)),[dose,15.,1000.]+[0]*6,args=(k1,k2),method="LSODA",rtol=1e-10,atol=1e-10,t_eval=u)
    return s.y[[3,6]].T[inv]
def crit(S,c):
    F=np.einsum("...ni,...nj->...ij",S,S); a,b,d=F[...,0,0],F[...,0,1],F[...,1,1]; det=a*d-b*b
    return np.log(np.maximum(det,1e-300)) if c=="D" else (a+d)/2-np.sqrt((a-d)**2/4+b*b)
CASES={"w0":((1.,1800.),(5.,900.,8),5.,"D",12.88),"w1":((0.,7200.),(60.,600.,6),10.,"D",12.69),"w2":((1.,86400.),(600.,7200.,8),60.,"D",12.83),"w3":((1.,1800.),(5.,900.,8),5.,"E",28.2)}
CASES.update({"z1":((0.,3600.),(60.,600.,5),10.,"D",0.),"z2":((0.,1800.),(30.,900.,6),5.,"D",0.),"z3":((0.,7200.),(60.,3000.,4),0.,"D",0.)})
def local(ts,dose,win,gap,c,steps=(1e-4,1e-3,1e-2),bounds=(20.,150.)):
    """Largest gain within a feasible small move of one sample, of a block of neighbours, or of the dose."""
    ts=np.asarray(ts,float); v=crit(sens(dose,ts),c); n=len(ts); C=[]
    for h in steps:
        for sg in (-1,1):
            for i in range(n):
                for j in range(i+1,n+1):
                    for scale in (win[1]-win[0],max(ts[i],1.),max(ts[j-1],1.)):
                        q=ts.copy(); q[i:j]+=sg*h*scale
                        if q[0]>=win[0] and q[-1]<=win[1] and (n<2 or np.diff(q).min()>=gap*(1-1e-9)): C.append(q)
    C=np.array(C) if C else ts[None]; S=sens(dose,C.ravel()).reshape(*C.shape,2); g=crit(S,c).max()-v
    for h in steps:
        for sg in (-1,1):
            d=np.clip(dose*(1+sg*h),*bounds); g=max(g,crit(sens(d,ts),c)-v)
    return v,g
if __name__=="__main__":
    import sys
    out=dict(np.load("ref.npz")) if len(sys.argv)>1 else {}
    for nm,(win,st,gap,c,least) in CASES.items():
        if (len(sys.argv)>1 and nm not in sys.argv[1:]): continue
        n=st[2]; tg=np.unique(np.r_[win[0]+np.geomspace(1e-2,win[1]-win[0],500),np.linspace(win[0],min(win[1],3000),500),win[0]]); best=(-1e9,)
        rng=np.random.default_rng(0)
        for dose in np.r_[20:151:10.]:
            S=sens(dose,tg); 
            for r in range(12):
                k=rng.integers(1,n); a,b=np.sort(np.exp(rng.uniform(np.log(1.),np.log(min(win[1],3000)),2))); t=np.r_[a+gap*np.arange(k),b+gap*np.arange(n-k)]
                t=np.clip(np.sort(t),win[0],None)
                for i in range(1,n): t[i]=max(t[i],t[i-1]+gap)
                if t[-1]>win[1]: continue
                # sensitivities between grid points by interpolation in log time
                f=lambda q:np.stack([np.interp(q,tg,S[:,i]) for i in (0,1)],-1); v=crit(f(t),c)
                for _ in range(60):
                    v0=v
                    for i in range(n):
                      for j in range(i+1,n+1):
                        lo=(t[i-1]+gap if i else win[0])-t[i]; hi=(t[j]-gap if j<n else win[1])-t[j-1]
                        cand=tg-t[i]; cand=np.r_[cand[(cand>=lo)&(cand<=hi)],lo,hi]; q=np.repeat(t[None],len(cand),0); q[:,i:j]+=cand[:,None]; w=crit(f(q),c); m=w.argmax()
                        if w[m]>v+1e-12: v=w[m]; t=q[m]
                    if v-v0<1e-9: break
                if v>best[0]: best=(v,dose,t.copy())
        v,dose,t=best; e=crit(sens(dose,t),c); print(nm,c,"reachable (grid)",round(float(e),4),"dose",dose,"times",np.round(t,2),"test's bound",least,"local gain",local(t,dose,win,gap,c)[1],flush=True); out[nm]=e
    np.savez("ref.npz",**out)
