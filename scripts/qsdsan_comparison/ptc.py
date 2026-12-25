"""Steady state of a QSDsan System by implicit Euler with a growing step on its own right-hand side."""
import numpy as np,time
def water(s):
    m=[]
    for u in s.units:
        if u.hasode:
            k=np.zeros(len(u._state),bool); k[list(u.components.IDs).index('H2O')]=True; m.append(k)
    return np.concatenate(m)
def steady(s,tmax=100.,tol=1e-9,verbose=True,rep=3):
    f0=s.DAE; t0=time.time()
    def f(y):
        for _ in range(rep): d=f0(0.,y.copy())   # repeated: algebraic units lag their recycles by a call
        return np.array(d,float)
    y=np.array(s._load_state()[0],float); n=len(y); w=water(s); dt=1e-3; r=f(y)
    sc=np.maximum(np.abs(y),1e-3); sc[w]=1e9
    nr=np.abs(r/sc).max(); print('n',n,'start',nr,'eval s',time.time()-t0)
    for k in range(400):
        if k%2==0 or bad:
            J=np.empty((n,n))
            for j in range(n):
                h=1e-6*max(abs(y[j]),1e-3); z=y.copy(); z[j]+=h; J[:,j]=(f(z)-r)/h
        dy=np.linalg.solve(np.eye(n)/dt-J,r); yn=y+dy; big=np.maximum(sc,1.); bad=np.any(yn<-.05*big) or np.abs(dy/big).max()>1; yn=np.maximum(yn,0)
        if bad: dt/=4; continue
        rn=f(yn); m=np.abs(rn/sc).max()
        if not np.isfinite(m): dt/=4; bad=True; continue
        y,r=yn,rn; dt=min(dt*(3 if m<=nr*1.5 else .7),1e7); nr=m; sc=np.maximum(np.abs(y),1e-3); sc[w]=1e9
        if verbose and k%5==0: print(k,'dt %.1e res %.2e t %.0fs'%(dt,nr,time.time()-t0),flush=True)
        if nr<tol and dt>1e4 or time.time()-t0>tmax: break
    f(y); print('end',k,'dt %.1e res %.2e t %.0fs'%(dt,nr,time.time()-t0),flush=True); return y,nr
