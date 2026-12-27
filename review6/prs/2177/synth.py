"""Hard criteria for the search, in closed form, both versions: near zero, slow falls, infinite, noisy, no times."""
import os,sys,json,time,numpy as np
from types import SimpleNamespace as NS
from aquakin.integrate import experiment_design as ED
bs=open("/tmp/claude-0/s/258095737608/scratchpad/pr/dsbase/aquakin/integrate/experiment_design.py").read(); a=bs.index("def _slsqp_design("); b=bs.index("\ndef _designed_experiments"); loc={}; exec(bs[a:b],ED.__dict__,loc); BASE=loc["_slsqp_design"]; NEW=ED._slsqp_design
LOG=[]; _m=ED.minimize
def mm(*a,**k): r=_m(*a,**k); LOG.append((int(r.status),int(r.nfev),float(r.fun))); return r
ED.minimize=mm; import warnings; warnings.simplefilter("ignore")
class Pr:
    def __init__(s,f): s.f=f; s.n=0
    def __call__(s,x):
        x=np.asarray(x,float); v=s.f(x); s.n+=1; h=1e-7; return v,np.array([(s.f(np.r_[x[:i],min(x[i]+h,1),x[i+1:]])-s.f(np.r_[x[:i],max(x[i]-h,0),x[i+1:]]))/(min(x[i]+h,1)-max(x[i]-h,0)) for i in range(len(x))])
    def values(s,X): return np.array([s.f(np.asarray(x)) for x in X])
rng=np.random.default_rng(5); W=NS(span=100.,gap=.01)
tm=lambda x:np.cumsum(x*100)
noise=np.random.default_rng(1)
C={"zero minimum, sum of squares":(lambda x:float(np.sum((x-.3)**2)),1.,False,3),
"zero minimum, quartic":(lambda x:float(np.sum((x-.3)**4)),1.,False,3),
"zero minimum, exp(-60x)":(lambda x:float(np.exp(-60*x.sum())),1.,False,2),
"log to -inf at a corner (D)":(lambda x:float(np.log(np.prod(x)+0.)) if np.all(x>0) else -np.inf,-1.,True,2),
"valley 1e6":(lambda x:float(1e6*(x[1]-x[0]**2)**2+(1-x[0])**2+1e-9),1.,False,2),
"valley 1e6, floor 1":(lambda x:float(1e6*(x[1]-x[0]**2)**2+(1-x[0])**2+1.),1.,False,2),
"grows 1e30":(lambda x:float(1e-30*10**(30*x.mean())),-1.,False,3),
"nan above .6":(lambda x:float(np.sum(x)) if x.max()<.6 else np.nan,-1.,False,2),
"inf above .6":(lambda x:float(np.sum(x)) if x.max()<.6 else np.inf,-1.,False,2),
"-inf optimum":(lambda x:float(np.log(abs(x[0]-.5))),1.,True,2),
"kink (E)":(lambda x:float(min(x[0]+.1,2*x[1]+.05,1.3-x[0]-x[1])),-1.,False,2),
"noise 1e-3 relative":(lambda x:float(1+np.sum((x-.3)**2))*(1+1e-3*noise.normal()),1.,False,3),
"noise 1e-2 relative":(lambda x:float(1+np.sum((x-.3)**2))*(1+1e-2*noise.normal()),1.,False,3),
"value crosses zero":(lambda x:float(np.sum(np.cos(3*x))-1.5),1.,False,3),
"constant":(lambda x:2.,1.,False,2),"constant 0":(lambda x:0.,1.,False,2)}
for lay in ("no times","times"):
    for n,(f,s,lg,m) in C.items():
        res={"base":[],"new":[]}
        for k in range(40):
            u=rng.uniform(0,.55,m)
            if lay=="times": u*=.99/max(1,u.sum()); L=NS(time_slices=((0,m),))
            else: L=NS(time_slices=())
            for nm,fn in (("base",BASE),("new",NEW)):
                p=Pr(f); LOG.clear(); t=time.time()
                try: x,r=fn(p,u,lg,s,L,W,100,1e-9); res[nm].append((s*f(x),bool(r.success),len(LOG),p.n,time.time()-t,""))
                except Exception as e: res[nm].append((np.nan,False,len(LOG),p.n,time.time()-t,type(e).__name__+str(e)[:60]))
        A,B=res["base"],res["new"]; va,vb=np.array([q[0] for q in A]),np.array([q[0] for q in B]); tol=1e-3*np.maximum(np.abs(va),1e-12)
        w=int(np.sum(vb>va+tol)); print(f"{lay:9s}{n:32s} better {int(np.sum(vb<va-tol)):2d} worse {w:2d} T->F {sum(x[1] and not y[1] for x,y in zip(A,B)):2d} F->T {sum(y[1] and not x[1] for x,y in zip(A,B)):2d} searches {sum(x[2] for x in A)}->{sum(x[2] for x in B)} (max {max(x[2] for x in B)}) evals {sum(x[3] for x in A)}->{sum(x[3] for x in B)} max time {max(x[4] for x in B):.1f}s {set(x[5] for x in A)|set(x[5] for x in B)}",flush=True)
