"""adjoint_trajectory and dynamic_sensitivity on an SBR and a storage plant against central differences of the solve. RIGHT: FD of rtol=1e-9 solves."""
from gp import *
print(aquakin.__file__)
for n,b,u in (('sbr',sbr,'sbr'),('store',store,'t1'),('tanks',tanks,'t2')):
    p=b(); q=p.default_parameters(); te=jnp.array([0.,.25,.6,1.1]); T=1.1; y0=p.solve((0.,1.),jnp.array([1.]),rtol=1e-9).state[-1]
    base=lambda y,t0: p.solve((t0,T),jnp.array([T]),y0=y,rtol=1e-9).state[-1]
    try: a=p.adjoint_trajectory((u,'A'),(0.,T),te,y0=y0,rtol=1e-8)
    except Exception as e: print(n,type(e).__name__,str(e)[:300]); continue
    lam=np.asarray([x for x in (getattr(a,'adjoint',None),getattr(a,'lam',None),getattr(a,'costate',None)) if x is not None][0]) if any(hasattr(a,k) for k in('adjoint','lam','costate')) else None
    if lam is None: print([k for k in dir(a) if k[0]!='_']); continue
    ix=p.state_from_named({u:{'A':1.}},base=jnp.zeros_like(y0)); o=int(np.argmax(np.asarray(ix)))
    S=p.solve((0.,T),te,y0=y0,rtol=1e-9).state
    for k in (0,1,2):
        fd=[]
        for j in range(len(y0)):
            h=1e-4*max(1.,abs(float(S[k][j]))); fd.append(float((base(S[k].at[j].add(h),float(te[k]))[o]-base(S[k].at[j].add(-h),float(te[k]))[o])/(2*h)))
        g=lam[k]; d=np.abs(g-fd).max()/np.abs(fd).max(); print(n,'t=',float(te[k]),'OK' if d<1e-3 else '***DIFF',f'{d:.1e}','' if d<1e-3 else (np.round(g,5),np.round(fd,5)))
