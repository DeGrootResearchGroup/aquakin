from core import *
r=np.random.default_rng(99); W={k:[] for k in T}; bad=[]
for k in range(4000):
    w=10**r.uniform(1,3.5); c=r.uniform(.05,1.2); s=r.choice([-1,1]); m0=r.uniform(-.4,.4); n=int(r.integers(7,22))
    f=lambda x: .5*(x-m0)**2*r0+np.exp(np.minimum(w*(s*(x-m0)-c),60))
    r0=10**r.uniform(-.2,.6); (lo,hi),_=true(f,-6,6,n=60001)
    if lo is None or hi is None: continue
    g=np.linspace(-5,5,n)+r.uniform(-.2,.2); g=g[(np.exp(np.minimum(w*(s*(g-m0)-c),60))<1e25)]
    I,dl=ints(f,g)
    if (dl<1.92).sum()<3: continue
    for t in T:
        a,b=I[t]; e=np.inf if a is None or b is None or not np.isfinite([a or np.nan,b or np.nan]).all() else max(abs(a-lo),abs(b-hi))/(hi-lo); W[t].append(e)
for t in T: e=np.array(W[t]); print(t,len(e),'open',int(np.isinf(e).sum()),'error >25% of the width',int((e[np.isfinite(e)]>.25).sum()),'>40%',int((e[np.isfinite(e)]>.4).sum()),'median',round(float(np.median(e)),3))
