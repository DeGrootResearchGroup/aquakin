"""design_from_candidates on a pool of 9 single measurements, against every set scored with exact rational algebra."""
import itertools; src=open('alg.py').read().split("N='abcd'")[0]; exec(src)
from aquakin import design_from_candidates
r=np.random.default_rng(7); N=['a','b','c','d']; res={}
for trial in range(8):
    J=r.integers(-3,4,(9,4)); J[:,3]=J[:,2] if trial%2 else 0        # c,d only as a sum, or d unseen
    if trial>=4: J[::2,2]=0
    F=np.array([np.outer(j,j) for j in J]).astype(float)
    for c in ('D','A','E','modified_E'):
        for sub in (['a'],['a','b']):
            if c=='modified_E' and len(sub)==1: continue
            sg=1 if c in 'DE' else -1; al={s:crit(exact(J[list(s)],[1]*4,[N.index(x) for x in sub]),c) for s in itertools.combinations(range(9),4)}; best=max(al.values(),key=lambda v:sg*v)
            for meth in ('auto','exhaustive','exchange','relaxation'):
                try:
                    o=design_from_candidates(F,budget=4,names=N,criterion=c,subset=sub,method=meth); val=[getattr(o,k) for k in ('optimum','value','criterion_value') if hasattr(o,k)]
                    s=tuple(int(x) for x in np.flatnonzero(np.asarray(getattr(o,'counts',getattr(o,'repeats',None))))) if hasattr(o,'counts') or hasattr(o,'repeats') else tuple(o.selected); g=val[0] if val else None; ok=abs(al.get(s,np.nan)-best)<1e-8*max(1,abs(best)) and (g is None or abs(g-best)<1e-7*max(1,abs(best)))
                except Exception as e: ok=type(e).__name__+' '+str(e)[:110]
                res.setdefault((meth,c),[]).append(ok if isinstance(ok,str) else bool(ok))
print({k:(sum(x is True for x in v),len(v),[x for x in v if isinstance(x,str)][:1]) for k,v in res.items()}); print([k for k in vars(o)] if 'o' in dir() else '')
