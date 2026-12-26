"""design_from_candidates without a base: the D-optimal choice of samples must not depend on
the time unit a rate constant is written in. Decay A0 exp(-k1 t) + B0 exp(-k2 t), pick samples out of a list.
method "auto" reports 'exhaustive', documented as the exact optimum."""
from common import *
import itertools
def run(per, crit, budget, t, th, sig):      # per = seconds per time unit used for rates and times
    tt=jnp.asarray(t)/per
    scale=jnp.array([per,1.0])
    fn=lambda q: q[1]*jnp.exp(-q[0]*tt)
    _,pool=aquakin.fisher_information_from_fn(fn,jnp.asarray(th)*scale,names=["k","A0"],sigma=sig,groups=[f"{x:g}s" for x in t])
    d=aquakin.design_from_candidates(pool,budget=budget,criterion=crit)
    F=np.stack([p.matrix for p in pool.values()])
    n=len(t); allv={s:np.linalg.slogdet(F[list(s)].sum(0))[1] for s in itertools.combinations(range(n),budget)}
    b=max(allv,key=allv.get); return d,[list(pool)[i] for i in b],allv[b]
t=[2000.,4000.,8000.,12000.,20000.,30000.,45000.]; th=[1e-4,1.0]      # k in 1/s
print("k = 1e-4 1/s, A0 = 1, sigma = 0.02, samples at",t,"; budget 2, criterion D")
for nm,per in (("s",1.),("h",3600.),("d",86400.)):
    d,b,vb=run(per,"D",2,t,th,.02)
    print(f"time in {nm}: got {d.selected} method={d.method} logdet {d.value:.4f} | right {b} {vb:.4f} | D-efficiency of the choice {np.exp((d.value-vb)/2):.3f}")
