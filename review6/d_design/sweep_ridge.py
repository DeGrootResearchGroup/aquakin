"""How often method='auto' (reported 'exhaustive') misses the true optimum, against the ratio of the parameters' units."""
from common import *
import itertools
rng=np.random.default_rng(0)
for p in (2,3):
  for ratio in (1.,1e2,1e3,1e4,1e6):
    for c in ("D","A","E"):
        miss=0; worst=1.; n=25
        for _ in range(n):
            J=rng.normal(size=(7,p))*np.geomspace(1,1/ratio,p); F=np.einsum("ci,cj->cij",J,J); b=p
            def v(s):
                Js=J[list(s)]; inv=np.linalg.pinv(Js) ; cov=inv@inv.T
                return {"D":2*np.linalg.slogdet(Js)[1],"A":-np.trace(cov),"E":1/np.linalg.eigvalsh(cov)[-1]}[c]
            al={s:v(s) for s in itertools.combinations(range(7),b)}; best=max(al,key=al.get)
            d=aquakin.design_from_candidates(F,budget=b,criterion=c)
            got=al[tuple(d.selected)]
            if tuple(d.selected)!=best: 
                miss+=1; worst=min(worst,{"D":np.exp((got-al[best])/p),"A":al[best]/got,"E":got/al[best]}[c])
        print(f"p={p} unit ratio {ratio:g} {c}: missed the optimum in {miss}/{n}, worst efficiency {worst:.3f}",flush=True)
