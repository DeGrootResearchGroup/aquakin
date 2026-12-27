import warnings; warnings.simplefilter("ignore")
import os,itertools,numpy as np,jax.numpy as jnp,inspect,aquakin
from aquakin import design_from_candidates
if os.environ["TREE"]=="dr": print(inspect.signature(design_from_candidates))
rng=np.random.default_rng(77); eff=[]
for k in range(80):
    F=[]
    for _ in range(8): a=rng.normal(size=(2,3)); F.append(a.T@a)
    F=np.array(F)[:]; F=np.array([np.outer(x,x) for x in rng.normal(size=(8,3))])
    try: r=design_from_candidates(jnp.asarray(F),budget=4,criterion="A",method="greedy")
    except Exception as e: print(type(e).__name__,str(e)[:200]); break
    sel=[i for i,c in enumerate(np.asarray(r.counts)) for _ in range(int(c))]; A=lambda s:np.trace(np.linalg.inv(F[list(s)].sum(0)))
    best=min(A(s) for s in itertools.combinations(range(8),4)); eff.append(best/A(sel))
eff=np.array(eff); len(eff) and print(os.environ["TREE"],"mean efficiency",eff.mean().round(3),"worst",eff.min().round(4),"optimal",int((eff>.999).sum()),"of",len(eff))
