import itertools, os, numpy as np
from aquakin.integrate.candidate_design import design_from_candidates as DC
T=os.environ["TREE"]
def pool(s,lo): r=np.random.default_rng(s); J=r.normal(size=(8,3))*10.**r.uniform(-lo,lo,(8,1)); return np.einsum("ci,cj->cij",J,J)
def A(F,c): return float(np.trace(np.linalg.inv(np.einsum("c,cij->ij",np.asarray(c,float),F))))
w=(0,)
for s in range(60):
    F=pool(s,1.); best=min(A(F,np.isin(range(8),c)) for c in itertools.combinations(range(8),4))
    o=DC(F,budget=4,criterion="A",method="greedy"); g=A(F,o.counts)
    if g/best>w[0]: w=(g/best,s,g,best,np.flatnonzero(o.counts).tolist(),float(o.value) if hasattr(o,"value") else None)
print(T,"worst pool: seed",w[1],"GOT trace(F^-1)",w[2],"RIGHT",w[3],"(all 70 designs) chosen",w[4],"reported",w[5])
# other units: D's chosen set must not depend on them
for m in ("auto","greedy","exchange"):
    bad=0
    for s in range(30):
        F=pool(s,0.); d=10.**np.random.default_rng(s+99).integers(-4,5,3); G=F*d[:,None]*d
        try: bad+=not np.array_equal(np.asarray(DC(F,budget=4,criterion="D",method=m).counts),np.asarray(DC(G,budget=4,criterion="D",method=m).counts))
        except Exception as e: bad+=1; print(type(e).__name__,str(e)[:120])
    print(T,"D",m,"chosen set changes with units in",bad,"of 30 (RIGHT 0)",flush=True)
