"""One batch, everything at its default but rtol=1e-4: default solver against reuse_jacobian=True. RIGHT as in stuck.py (closed form)."""
from stuck import *
te=np.array([51.,52.5,53.,54.,56.,60.,80.,100.])
for Ks in(1e-11,1e-13):
    for r in(False,True):
        y,R,a=run(Ks,50.,.5,2.,1e-4,None,r,te); print(f"Ks={Ks:g} reuse={r} steps {y[1]}"); print("   GOT A  ",np.round(y[0][:,0],4)); print("   RIGHT A",np.round(R[:,0],4)); print("   GOT P-RIGHT P",np.round(y[0][:,1]-R[:,1],4))
