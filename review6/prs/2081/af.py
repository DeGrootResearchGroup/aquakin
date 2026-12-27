import warnings; warnings.simplefilter("ignore")
import aquakin,jax.numpy as jnp,numpy as np,os
from aquakin import optimize_design
def go(t,f,b,x0=None,**k):
    try: r=optimize_design(f,b,x0=x0,**k) if x0 is not None else optimize_design(f,b,**k); print(os.environ["TREE"],t,"x",np.asarray(r.x),"obj",float(r.objective),"success",r.success,"feasible",getattr(r,"feasible",None),flush=True)
    except Exception as e: print(os.environ["TREE"],t,type(e).__name__,str(e)[:200],flush=True)
go("inf bound, right 3",lambda x:(x[0]-3)**2,[(0.,np.inf)],[1.0])
f=lambda x:jnp.exp(60*(x[0]-.5))+(x[0]-.3)**2+(x[1]-.7)**2
for n in (1,8): go(f"steep corner {n} starts, right 6e-6",f,[(0.,1.),(0.,1.)],n_starts=n)
g=lambda x:jnp.exp(40*x[0])+1000*(x[1]-.3)**2
go("exp(40x), right 1",g,[(0.,1.),(0.,1.)],n_starts=8)
