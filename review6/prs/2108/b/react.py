import warnings; warnings.simplefilter("ignore")
import aquakin,jax,jax.numpy as jnp,numpy as np,inspect
from aquakin import *
m=aquakin.load_model("asm1"); C={"T":293.15}; c=jnp.asarray(m.concentrations(dict(SS=60.,XS=100.,SNH=30.,SALK=7.,XB_H=500.,XB_A=50.,SO=4.),base="zero")); q=m.default_parameters(); t=jnp.linspace(0,.2,6)
def go(tag,f):
    try: a=np.asarray(jax.grad(f)(q)); print(tag,a.tobytes().hex()[:0],hash(a.tobytes()) if 0 else __import__("hashlib").sha1(a.tobytes()).hexdigest()[:16],float(np.abs(a).max()))
    except Exception as e: print(tag,type(e).__name__,str(e)[:200])
for o in(3,5): 
    for lm in(False,True): go(f"batch order {o} low {lm}",lambda x:jnp.sum(BatchReactor(m,aquakin.SpatialConditions.uniform(1,**C),settings=SolverSettings(integrator=IntegratorConfig(order=o),diff=DifferentiationConfig(adjoint_low_memory=lm))).solve(c,(0.,.2),t,params=x).C[-1]**2) if "integrator" in inspect.signature(SolverSettings).parameters else 0.)
print(inspect.signature(SolverSettings),inspect.signature(DifferentiationConfig))
from aquakin.integrate.discrete_adjoint import implicit_euler_adjoint_solve,esdirk_adjoint_solve
print(inspect.signature(implicit_euler_adjoint_solve))
L=jax.vmap
r=lambda tt,y,p:jnp.array([-p[0]*y[0],p[0]*y[0]-p[1]*y[1]**2,p[1]*y[1]**2])
for fn in(implicit_euler_adjoint_solve,esdirk_adjoint_solve):
    def f(x): return jnp.sum(fn(r,jnp.array([1.,.5,0.]),x,(0.,2.),jnp.linspace(0,2,5),rtol=1e-6,atol=1e-9)**2)
    try: a=np.asarray(jax.grad(f)(jnp.array([2.,30.]))); print(fn.__name__,[x.hex() for x in a.tolist()])
    except Exception as e: print(fn.__name__,type(e).__name__,str(e)[:300])
