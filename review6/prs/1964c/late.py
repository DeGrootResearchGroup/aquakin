import warnings, numpy as np, jax, jax.numpy as jnp, aquakin, time
from aquakin.plant.bsm import *
import aquakin.plant.bsm.bsm2 as b2
warnings.simplefilter("ignore")
m=aquakin.load_model("asm1")
def mk():
  p=build_bsm1(model=m); p.add_influent("f",m.influent({"SI":30.,"SS":69.5,"XS":202.32,"XB_H":28.,"SNH":31.56,"SALK":7.},Q=18446.),to=p.influent_endpoint); return p
p=mk(); c=mk().compile(); t=jnp.linspace(0,2.,9)
a=p.solve((0.,2.),t_eval=t); b=c.solve((0.,2.),t_eval=t); print("bit",np.array_equal(a.state,b.state))
for cj in (False,True):
  for fwd in (False,):
    f=lambda q:lambda x: q.solve((0.,.5),params=q.default_parameters().at[0].set(x),t_eval=jnp.array([.5]),integrator=aquakin.IntegratorConfig(colored_jacobian=cj)).state[-1].sum()
    x=float(p.default_parameters()[0]); g=[float(jax.grad(f(q))(x)) for q in (p,c)]; h=1e-3*x
    print("grad",cj,g,"fd",float((f(c)(x+h)-f(c)(x-h))/2/h),flush=True)
s=p.steady_state(); r=c.steady_state(); print("ss",np.array_equal(s.state,r.state),s.converged,r.converged)
print("eval",repr(p.evaluate(a).eqi) if hasattr(p.evaluate(a),"eqi") else "", str(p.evaluate(a))==str(c.evaluate(b)) if hasattr(c,"evaluate") else "no evaluate")
