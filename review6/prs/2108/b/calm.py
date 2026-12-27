exec(open("2108/b/pre.py").read())
from aquakin.plant.bsm import *
a1=aquakin.load_model("asm1"); p=build_bsm1(a1); p.add_influent("feed",bsm2_constant_influent(a1)); q=p.default_parameters(); y0=p.initial_state()
r,w,n=rec(lambda:jax.grad(lambda x:jnp.sum(p.solve((0.,2.),jnp.array([1.,2.]),params=x,y0=y0,rtol=1e-5,integrator=IntegratorConfig(order=3)).state[:,:40]**2))(q)); print("right pattern, BSM1 order 3: warnings",n,w,"finite",bool(jnp.isfinite(r).all()))
