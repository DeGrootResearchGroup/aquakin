import counter
from common import *
from counter import report
from pl import PL
for n,T in(("bsm1",1.),("a2oFe",2.)):
    P,y0,p=PL[n][0]()
    for rt in(1e-4,1e-6):
        try: s=P.solve((0.,T),jnp.asarray([T]),p,y0=y0,rtol=rt,integrator=IntegratorConfig(max_steps=20000)).state; jax.effects_barrier(); print(n,rt,STEPS[-1])
        except Exception as e: print(n,rt,type(e).__name__)
        report(f"{n} {T} d rtol {rt:g}")
