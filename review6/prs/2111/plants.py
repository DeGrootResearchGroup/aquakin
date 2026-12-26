from common import *
from pl import PL
import jax
for n in sys.argv[1:]:
    P,y0,p=PL[n][0](); T=PL[n][1]; te=jnp.linspace(0,T,9)
    for rt,at in((1e-4,1e-3),(1e-6,None),(1e-8,None)):
        if rt==1e-8 and n in("bsm2","bsm2c","bsm1storm"): continue
        run(f"{n} rtol{rt:g}",lambda:P.solve((0.,T),te,p,y0=y0,rtol=rt,atol=at).state)
    if n in("bsm1","a2o","bsm1cl"):
        run(f"{n} grad",lambda:jax.grad(lambda q:jnp.sum(P.solve((0.,T/2),te[:5],q,y0=y0,rtol=1e-6).state[-1]**2))(p))
        k=[x for x in P.parameter_names()][:2]
        run(f"{n} simult",lambda:P.solve_sensitivity(p,k,t_span=(0.,T/2),y0=y0,settings=aquakin.plant.PlantSensitivitySettings(corrector="simultaneous"))[2])
save("plants_"+"_".join(sys.argv[1:]))
