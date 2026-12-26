import warnings; warnings.simplefilter("ignore")
import aquakin, numpy as np, jax.numpy as jnp, time
from aquakin.plant.bsm import *
from aquakin.plant.bsm import RejectStorage,bsm2_constant_influent,bsm2_parameters,bsm2_warm_start,build_bsm2
print(aquakin.__file__); a=aquakin.load_model("asm1"); d=aquakin.load_model("adm1")
for tag,kw in (("default",{}),("release 250",dict(output_flow=250.)),("level",dict(level_setpoint=80.,level_gain=20.,output_flow_bias=170.))):
    t0=time.time()
    try: p=build_bsm2(a,d,reject=RejectStorage(**kw))
    except TypeError as e: print(tag,e); continue
    p.add_influent("feed",bsm2_constant_influent(a)); pr=bsm2_parameters(a,d)
    sol=p.solve((0.,60.),t_eval=jnp.array([0.,60.]),params=pr,y0=jnp.asarray(bsm2_warm_start(p)),rtol=1e-6,atol=1e-3,integrator=aquakin.IntegratorConfig(max_steps=500000))
    y=np.asarray(sol.unit_state("reject_storage"))[-1]
    print(tag,"V %.6f SNH5 %.8f XBH5 %.6f sum|y| %.10g"%(y[-1],sol.C_named("tank5","SNH")[-1],sol.C_named("tank5","XB_H")[-1],float(jnp.abs(sol.state[-1]).sum())),"%.0fs"%(time.time()-t0),flush=True)
