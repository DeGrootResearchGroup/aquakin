import warnings; warnings.simplefilter("ignore")
import aquakin, numpy as np, jax.numpy as jnp, sys, json
from aquakin.plant import *
from aquakin.plant.bsm import *
from aquakin.plant.performance import evaluate_plant, EvaluationSettings, Limit
from aquakin.plant.cost import CostFactors
a1=aquakin.load_model("asm1"); ad=aquakin.load_model("adm1"); R={}
def h(x):
    if isinstance(x,dict): return {k:h(v) for k,v in x.items()}
    try: return float(x).hex()
    except Exception: return str(x)
for tag,kw in (("default",{}),("heat",dict(temperature_model=HeatBalanceTemperature())),("reject level",dict(reject=RejectStorage(control=True))),("reject bypass",dict(reject=RejectStorage()))):
    p=build_bsm2(a1,ad,**kw); p.add_influent("feed",bsm2_constant_influent(a1)); q=bsm2_parameters(a1,ad)
    try: y=jnp.asarray(bsm2_warm_start(p))
    except Exception: y=p.initial_state()
    s=p.solve((0,3.),t_eval=jnp.linspace(0,3,7),params=q,y0=y,rtol=1e-6,atol=1e-4); ev=evaluate_plant(p,s,q,EvaluationSettings(indices=True,cost_factors=CostFactors(),grid_factor=.4,limits=(Limit("effluent","SNH",4.),))); mb=p.mass_balance(s,q)
    R[tag]={"state":np.asarray(s.state).tobytes().hex()[-64:],"eff":h(ev.effluent),"en":h(ev.energy),"dig":h(ev.digester),"ind":h(ev.indices),"cost":h(ev.cost.__dict__ if hasattr(ev.cost,"__dict__") else ev.cost),"carb":h(ev.carbon.__dict__),"gas":h(mb.gas_detail),"imb":float(mb["COD"].imbalance)/float(mb["COD"].inflow),"notes":ev.notes,"SNH":float(np.asarray(s.stream("effluent").C_named("SNH"))[-1])}
json.dump(R,open(sys.argv[1],"w"),indent=1); print("done")
