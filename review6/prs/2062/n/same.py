import warnings; warnings.simplefilter("ignore")
import aquakin,sys,json,dataclasses,numpy as np,jax.numpy as jnp
from aquakin.plant import *
from aquakin.plant.bsm import build_bsm1
from aquakin.plant.performance import EvaluationSettings
from aquakin.plant.cost import CostFactors
a1=aquakin.load_model("asm1"); out={}
F=dict(SS=60.,XS=100.,XI=30.,SNH=30.,SALK=9.,XB_H=100.,XB_A=10.)
def add(n,p,s):
    for w in (None,(.5,1.5)):
        ev=p.evaluate(s,settings=EvaluationSettings(grid_factor=.4,window=w,indices=True,cost_factors=CostFactors(ghg_price=.05)))
        out[f"{n} {w}"]={f.name:repr(getattr(ev,f.name)) for f in dataclasses.fields(ev)}
tt=np.linspace(0,2,97)
def inf(Q): return InfluentSeries(t=jnp.asarray(tt),Q=jnp.asarray(Q*(1+.4*np.sin(2*np.pi*tt))),C=jnp.tile(a1.concentrations(F,base="zero"),(97,1)),model=a1)
p=build_bsm1(a1); p.add_influent("feed",inf(18446.)); add("bsm1",p,p.solve((0,2.),t_eval=jnp.asarray(tt))); add("bsm1 balance",p,p.solve((0,2.),t_eval=jnp.asarray(tt),balance=True))
p=Plant("p",time_unit="d"); p.add_unit(SBRUnit("r",a1,[SBRPhase("fill",.05,feed=True),SBRPhase("a",.1,kla=240.),SBRPhase("settle",.05,settle=True),SBRPhase("decant",.05,decant=True)],full_volume=1000.,feed_flow=2500.,decant_flow=2500.,settling=InterfaceSettling(v_settle=200.,area=200.),initial_fraction=.5,conditions={"T":293.15},feed="storage",storage_volume=600.,input_port="in",oxygen_species="SO")); p.add_influent("f",inf(500.),to="r.in")
for b in (False,True): add(f"sbr {b}",p,p.solve((0,2.),t_eval=jnp.asarray(tt),balance=b))
json.dump(out,open(sys.argv[1],"w"),indent=1)
