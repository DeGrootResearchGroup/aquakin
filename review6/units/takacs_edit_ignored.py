"""Edit a TakacsClarifier's feed_layer / tss_factors / X_threshold / size inside a BSM1 plant, then steady_state.
RIGHT: a fresh BSM1 plant whose clarifier is built with that value (custom_flowsheets.md: 'assign a unit's setting ... the next solve uses the plant as it then is')."""
from common import *
import dataclasses
from aquakin.plant.bsm import build_bsm1, bsm1_warm_start
def plant(**kw):
    p=build_bsm1(settler_interface_flux="takacs")
    m=[u.model for u in p.units.values() if getattr(u,"model",None)][0]
    p.add_influent("feed",InfluentSeries.constant(m,dict(SI=30.,SS=69.5,XI=51.2,XS=202.32,XB_H=28.17,SNH=31.56,SND=6.95,XND=10.59,SALK=7.0),Q=18446.),to="inlet_mix.fresh")
    n=[k for k,u in p.units.items() if isinstance(u,TakacsClarifier)][0]
    return p,n
def tss(p,n):
    r=p.steady_state(tol=1e-8) if False else p.solve((0.,60.),t_eval=jnp.array([0.,60.]),y0=bsm1_warm_start(p))
    u=p.units[n]; e=p.stream(r,"effluent"); C=np.asarray(e.C)[-1]; w=.75
    i=[p.units[n].model.species_index[s] for s in("XI","XS","XB_H","XB_A","XP")]
    return w*C[i].sum()
p,n=plant(); print("as built: effluent TSS",tss(p,n), {k:v for k,v in p.units[n].settling_params.items()})
def edited(f):
    p,n=plant(); f(p.units[n]); return tss(p,n)
def fresh(f):
    # rebuild the clarifier by its constructor with the edited settings
    p,n=plant(); f(p.units[n]); u=p.units[n]
    p.units[n]=dataclasses.replace(u); 
    return tss(p,n)
for name,f in {"feed_layer=2":lambda u:setattr(u,"feed_layer",2),"tss_factors x1.2":lambda u:setattr(u,"tss_factors",{k:1.2*v for k,v in u.tss_factors.items()}),
  "X_threshold=100":lambda u:u.settling_params.__setitem__("X_threshold",100.)}.items():
    print(name,"GOT (edited)",edited(f),"RIGHT (built so)",fresh(f))
