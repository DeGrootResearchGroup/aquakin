"""BSM2 (controls, reject, heat balance) and closed-loop BSM1: numbers of the live plant (and compiled, where it exists) to a pickle."""
import warnings; warnings.simplefilter("ignore")
import sys,pickle; import numpy as np, jax, jax.numpy as jnp, aquakin
from aquakin.plant import *
from aquakin.plant.bsm import *
import aquakin.plant.bsm.bsm2 as b2, aquakin.plant.bsm.bsm1 as b1
from dump import flat,tryit
def feed(m,Q): 
    from tests.one_unit_plants import feed_composition
    from aquakin.plant.influent import InfluentExpression
    return InfluentExpression(m,Q=f"{Q}*(1+0.3*sin(2*pi*t))",composition=feed_composition(m),T="288+3*sin(2*pi*t)")
def bsm2():
    p=b2.build_bsm2(do_control=True,reject=b2.RejectStorage() if hasattr(b2,"RejectStorage") else None,temperature_model=HeatBalanceTemperature()); m=p.units[next(n for n in p.units if "tank" in n)].model; p.add_influent("feed",feed(m,20648.)); return p
def bsm1():
    p=b1.build_bsm1_closed_loop(sensors="benchmark"); p.add_influent("feed",feed(p.units["tank1"].model,18446.)); return p
def edit(p,w):
    n=[u for u in p.units if type(p.units[u]).__name__ in("ADM1DigesterUnit",)] or ["tank4"]
    p.units[n[0]].volume*=1.2; p.set_temperature(12.)
def nums(p):
    y=p.initial_state()*1.05+1e-3; q=p.default_parameters(); r={"rhs":np.asarray(p.derivative(y,t=.3)),"out":{str(k):[np.asarray(s.C),float(s.Q),flat(s.T) if hasattr(s,"T") else 0] for k,s in p.outputs_at(.3,y).items()},"sig":flat(p.signals_at(.3,y))}
    s=tryit(lambda:p.solve((0.,.1),t_eval=jnp.array([0.,.05,.1]),rtol=1e-4))
    if isinstance(s,str): r["solve"]=s; return r
    r["solve"]=np.asarray(s.state)
    for k in("mass_balance","evaluate","sludge_age","digester_gas"): r[k]=tryit(lambda:flat(getattr(p,k)(s)))
    return r
if __name__=="__main__":
    sys.argv=sys.argv
    R={}
    for nm,b in(("bsm1",bsm1),("bsm2",bsm2)):
        if nm not in sys.argv[2:]: continue
        p=b(); c=p.compile() if hasattr(p,"compile") else None; R[nm,"live"]=nums(p)
        print(nm,{k:v[:100] for k,v in R[nm,"live"].items() if isinstance(v,str)},flush=True)
        edit(p,nm); 
        if c is not None: R[nm,"comp"]=nums(c); R[nm+"ed","comp"]=nums(p.compile())
        R[nm+"ed","live"]=nums(p); pickle.dump(R,open(sys.argv[1],"wb"))
