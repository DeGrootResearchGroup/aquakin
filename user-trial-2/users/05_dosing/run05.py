import time
from plant05 import *
def solve(p,y0=None):
    ss=p.steady_state(y0=a2o_warm_start(p) if y0 is None else y0)
    return ss
def report(p,ss):
    sol=aquakin.PlantSolution(t=jnp.zeros(1),state=ss.state[None,:],plant=p,params=p.default_parameters())
    ev=p.evaluate(sol); a=p.named_state(ss.state)["aer3"]; an=p.named_state(ss.state)["anaer2"]
    e=p.stream(sol,"effluent"); g=lambda s:float(e.C_named(s)[-1])
    r=dict(conv=bool(ss.converged),TP=ev.effluent["TP"]["mean"],PO4=g("SPO4"),TN=ev.effluent["TN"]["mean"],NH4=g("SNH4"),NO3=g("SNO3"),
      TSS=ev.effluent["TSS"]["mean"],sludge=ev.sludge["production"],SRT=ev.sludge["SRT"],MLSS=ev.sludge["MLSS"],
      alk=g("SALK")*5e4,XPAO=a["XPAO"],XPP=a["XPP"],MeOH=a["XMeOH"],MeP=a["XMeP"],SA_an=an["SA"],P_an=an["SPO4"],air=ev.energy["aeration"])
    return r,ev
def show(tag,r,t0=None):
    print(tag," ".join(f"{k}={v:.4g}" if not isinstance(v,bool) else f"{k}={v}" for k,v in r.items()), f"[{time.time()-t0:.0f}s]" if t0 else "",flush=True)
