import sys
from run05 import *
p=make(Qw=250.,fe_L=1.,ac_L=1.); y=None
def case(fe=0.,ac=0.,y0=None):
    global y
    pv=p.parameter_values({"ferric_dose.flow":fe/1000,"acetate.flow":ac/1000})
    t=time.time(); ss=p.steady_state(params=pv,y0=y0 if y0 is not None else a2o_warm_start(p))
    sol=aquakin.PlantSolution(t=jnp.zeros(1),state=ss.state[None,:],plant=p,params=pv)
    ev=p.evaluate(sol); n=p.named_state(ss.state); a=n["aer3"]; e=p.stream(sol,"effluent"); g=lambda s:float(e.C_named(s)[-1])
    r=dict(conv=bool(ss.converged),TP=ev.effluent["TP"]["mean"],PO4=g("SPO4"),TN=ev.effluent["TN"]["mean"],NH4=g("SNH4"),NO3=g("SNO3"),TSS=ev.effluent["TSS"]["mean"],
      sludge=ev.sludge["production"],SRT=ev.sludge["SRT"],MLSS=ev.sludge["MLSS"],alk=g("SALK")*5e4,XPAO=a["XPAO"],XPP=a["XPP"],MeOH=a["XMeOH"],MeP=a["XMeP"],SA_an=n["anaer2"]["SA"],air=ev.energy["aeration"])
    show(f"fe={fe} ac={ac}",r,t); return ss,r,ev
if __name__=="__main__":
    for fe,ac in [(0,0),(700,0),(1000,0),(1400,0),(1800,0),(0,1000),(0,2000),(0,4000)]:
        s=case(fe,ac)
    print(s[2])
