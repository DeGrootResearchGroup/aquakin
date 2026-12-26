import sys
from run05 import *
QW=350.
class Case:
    def __init__(s,T=T,Qi=3.,acid=True): s.p=make(Qw=QW,fe_L=1.,ac_L=1.,T=T,Qi=Qi,acid=acid); s.y=a2o_warm_start(s.p); s.feed=dict(FEED)
    def run(s,fe=0.,ac=0.,Qw=QW,over=None,y0=None,tag=""):
        p=s.p; t=time.time()
        pv=p.parameter_values({"ferric_dose.flow":fe/1000,"acetate.flow":ac/1000,"clarifier.underflow_Q":Q+Qw,**{f"asm2d.{k}":v for k,v in(over or {}).items()}})
        ss=p.steady_state(params=pv,y0=s.y if y0 is None else y0)
        sol=aquakin.PlantSolution(t=jnp.zeros(1),state=ss.state[None,:],plant=p,params=pv)
        ev=p.evaluate(sol); a=p.named_state(ss.state)["aer3"]; E=ev.effluent
        r=dict(conv=bool(ss.converged),TP=E["TP"]["mean"],PO4=a["SPO4"],TN=E["TN"]["mean"],NH4=a["SNH4"],TSS=E["TSS"]["mean"],
          sludge=ev.sludge["production"],SRT=ev.sludge["SRT"],MLSS=ev.sludge["MLSS"],alk=a["SALK"]*5e4,XPAO=a["XPAO"],aer=ev.energy["aeration"])
        show(f"{tag} Qw={Qw:g} fe={fe:g} ac={ac:g}",r,t); return ss,r
if __name__=="__main__":
    c=Case(); s0,_=c.run()
    c.run(fe=3000); c.run(ac=1200); c.run(ac=1350,y0=s0.state,tag="from-undosed")
    c.run(ac=1350); c.run(ac=1350,Qw=450); c.run(fe=3000,Qw=450)
    for k,o in dict(kPRE2=dict(kPRE=2.),bPAO=dict(bPAO=.24),bPAOlow=dict(bPAO=.16)).items():
        for d in(dict(),dict(fe=3000),dict(ac=1350)): c.run(**d,over=o,tag=k)
    w=Case(T=287.15)
    for d in(dict(fe=3000),dict(ac=1350)): w.run(**d,tag="14C")
    n=Case(acid=False); n.run(fe=3000,tag="no-acid")
