"""Solve an asm1 SBR over a whole number of its cycles (t_span ends exactly on the idle->fill switch).
RIGHT: the solve completes (one stopping 1e-9 d earlier does, and V has a closed form)."""
from common import *
import sys
def plant(m,f=1.,q=1300.,sv=500.,kla=120.,feed="storage"):
    ph=[SBRPhase("fill",.05*f,feed=True),SBRPhase("react",.1*f,kla=kla,mixed=True),SBRPhase("settle",.04*f,settle=True),SBRPhase("decant",.04*f,decant=True),SBRPhase("waste",.01*f,waste=True),SBRPhase("idle",.01*f)]
    kw=dict(feed_flow=400/(.05*f),storage_volume=sv) if feed=="storage" else dict(feed_flow=None)
    p=Plant("p",time_unit="d"); p.add_unit(SBRUnit("s",m,ph,full_volume=1000.,decant_flow=310/(.04*f),waste_flow=15/(.01*f),settling=InterfaceSettling(v_settle=60.,area=200.),feed=feed,initial_fraction=.5,conditions={"T":293.15},**kw))
    comp=dict(SS=60.,XS=150.,XI=40.,SNH=30.,SALK=7.,SI=30.,XB_H=20.,XB_A=1.) if m.name=="asm1" else {"A":100.,"X":200.}
    p.add_influent("in",InfluentExpression(m,Q=q,composition=comp),to="s.feed"); return p
if __name__=="__main__":
    a=aquakin.load_model("asm1"); 
    for nm,p in (("storage",plant(a)),("continuous",plant(a,feed="continuous"))):
        for T in (0.25,0.25-1e-9,0.5,0.15,0.75,1.0,2.0):
            try: s=p.solve((0.,T)); print(nm,T,"ok V",float(s.state[-1][a.n_species]),flush=True)
            except Exception as e: print(nm,T,"GOT",type(e).__name__,str(e)[:110],flush=True)
