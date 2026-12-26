import sys,yaml,warnings,numpy as np,jax.numpy as jnp; warnings.simplefilter("ignore")
import aquakin
from aquakin.plant import *
print("#",aquakin.__file__)
m=aquakin.load_model("asm1"); XS=["XI","XS","XB_H","XB_A","XP","XND"]; i=[m.species_index[x] for x in XS[:5]]
F=dict(SS=60.,XS=100.,XI=50.,SNH=25.,SALK=5.,SI=30.)
# the docs' cycle: fill .1, react .3, settle .1, decant .1, idle .05
def build(settling):
    ph=[SBRPhase("fill",.1,feed=True),SBRPhase("react",.3,kla=240.),SBRPhase("settle",.1,settle=True),SBRPhase("decant",.1,decant=True),SBRPhase("idle",.05)]
    p=Plant("p",time_unit="d"); p.add_unit(SBRUnit("sbr",m,ph,1000.,5000.,5000.,settling,particulate_species=XS,initial_fraction=.5,conditions={"T":293.15},feed="storage",storage_volume=600.))
    p.add_influent("feed",InfluentSeries.constant(m,F,Q=769.),to="sbr.feed"); return p
def dec(p,y,t0,t1):
    ts=np.linspace(t0,t1,801); s=p.stream(p.solve((t0,t1),y0=y,t_eval=jnp.asarray(ts)),"sbr.effluent"); X=np.asarray(s.C)[:,i].sum(1)*np.asarray(s.Q); return round(float(np.trapezoid(X,ts))/1000,3)
for nm,S in (("docs v400 A200",InterfaceSettling(v_settle=400.,area=200.)),("slow v40 A200",InterfaceSettling(v_settle=40.,area=200.)),("layered",LayeredSettling(n_layers=4,v_settle=40.,area=200.))):
    p=build(S)
    for lab,t0,t1 in (("whole cycle",1.3,1.95),("end of settle",1.8,1.95)):
        f=f"{nm}-{lab}.yaml".replace(" ","_")
        if sys.argv[1]=="save":
            y=p.solve((0,t0),t_eval=jnp.array([0.,t0])).state[-1]; yaml.safe_dump({u:{k:float(v) for k,v in e.items()} for u,e in p.named_state(y).items()},open(f,"w"))
        else:
            d=yaml.safe_load(open(f)); y=p.state_from_named(d)
        n=p.named_state(y)["sbr"]; print(nm,lab,{k:round(float(v),3) for k,v in n.items() if k in("V","clarity","supernatant.ratio")},"bulk kg",round(sum(float(n[x]) for x in XS[:5])*float(n["V"])/1000,1),"decant kg",dec(p,y,t0,t1),end=" ")
        if sys.argv[1]!="save" and "clarity" in d["sbr"]:
            d["sbr"]["supernatant.ratio"]=1-d["sbr"]["clarity"]; print("| ratio=1-clarity:",dec(p,p.state_from_named(d),t0,t1),end="")
        # as a study does: file state, clock from 0
        print(" | restarted at t=0, first cycle:",dec(p,y,0.,.65))
