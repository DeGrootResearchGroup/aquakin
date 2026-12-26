import warnings
import aquakin, numpy as np, jax.numpy as jnp
from aquakin.plant import Plant, SBRUnit, SBRPhase, LayeredSettling, InterfaceSettling, InfluentSeries
m=aquakin.load_model("asm1")
S=("XI","XS","XB_H","XB_A","XP")
PH=[("fill",.05,dict(feed=True)),("react",.1,dict(kla=240.)),("settle",.05,dict(settle=True)),("decant",.04,dict(decant=True)),("rest",.02,{}),("decant2",.02,dict(decant=True)),("waste",.02,dict(waste=True)),("idle",.02,{})]
CUM=np.cumsum([0]+[p[1] for p in PH]); PER=CUM[-1]
def plant(kind="interface",n=1,origin=0.):
    p=Plant("p",time_unit="d")
    for i in range(n):
        s=InterfaceSettling(v_settle=150.,area=200.) if kind=="interface" else LayeredSettling(area=200.)
        p.add_unit(SBRUnit(f"sbr{i}",m,[SBRPhase(a,b,**c) for a,b,c in PH],full_volume=1000.,feed_flow=8000.,decant_flow=5000.,waste_flow=1000.,settling=s,initial_fraction=.5,conditions={"T":293.15},feed="storage",storage_volume=600.,particulate_species=[*S,"XND"],cycle_origin=origin))
        p.add_influent(f"f{i}",InfluentSeries.constant(m,Q=1000.,SS=60.,XS=100.,XI=50.,SNH=25.,SALK=5.,SI=30.),to=f"sbr{i}.feed")
    return p
def solids(sol,port,i=0): 
    o=sol.stream(f"sbr{i}.{port}"); return sum(np.asarray(o.C_named(s)) for s in S),np.asarray(o.Q)
