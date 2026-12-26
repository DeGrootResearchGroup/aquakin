from h import *
import io
A=aquakin.load_model("asm1")
F={"SI":30.,"SS":69.5,"XI":51.2,"XS":202.32,"XB_H":28.17,"SNH":31.56,"SND":6.95,"XND":10.59,"SALK":7.}
from aquakin.plant.bsm import build_bsm1
import aquakin.plant.design as de
from aquakin.plant import bsm
PS=["XI","XS","XB_H","XB_A","XP","XND"]
def cas(unit):
    k=1. if unit=="d" else 1/24
    A2=A
    p=Plant("c",time_unit=unit); p.add_unit(CSTRUnit("tank",A2,volume=6000.,input_port_names=["in","ras"],conditions={"T":293.15},aeration=Aeration(kla=240.*k)))
    p.add_unit(IdealClarifier("settler",A2,underflow_Q=18000.*k,particulate_species=PS)); p.add_unit(RatioSplitter("underflow_split",A2,{"waste":.02,"ras":.98}))
    p.connect("tank.out","settler"); p.connect("settler.underflow","underflow_split"); p.connect("underflow_split.ras","tank.ras")
    return p
for u,span in(("d",40.),("h",960.)):
  with item("4 clock "+u):
    p=cas(u); k=1 if u=="d" else 1/24
    p.add_influent("feed",InfluentSeries.constant(A,Q=18446.*k,time_unit=u,**F) if u=="h" else InfluentSeries.constant(A,Q=18446.*k,**F),to="tank.in")
    s=p.solve(t_span=(0.,span),t_eval=jnp.linspace(span*.9,span,5))
    m=de.sludge_metrics(p,s); print("  ",str(m)[:600]); print("  sludge_age",str(p.sludge_age(s))[:80])
    try:
        e=p.evaluate(s,effluent="settler.overflow",wastage="underflow_split.waste"); print("  eval EQI",getattr(e,"eqi",None), "sludge",getattr(e,"sludge_production",None)); print("  ",[a for a in dir(e) if not a.startswith("_")][:60])
    except Exception as x: print("  eval",type(x).__name__,str(x)[:300])
