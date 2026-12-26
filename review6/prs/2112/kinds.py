import warnings; warnings.simplefilter("ignore")
import aquakin, numpy as np, jax.numpy as jnp, dataclasses, traceback, time
from aquakin.plant import *
from aquakin.plant.performance import evaluate_plant, EvaluationSettings, Limit
print(aquakin.__file__)
def comp(m):
    return {"asm1":dict(SS=60.,XS=100.,XI=50.,XB_H=30.,SNH=25.,SALK=7.),
     "asm3":dict(SS=60.,XS=100.,XI=50.,XH=30.,SNH4=25.,SALK=7.,XSS=.75*150+27),
     "asm2d":dict(SF=30.,SA=30.,XS=100.,XI=50.,XH=30.,SNH4=25.,SPO4=6.,SALK=7.,XTSS=.75*150+27)}[m.name]
def unit(kind,m):
    a=Aeration(kla=120.) ; ox={"asm1":"SO","asm3":"SO2","asm2d":"SO2"}[m.name]; a=dataclasses.replace(a,species=ox); c={"T":293.15}
    if kind=="cstr": return CSTRUnit("r",m,1000.,["in"],aeration=a,conditions=c)
    if kind=="mbr": return MBRUnit("r",m,1000.,aeration=a,waste_flow=50.,conditions=c,input_port="in",permeate_port="out")
    if kind=="ifas": return IFASUnit("r",m,1000.,["in"],specific_surface_area=500.,fill_fraction=.4,biofilm_thickness=5e-4,aeration=a,conditions=c)
    if kind=="zoned": return ZonedTank("r",m,zones=[TankZone("a",400.),TankZone("b",600.,aerated=True)],input_port_names=["in"],aeration=a,conditions=c)
    if kind=="sbr": return SBRUnit("r",m,[SBRPhase("fill",.05,feed=True),SBRPhase("react",.1,kla=240.),SBRPhase("settle",.05,settle=True),SBRPhase("decant",.05,decant=True)],full_volume=1000.,feed_flow=1500.,decant_flow=1500.,settling=InterfaceSettling(v_settle=200.,area=200.),initial_fraction=.5,conditions=c,feed="storage",storage_volume=600.,input_port="in",output_port="out",oxygen_species=ox)
for mn in ("asm1","asm3","asm2d"):
  m=aquakin.load_model(mn)
  for k in ("cstr","mbr","ifas","zoned","sbr"):
    try:
        p=Plant("p",time_unit="d"); p.add_unit(unit(k,m)); p.add_influent("f",InfluentSeries.constant(m,Q=300.,**comp(m)),to="r.in")
        eff={"zoned":"r.out"}.get(k,"r.out"); p.register_stream("effluent",eff)
        ch=p.check(); t0=time.time()
        sol=p.solve((0,5.),t_eval=jnp.linspace(0,5,201)); t1=time.time()
        ev=evaluate_plant(p,sol,settings=EvaluationSettings(limits=(Limit("effluent","TSS",300.),Limit("effluent","COD",500.,basis="max"),Limit("effluent","SNH" if mn=="asm1" else "SNH4",5.,basis="percentile",q=95.),Limit("effluent","TN",20.,basis="load"),Limit("effluent","TSS",30.,basis="time_above",allowed=.5))))
        print(mn,k,"warn",getattr(ch,"warnings",None),"lim",[(round(float(x.value),5),x.passed) for x in ev.compliance],{a:(round(float(b),4) if b is not None else b) for a,b in ev.sludge.items()} if hasattr(ev.sludge,'items') else ev.sludge,"NOTES",[n[:200] for n in ev.notes if "solids" in n], "%.1fs"%(time.time()-t1))
    except Exception as e: print(mn,k,"ERR",type(e).__name__,str(e)[:300])
