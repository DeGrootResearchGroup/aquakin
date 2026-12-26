import warnings; warnings.simplefilter("ignore")
import aquakin, numpy as np, jax.numpy as jnp, time, sys
from aquakin.plant import *
from aquakin.plant.bsm import *
from aquakin.plant.performance import evaluate_plant, EvaluationSettings, Limit
print(aquakin.__file__)
def rnd(x): 
    if isinstance(x,dict): return {k:rnd(v) for k,v in x.items()}
    try: return float(f"{float(x):.8g}")
    except Exception: return x
def rep(tag,p,sol,lim=(),params=None,**k):
    t0=time.time(); ch=getattr(p.check(),"warnings","-")
    try: ev=evaluate_plant(p,sol,params,EvaluationSettings(limits=lim,**k))
    except Exception as e: print(tag,"ERR",type(e).__name__,str(e)[:300]); return
    print("##",tag); print("W",ch); print("N",[n for n in ev.notes]); print("F",rnd(ev.effluent),rnd(ev.energy),rnd(ev.sludge),rnd(ev.digester),rnd(ev.dosing),rnd(ev.indices),[(l.limit.channel,rnd(l.value),l.passed) for l in ev.compliance],flush=True)
a1=aquakin.load_model("asm1"); ad=aquakin.load_model("adm1"); a2=aquakin.load_model("asm2d"); ch=aquakin.load_model("asm2d_chemp")
from aquakin.plant import build_a2o,a2o_influent,FerricDose
for m in (a2,ch):
    for f in ("d"):
        try:
            z=build_a2o(m,ferric=FerricDose(flow=5.) if f else None); z.add_influent("feed",a2o_influent(m)); s=z.solve((0,3.),t_eval=jnp.linspace(0,3,13)); rep(f"a2o {m.name} ferric={f}",z,s,(Limit("effluent","TSS",30.),Limit("effluent","TP",1.)))
        except Exception as e: print("a2o",m.name,f,type(e).__name__,str(e)[:250])
# asm3 line with thickener/dewatering/storage/two models & dosing
a3=aquakin.load_model("asm3"); X=[s for s in a3.species if s.startswith("X")]
p=Plant("p",time_unit="d"); c={"T":293.15}
p.add_unit(StorageTank("eq",a3,volume=500.,output_flow=950.)); p.add_unit(CSTRUnit("t",a3,1000.,["in","ras"],aeration=Aeration(kla=120.,species="SO2"),conditions=c)); p.add_unit(IdealClarifier("cl",a3,underflow_Q=1000.,particulate_species=X)); p.add_unit(SetpointSplitter("s",a3,{"waste":30.},remainder_port="ras"))
p.add_unit(IdealThickener("th",a3,settling_species=X,tss_species=["XSS"],tss_factor=1.,target_tss_percent=5.)); p.add_unit(MBRUnit("side",a1,300.,aeration=Aeration(kla=100.),waste_flow=5.,conditions=c))
p.add_influent("f",InfluentSeries.constant(a3,Q=1000.,SS=60.,XS=100.,XI=50.,XH=30.,SNH4=25.,SALK=7.,XSS=139.5),to="eq.in"); p.add_influent("g",InfluentSeries.constant(a1,Q=100.,SS=60.,XI=50.,XS=50.,SNH=25.,SALK=7.),to="side.feed")
p.connect("eq.out","t.in"); p.connect("t","cl"); p.connect("cl.underflow","s"); p.connect("s.ras","t.ras"); p.connect("s.waste","th"); p.register_stream("effluent","cl.overflow"); p.register_stream("wastage","s.waste"); p.register_stream("disposal_sludge","th.underflow")
s=p.solve((0,4.),t_eval=jnp.linspace(0,4,17)); rep("asm3 line + asm1 MBR",p,s,(Limit("effluent","TSS",30.),))

for full in (0,1):
    z=build_a2o(a2); z.add_influent("feed",a2o_influent(a2)); 
    r=Reagent.from_species(a2,XMeOH=5e4,**({"XTSS":5e4} if full else {})); 
    p=Plant("d",time_unit="d"); p.add_unit(DosingUnit("dose",reagent=r,dose_flow=2.)); p.add_unit(CSTRUnit("t",a2,1000.,["in"],aeration=Aeration(kla=120.,species="SO2"),conditions=c)); p.add_influent("f",a2o_influent(a2,Q=1000.),to="dose.in"); p.connect("dose","t"); p.register_stream("effluent","t.out")
    s=p.solve((0,10.),t_eval=jnp.linspace(0,10,21)); rep(f"dosed XMeOH, XTSS given {full}",p,s,(Limit("effluent","TSS",300.),))
