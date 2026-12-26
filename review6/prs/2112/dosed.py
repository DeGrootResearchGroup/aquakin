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
c={'T':293.15}
for full in (0,1):
    z=build_a2o(a2); z.add_influent("feed",a2o_influent(a2)); 
    r=Reagent.from_species(a2,XMeOH=5e4,**({"XTSS":5e4} if full else {})); 
    p=Plant("d",time_unit="d"); p.add_unit(DosingUnit("dose",reagent=r,flow=2.)); p.add_unit(CSTRUnit("t",a2,1000.,["in"],aeration=Aeration(kla=120.,species="SO2"),conditions=c)); p.add_influent("f",a2o_influent(a2,Q=1000.),to="dose.in"); p.connect("dose","t"); p.register_stream("effluent","t.out")
    s=p.solve((0,10.),t_eval=jnp.linspace(0,10,21)); rep(f"dosed XMeOH, XTSS given {full}",p,s,(Limit("effluent","TSS",300.),))
