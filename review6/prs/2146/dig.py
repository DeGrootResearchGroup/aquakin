import warnings; warnings.simplefilter("ignore")
import aquakin, numpy as np, jax.numpy as jnp, time, sys
from aquakin.plant import *
from aquakin.plant.digester import ADM1DigesterUnit
from aquakin.plant.performance import evaluate_plant,EvaluationSettings,Limit
from aquakin.plant.cost import CostFactors
from tests.validation.bsm2_digester_reference import INFLUENT, Q_FEED, REFERENCE_SS
print(aquakin.__file__); ad=aquakin.load_model("adm1"); a1=aquakin.load_model("asm1"); NEW="2146b/" in aquakin.__file__
D={"A":(3400.,308.15,1.),"B":(1700.,328.15,.5),"C":(900.,305.15,.2)}
C0=ad.concentrations(REFERENCE_SS) if hasattr(ad,"concentrations") else None
def plant(names,series=False,feedT=None,clock="d",tank=True):
    k={"d":1.,"h":24.}[clock]; p=Plant("p",time_unit=clock); prev=None
    for n in names:
        V,T,f=D[n]; p.add_unit(ADM1DigesterUnit(n,ad,V,conditions={"T":T}))
        if series and prev: p.connect(prev,n)
        else:
            p.add_unit(MixerUnit("m"+n,["in"],ad)); kw={} if feedT is None else {"T":feedT}
            p.add_influent("f"+n,InfluentSeries.constant(ad,Q=f*Q_FEED,**INFLUENT,**kw),to=f"m{n}.in"); p.connect(f"m{n}.out",n)
        prev=n
    if tank:
        p.add_unit(CSTRUnit("tank",a1,1000.,["in"],conditions={"T":293.15})); kw={} if feedT is None else {"T":feedT}
        p.add_influent("s",InfluentSeries.constant(a1,Q=2000.,SNH=30.,**kw),to="tank.in"); p.register_stream("effluent","tank.out")
    return p,k
def fig(p,k,T=4.,**kw):
    y0=p.initial_state(overrides={n:C0 for n in p.units if n in D}); s=p.solve((0,T*k),y0=y0,t_eval=jnp.linspace(0,T*k,17),rtol=1e-6); ev=evaluate_plant(p,s,settings=EvaluationSettings(**kw)); mb=p.mass_balance(s)
    return s,ev,dict(ch4=ev.digester.get("methane"),heat=ev.digester.get("heating"),mix=ev.energy.get("mixing"),bio=mb.gas_detail.get("biogas_COD"),imb=float(mb["COD"].imbalance)/float(mb["COD"].inflow),cost=None if ev.cost is None else ev.cost.total_per_day if hasattr(ev.cost,"total_per_day") else None,carbon=getattr(ev.carbon,"biogas_recovered_kwh",None)),[n for n in ev.notes if "digest" in n or "energy" in n]
def tr(n,f):
    try: print(n,f(),flush=True)
    except Exception as e: print(n,type(e).__name__,str(e)[:330],flush=True)
kw=dict(cost_factors=CostFactors(),grid_factor=.4)
R={n:fig(*plant([n]),**kw)[2] for n in "ABC"}; [print(n,R[n]) for n in R]; base=.12*1000
for o in ("AB","BA","ABC","CBA"):
    def f():
        s,ev,g,nt=fig(*plant(list(o)),**kw); e={k:sum(R[n][k]-(base if k=="mix" else 0) for n in o)+(base if k=="mix" else 0) for k in ("ch4","heat","mix","bio")}
        return " ".join(f"{k} {g[k]:.6g}/{e[k]:.6g}" for k in e),"imb %.1e"%g["imb"],g["cost"],g["carbon"],nt
    tr("parallel "+o+" got/sum",f)
tr("hours AB",lambda:fig(*plant(list("AB"),clock="h"),**kw)[2:])
for o in ("AB","BA","ABC"): tr("series "+o,lambda:fig(*plant(list(o),series=True),**kw)[2:])
tr("series BA with stream T 288.15",lambda:fig(*plant(list("BA"),series=True,feedT=288.15))[2:]); tr("parallel AB with stream T 288.15",lambda:fig(*plant(list("AB"),feedT=288.15))[2:]); tr("A alone stream T",lambda:fig(*plant(["A"],feedT=288.15))[2:]); tr("B alone stream T",lambda:fig(*plant(["B"],feedT=288.15))[2:])
tr("AB digester_T_C=50",lambda:fig(*plant(list("AB")),digester_T_C=50.)[2:]); tr("A 50",lambda:fig(*plant(["A"]),digester_T_C=50.)[2]["heat"]); tr("B 50",lambda:fig(*plant(["B"]),digester_T_C=50.)[2]["heat"])
p,k=plant(list("AB")); s=p.solve((0,1.),t_eval=jnp.array([0.,1.]))
tr("unnamed",lambda:p.digester_gas(s))
if NEW:
    tr("named as told",lambda:float(p.digester_gas(s,digester="A").methane_production())); tr("function",lambda:float(aquakin.plant.biogas.digester_gas(p,s,digester="B").methane_production())); tr("wrong",lambda:p.digester_gas(s,digester="AA"))
ss=p.steady_state(); so=aquakin.PlantSolution(t=jnp.zeros(1),state=ss.state[None],plant=p,params=p.default_parameters()); tr("steady AB",lambda:evaluate_plant(p,so).digester)
