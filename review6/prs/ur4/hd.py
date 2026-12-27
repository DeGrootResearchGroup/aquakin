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
for clock,k in (("d",1.),("h",24.)):
    for ser in (False,True):
        p,_=plant(["A","B"],series=ser,feedT=290.15,clock=clock); s=p.solve((0.,2.*k),t_eval=jnp.linspace(0,2*k,9),rtol=1e-8,atol=1e-10)
        e=p.evaluate(s); print(e.notes[:4], str(e)[:300]); print(clock,"series" if ser else "parallel",{a:float(b) for a,b in e.digester.items()},"mixing",e.energy.get("mixing"))
