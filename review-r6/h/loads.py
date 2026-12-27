"""Loads, a load limit and two digesters: the same plant in days and in hours."""
import warnings; warnings.simplefilter("ignore")
import jax.numpy as jnp, aquakin
from aquakin.plant import *
from aquakin.plant.performance import EvaluationSettings, Limit
A=aquakin.load_model("asm1"); print("VERSION","0.6.0" if "pkg060" in aquakin.__file__ else "#2183",flush=True)
for c,k in (("d",1.),("h",24.)):
    p=Plant("p",time_unit=c); p.add_unit(CSTRUnit("t",A,volume=1000.,input_port_names=["in"],conditions={"T":293.15},aeration=Aeration(kla=100./k)))
    p.add_influent("f",InfluentSeries.constant(A,Q=500.,SS=60.,SNH=30.,XS=100.,XI=40.,XB_H=10.,SALK=7.,units={"Q":"m3/d"}),to="t.in"); p.register_stream("effluent","t.out") if hasattr(p,"register_stream") else None
    s=p.solve(t_span=(0.,2*k),t_eval=jnp.linspace(0,2*k,21))
    try:
        e=p.evaluate(s,settings=EvaluationSettings(channels=("COD","SNH"),limits=(Limit("effluent","COD",20.,basis="load"),)))
        print(c,{n:(round(v["load"],3),v.get("load_unit")) for n,v in e.effluent.items()},"limit 20 passed:",[x.passed for x in e.compliance],[n for n in e.notes if "limit" in n.lower() or "load" in n.lower()][:2],flush=True)
    except Exception as x: print(c,type(x).__name__,str(x)[:300],flush=True)
M=aquakin.load_model("adm1")
def dig(n):
    p=Plant("a",time_unit="d")
    for i in range(n): p.add_unit(ADM1DigesterUnit(f"d{i}",M,volume=3400.)); p.add_influent(f"f{i}",InfluentSeries.constant(M,Q=170.),to=f"d{i}.inlet")
    s=p.solve(t_span=(0.,3.),t_eval=jnp.linspace(0,3,7)); 
    try: r=p.evaluate(s,settings=EvaluationSettings(channels=())); return {k:v for k,v in getattr(r,"biogas",{}).items()} or [a for a in dir(r) if not a.startswith("_")]
    except Exception as x: return f"{type(x).__name__}: {str(x)[:200]}"
for n in (1,2): print(n,"digesters",str(dig(n))[:300],flush=True)
