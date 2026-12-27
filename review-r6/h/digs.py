"""One digester and two equal ones in parallel, each behind a mixer: the methane plant.evaluate reports."""
import warnings; warnings.simplefilter("ignore")
import jax.numpy as jnp, aquakin
from aquakin.plant import *
from aquakin.plant.performance import EvaluationSettings
M=aquakin.load_model("adm1"); print("VERSION","0.6.0" if "pkg060" in aquakin.__file__ else "#2183",flush=True)
F=dict(zip(M.species,map(float,M.default_concentrations())))
for n in (1,2):
    p=Plant("a",time_unit="d")
    for i in range(n):
        p.add_unit(ADM1DigesterUnit(f"d{i}",M,volume=3400.,conditions={"T":308.15})); p.add_unit(MixerUnit(f"m{i}",input_port_names=["in"],model=M)); p.connect(f"m{i}.out",f"d{i}.inlet")
        p.add_influent(f"f{i}",InfluentSeries.constant(M,Q=170.,T=288.15,**F),to=f"m{i}.in")
    s=p.solve(t_span=(0.,3.),t_eval=jnp.linspace(0,3,7))
    try:
        r=p.evaluate(s,settings=EvaluationSettings(channels=("COD",),roles={"effluent":"d0.effluent"})); d={a:getattr(r,a) for a in getattr(r,"__dataclass_fields__",{}) if a in ("energy","carbon","cost","biogas","digester","methane","heating")}; print(n,{a for a in r.__dataclass_fields__},str(d)[:600],flush=True); b=p.mass_balance(s,components=["COD"]); print("  balance",str(b)[:700],flush=True)
    except Exception as x: print(n,type(x).__name__,str(x)[:200],flush=True)
    try: g=p.digester_gas(s); print("  digester_gas ok",flush=True)
    except Exception as x: print("  digester_gas",type(x).__name__,str(x)[:160],flush=True)
