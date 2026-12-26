"""A model whose rate constants are in 1/hr (or 1/hour, 1/day) put in a plant whose clock is days."""
from lib import *
from aquakin.plant import Plant, CSTRUnit
from aquakin.plant.influent import InfluentSeries
warnings.simplefilter("always")
Q="""
model: {name: hr}
species: [{name: S, units: g/m3, default_concentration: 10.0}]
parameters: {k: {value: 0.5, units: %s}}
reactions: [{name: decay, rate: "k*[S]", stoichiometry: {S: -1}}]
"""
for u,per_day in [("1/h",12.0),("1/hr",12.0),("1/hour",12.0),("1/day",0.5),("1/sec",43200.)]:
    m,_=load(Q%u)
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        pl=Plant("p",time_unit="d")
        pl.add_unit(CSTRUnit("t",m,volume=100.0,input_port_names=["in"]))
        pl.add_influent("in",InfluentSeries.constant(m,Q=100.0,S=10.0,units={"Q":"m3/d"}),to="t.in")
        ss=pl.steady_state(); S=float(ss.state[0])
        rep=pl.check_units()
    print(f"{u:8s} model.time_unit={m.time_unit}  steady S={S:.4f}  right (HRT 1 d) = {10/(1+per_day):.4f}  solve warnings={[str(x.message)[:200] for x in ws if 'x64' not in str(x.message)]}  check_units={[str(i)[:220] for i in rep.issues]}")
