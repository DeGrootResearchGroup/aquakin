from lib import *
from aquakin.plant import Plant, CSTRUnit
from aquakin.plant.influent import InfluentSeries
def p(u,cN,k): return f"""
model: {{name: dn, version: "1", description: d}}
species:
  - {{name: S, units: g_COD/m3, default_concentration: 100, composition: {{COD: 1.0}}}}
  - {{name: NO3, units: {u}, default_concentration: {k}, composition: {{COD: {-64/14*cN!r}, N: {cN!r}}}, nitrogen_form: oxidized, excluded_from_lab_cod: true}}
  - {{name: X, units: g_COD/m3, default_concentration: 10, composition: {{COD: 1.0}}}}
parameters: {{mu: {{value: 1, units: 1/d}}}}
reactions: [{{name: dn, rate: "mu*[X]", stoichiometry: {{S: -2, X: 1, NO3: {-(1/40)*14/cN!r}}}}}]
"""
for u,cN,k in (("g_N/m3",1.0,40),("mol/m3",14.0,40/14),("g/m3",14/62,40*62/14)):
    def f():
        m,w=load(p(u,cN,k)); pl=Plant("p",time_unit="d"); pl.add_unit(CSTRUnit("t",m,volume=100.,input_port_names=["in"]))
        pl.add_influent("in",InfluentSeries.constant(m,Q=200.,S=100.,NO3=k,X=10.),to="t.in"); pl.name_stream if 0 else None
        s=pl.solve((0.,2.),t_eval=np.linspace(0,2,41)); b=pl.mass_balance(s); return str(b)[:700]
    T(u,f)
