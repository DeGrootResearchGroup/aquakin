"""Rate constants spelled 1/day beside 1/h (and 1/d beside 1/hr) in one model, in a plant on days.
S decays at k_s = 0.5 per day; X is an unrelated species decaying per hour. HRT 1 d, feed S = 10.
Right: S = 10/(1+0.5) = 6.667 for the per-day constant; 10/(1+12) = 0.769 for a per-hour one."""
import warnings, tempfile, pathlib, numpy as np
warnings.simplefilter("ignore")
import aquakin
T="""model: {{name: m, version: "1", description: d, references: []}}
species:
  - {{name: S, description: s, units: g/m3, default_concentration: 0.0}}
  - {{name: X, description: x, units: g/m3, default_concentration: 0.0}}
reactions:
  - name: r1
    description: a
    rate: "ks*[S]"
    parameters: {{ks: {{value: 0.5, units: "{u1}"}}}}
    stoichiometry: {{S: -1}}
  - name: r2
    description: b
    rate: "kx*[X]"
    parameters: {{kx: {{value: 0.1, units: "{u2}"}}}}
    stoichiometry: {{X: -1}}
"""
from aquakin.plant import Plant, CSTRUnit
from aquakin.plant.influent import InfluentSeries
for u1,u2,right in [("1/d","1/d",6.667),("1/d","1/h",None),("1/day","1/h",6.667),("1/hr","1/d",0.769),("1/hr","1/hr",.769)]:
    p=pathlib.Path(tempfile.mkdtemp())/"m.yaml"; p.write_text(T.format(u1=u1,u2=u2))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m=aquakin.load_model_from_file(str(p))
        pl=Plant("p",time_unit="d")
        pl.add_unit(CSTRUnit("tank",m,volume=100.0,input_port_names=["inlet"]))
        pl.add_influent("feed",InfluentSeries.constant(m,Q=100.0,S=10.0,units={"Q":"m3/d"}),to="tank.inlet")
        ss=pl.steady_state()
    st=ss
    print(u1,u2,"time_unit",m.time_unit,"S=",round(float(ss.state[0]),4), "right",right,"model.check_units",m.check_units(),"plant.check ok/units",[str(i)[:60] for i in pl.check_units().issues],"warnings",[str(x.message)[:80] for x in w])
