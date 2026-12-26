from lib import *
from aquakin.plant import Plant, CSTRUnit, check_spec
from aquakin.plant.influent import InfluentSeries
def Q(u,extra=""): return f"""
model: {{name: hr, version: "1", description: d}}
species: [{{name: S, units: g/m3, default_concentration: 10.0}}]
parameters: {{k: {{value: 0.5, units: {u}}}, k2: {{value: 0.0, units: {extra or u}}}}}
reactions: [{{name: decay, rate: "k*[S] + k2*[S]", stoichiometry: {{S: -1}}}}]
"""
def plant(m,tu="d"):
    pl=Plant("p",time_unit=tu) if tu else Plant("p")
    pl.add_unit(CSTRUnit("t",m,volume=100.0,input_port_names=["in"]))
    pl.add_influent("in",InfluentSeries.constant(m,Q=100.0,S=10.0,units={"Q":"m3/d"}),to="t.in"); return pl
for u,e,right in [("1/h","",10/13),("1/hr","",10/13),("h-1","",10/13),("hr-1","",10/13),("1/hour","",10/13),("1/day","",10/1.5),("1/sec","",10/43201),("1/day","1/h",10/1.5),("1/d","1/h",10/1.5),("1/d","1/hr",10/1.5)]:
    def f():
        m,w=load(Q(u,e)); 
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always"); pl=plant(m); s=float(pl.steady_state().state[0])
        c=pl.check(); r=[str(i)[:110] for i in pl.check_units().issues]
        b=aquakin.BatchReactor(m,m.default_conditions()).solve(m.default_concentrations(),t_span=(0.,2.))
        out=f"tu={m.time_unit} S={s:.4f} right {right:.4f} loadw={w} solvew={[str(x.message)[:120] for x in ws if 'x64' not in str(x.message)]} check.ok={c.ok} unit_issues={[str(i)[:60] for i in c.unit_issues]} net.check_units={[str(x)[:120] for x in m.check_units()]} cov={aquakin.units_coverage(m)} batch(t=2)={float(b.C[-1,0]):.3f}"
        try: aquakin.BatchReactor(m,m.default_conditions()).solve(m.default_concentrations(),t_span=(0.,2.),time_unit="h"); out+=" time_unit=h ok"
        except Exception as x: out+=" time_unit=h:"+str(x)[:70]
        return out
    T(f"{u} {e}",f)
print(load(Q("1/hr"))[0].summary()[:200])
m,_=load(Q("1/hr"),name="hr.yaml")
with warnings.catch_warnings(record=True) as ws:
    warnings.simplefilter("always"); pl=plant(m,None); s=float(pl.steady_state().state[0]); print("no time_unit",s,[str(x.message)[:200] for x in ws])
import yaml
sp=plant(m).to_spec(); r=check_spec(sp) ; print("check_spec",type(r),str(r)[:900])
