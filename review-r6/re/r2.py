import warnings, shutil, pathlib, numpy as np, yaml, aquakin
exec(open("r1.py").read().split("d=proj(\"a\"")[0].replace('"w1"','"w2"'))
from aquakin.plant import EvaluationSettings
d=proj("a",m="m",src="models/m.yaml",c="A: 30.0",x=", conditions: {T: 293.15}")
storm="t,Q,A\n0,100,30\n3,100,30\n3,400,60\n6,400,60\n6,100,30\n10,100,30\n"
# k=1: steady 100: A=30*1/(1+1)=15; storm plateau 60*4/5=48; mean Q=100+300*3/10=190
lim=[dict(stream="effluent",channel="A",max=20,basis=b) for b in("max","mean","time_above")]
def ev(f): y=yaml.safe_load(f.read_text()); return {k:y["effluent"][k] for k in("A","Q")}, y.get("compliant"), y.get("window"), y["notes"]
for te in (None,{"start":0,"stop":10,"num":1001}):
    T={"t_span":[0,10]}|({"t_eval":te} if te else {})
    n="g" if te else "n"
    s=st(d,"sc"+n,dict(kind="scenarios",scenarios={"storm":{"influents":{"feed":"storm.csv"}}},initial_state="steady",time=T,streams=["effluent"],channels=["A","Q"],limits=lim),storm=storm)
    m=st(d,"si"+n,dict(kind="simulate",influents={"feed":"storm.csv"},initial_state="steady",time=T,streams=["effluent"]),storm=storm)
    e=st(d,"ev"+n,dict(kind="evaluate",simulation="si"+n,channels=["A","Q"],limits=lim))
    for x in (s,m,e):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always"); run_study(x)
        c=check_study(x); print(x.name,c.state,"warnings",[str(i.message)[:100] for i in w],c.warnings)
    print("SCEN",read_table(s/"results/comparison.csv")); print("  ",ev(s/"results/scenarios/storm/evaluation.yaml")); print("EVAL",ev(e/"results/evaluation.yaml")); print((e/"results/compliance.csv").read_text())
p=aquakin.Plant.from_spec(d/"flowsheet.yaml")
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always"); sol=p.solve((0.,10.)); r=p.evaluate(sol,settings=EvaluationSettings(channels=("A","Q")))
    print("python",sol.t,r.effluent,[str(i.message)[:100] for i in w]); print(str(r)[:900])
from aquakin.study.size import *
import aquakin.study.size as z; print([n for n in dir(z) if "size" in n or "estim" in n])
f=[getattr(z,n) for n in dir(z) if n.startswith(("estimate","results","study_size"))][0]; print(f(d/"studies/scn"))
