exec(open("r1.py").read().split("d=proj(\"a\"")[0].replace('"w1"','"w5c"'))
import traceback
d=proj("a",m="m",src="models/m.yaml",c="A: 30.0",x=", conditions: {T: 293.15}")
storm="t,Q,A\n0,100,30\n3,100,30\n3,400,60\n6,400,60\n6,100,30\n10,100,30\n"
p=aquakin.Plant.from_spec(d/"flowsheet.yaml"); print([x for x in p.parameter_names() if x.startswith("feed")])
def go(n,cfg):
    s=st(d,n,cfg,storm=storm)
    try: run_study(s); print(n,"ok",read_table(s/"results/comparison.csv"))
    except Exception as e: f=traceback.extract_tb(e.__traceback__)[-1]; print(n,type(e).__name__,e,f.filename.split("/")[-1],f.lineno)
    print("  status",str(check_study(s))[:200])
T={"t_span":[0,10],"t_eval":{"start":0,"stop":10,"num":101}}
b=dict(kind="scenarios",time=T,streams=["effluent"],channels=["A","Q"])
go("one",dict(b,scenarios={"storm":{"influents":{"feed":"storm.csv"}},"more":{"feed.Q":150.0}}))
go("fac",dict(b,scenarios={"storm":{"influents":{"feed":"storm.csv"}},"more":{"feed.Q_factor":1.5}}))
go("same",dict(b,scenarios={"storm":{"influents":{"feed":"storm.csv"},"feed.Q":150.0}}))
# T load
F2=F.replace("Q: 100.0,","Q: 100.0, T: 293.15,"); (d/"flowsheet.yaml").write_text(F2%dict(m="m",src="models/m.yaml",c="A: 30.0",x=", conditions: {T: 293.15}"))
go("tl",dict(kind="scenarios",scenarios={"x":{}},streams=["effluent"],channels=["A","T"]))
# kg + g own channel
(d/"models/m.yaml").write_text(M.replace("description: b, units: g/m3","description: b, units: kg/m3").replace("B: 0.5","B: 0.0005"))
(d/"flowsheet.yaml").write_text(F%dict(m="m",src="models/m.yaml",c="A: 30.0",x=", conditions: {T: 293.15}"))
go("kg",dict(kind="scenarios",scenarios={"x":{}},streams=["effluent"],channels=["A","B","AB = [A] + 2*[B]"],limits=[dict(stream="effluent",channel="AB = [A] + 2*[B]",max=20,basis="mean")]))
from aquakin.plant.measures import channel_unit
m=aquakin.load_model_from_file(d/"models/m.yaml")
try: print(channel_unit(m,"AB = [A] + 2*[B]","d"))
except Exception as e: print("channel_unit",e)
import sys; from aquakin.plant import EvaluationSettings
p=aquakin.Plant.from_spec(d/"flowsheet.yaml"); print("python evaluate",p.evaluate(p.run_to_steady_state().solution,settings=EvaluationSettings(channels=("A","AB = [A] + 2*[B]"))).effluent)
tt=np.linspace(.1,2,6)
s=st(d,"cal",dict(kind="calibrate",free=["m.d.k"],observables=[dict(stream="effluent",channels=["AB = [A] + 2*[B]"])],data="data.csv",sigma=1.0),data="t,effluent.AB\n"+"\n".join(f"{a},{15*(1-np.exp(-2*a))}" for a in tt))
try: run_study(s); print("study cal ran",study_results(s)["summary"].get("fitted"))
except Exception as e: print("study cal",type(e).__name__,e)
