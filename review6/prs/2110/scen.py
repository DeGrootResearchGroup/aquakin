import warnings; warnings.simplefilter("ignore")
import aquakin,shutil,pathlib,sys,yaml,csv,jax.numpy as jnp
from aquakin.plant import *
from aquakin.study import *
print(aquakin.__file__); w=pathlib.Path(sys.argv[1]).absolute(); shutil.rmtree(w,ignore_errors=True); w.mkdir(parents=True)
a1=aquakin.load_model("asm1"); C={"T":293.15}; p=Plant("p",time_unit="d")
p.add_unit(CSTRUnit("t",a1,1000.,["in","ras"],aeration=Aeration(kla=120.),conditions=C)); p.add_unit(IdealClarifier("c",a1,underflow_Q=1000.)); p.add_unit(SetpointSplitter("s",a1,{"waste":40.},remainder_port="ras"))
p.add_influent("f",InfluentSeries.constant(a1,Q=1000.,SS=60.,XS=100.,XI=50.,SNH=25.,SALK=7.,XB_H=20.),to="t.in"); p.connect("t","c"); p.connect("c.underflow","s"); p.connect("s.ras","t.ras"); p.register_stream("effluent","c.overflow"); p.register_stream("wastage","s.waste"); p.to_spec(w/"flowsheet.yaml")
def st(n,d):
    f=w/"studies"/n; f.mkdir(parents=True); (f/"study.yaml").write_text(yaml.safe_dump({"study":d})); 
    try: run_study(f); print("==",n,check_study(f).state)
    except Exception as e: print("==",n,"ERR",type(e).__name__,str(e)[:300]); return
    for g in sorted((f/"results").rglob("*")):
        if g.suffix in(".yaml",".csv") and g.name in("comparison.csv","evaluation.yaml","scenarios.yaml"): print("--",g.name); print(g.read_text()[:6000])
T={"t_span":[0,5],"t_eval":{"start":0,"stop":5,"num":21}}
st("sim",{"kind":"simulate","time":T,"streams":["effluent","wastage"]})
st("ev",{"kind":"evaluate","simulation":"sim","limits":[{"stream":"effluent","channel":"TSS","max":30.}]})
st("sc",{"kind":"scenarios","time":T,"streams":["effluent"],"limits":[{"stream":"effluent","channel":"TSS","max":30.}],"scenarios":{"hi":{"t.kla":240.},"lo":{"t.kla":60.}}})
for t in ("",):
    st("st",{"kind":"scenarios","streams":["effluent"],"scenarios":{"hi":{"t.kla":240.},"off":{"t.kla":0.}}})
