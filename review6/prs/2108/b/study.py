exec(open("2108/b/pre.py").read())
import shutil,pathlib,yaml,subprocess,json,csv
from aquakin.study import *
B=pathlib.Path("2108/b").absolute(); w=B/"proj"; shutil.rmtree(w,ignore_errors=True); w.mkdir()
sc=B/"site"; sc.mkdir(exist_ok=True); (sc/"sitecustomize.py").write_text('''
import sys, importlib.abc, importlib.util
class F(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path,target=None):
        if name!="aquakin.plant.colored": return None
        sys.meta_path.remove(self); s=importlib.util.find_spec(name); ex=s.loader.exec_module
        def run(m):
            ex(m); import numpy as np
            m.wiring_pattern=lambda p:np.zeros((p._total_state_size,)*2,dtype=bool); m._times_inputs_change=lambda *a,**k:[]; print("PATTERN BROKEN",file=sys.stderr)
        s.loader.exec_module=run; return s
sys.meta_path.insert(0,F())
''')
p=tiny(); shutil.copy(TREE+"/tests/fixtures/simple_model.yaml",w/"simple_model.yaml"); p.register_stream("effluent","late")if 0 else None; p.to_spec(w/"flowsheet.yaml"); print((w/"flowsheet.yaml").read_text()[:1500])
q=p.default_parameters(); t=np.linspace(1,33,9); s=p.solve((0.,33.),jnp.asarray(t),params=q.at[0].multiply(1.2)); out=[k for k in ("late.out","late")]
for o in out:
    try: Z=np.asarray(s.stream(o).C)[:,0]; so=o; break
    except Exception as e: print(o,str(e)[:200])
print(so,Z)
def mk(n,d):
    f=w/"studies"/n; f.mkdir(parents=True); (f/"study.yaml").write_text(yaml.safe_dump({"study":d})); 
    csv.writer(open(f/"data.csv","w")).writerows([["t",so+".A"],*zip(t.tolist(),(Z+.05*np.random.default_rng(1).normal(size=9)).tolist())]); return f
I={"colored_jacobian":True}; K="simple_decay.A_to_B.k"
S={"cal":dict(kind="calibrate",free=[K],observables=[{"stream":so,"channels":["A"]}],data="data.csv",sigma=.05,laplace=True,use_priors=False,integrator=I),
 "fis":dict(kind="fisher",free=[K],observables=[{"stream":so,"channels":["A"]}],t_obs={"start":1,"stop":33,"num":9},t_span=[0,33],sigma=.05,sensitivity="reverse",integrator=I),
 "post":dict(kind="posterior",fit="cal",n_chains=2,n_draws=10,n_warmup=10)}
env=dict(os.environ,PYTHONPATH=f"{sc}:{TREE}")
for n,d in S.items():
    f=mk(n,d); r=subprocess.run([sys.executable,"-m","aquakin","study","run",str(f)],env=env,capture_output=True,text=True,stdin=subprocess.DEVNULL); print("==",n,r.returncode,"broken" if "PATTERN BROKEN" in r.stderr else "NOT BROKEN","| log mentions",r.stderr.count("sparsity pattern"),r.stdout.count("sparsity pattern"),"|",r.stdout[-300:],r.stderr[-300:] if r.returncode else "")
    R=yaml.safe_load(open(f/"run.yaml")) if (f/"run.yaml").exists() else {}; print("  run.yaml warnings",[(x.get("class"),x.get("message","")[60:140],x.get("left_out")) for x in R.get("warnings",[])])
    try: a=study_results(f); print("  study_results warnings",str(a.get("warnings",a.get("summary",{})) if isinstance(a,dict) else a)[:300])
    except Exception as e: print(type(e).__name__,str(e)[:200])
os.environ["PYTHONPATH"]=env["PYTHONPATH"]; sys.path.insert(0,TREE)
from aquakin_ui.worker import AquakinWorker
a=AquakinWorker()
try:
    b=json.dumps(a.request("study_results",path=str(w/"studies/cal")),default=str); print("editor results mention",b.count("sparsity pattern")); b=json.dumps(a.request("list_studies",project=str(w)),default=str); print("list_studies mention",b.count("sparsity pattern"))
finally: a.stop()
r=subprocess.run([sys.executable,"-m","aquakin","study","run","--json",str(w/"studies/fis"),"--replace"],env=env,capture_output=True,text=True,stdin=subprocess.PIPE if 0 else subprocess.DEVNULL); print("--json",r.returncode,r.stdout[-900:],r.stderr[-300:])
