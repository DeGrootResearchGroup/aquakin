import warnings; warnings.simplefilter("ignore")
import aquakin,shutil,pathlib,sys,yaml,jax.numpy as jnp
from aquakin.plant import *
from aquakin.study import *
print(aquakin.__file__); W=pathlib.Path("2062/"+sys.argv[1]).absolute(); mode=sys.argv[2]
T={"t_span":[0,2],"t_eval":{"start":0,"stop":2,"num":41}}; G={"grid_factor":.4,"costs":{"ghg_price":.1}}
def show(f):
    try:
        c=check_study(f); print("==",f.parent.parent.name,f.name,c.state,c.reasons)
    except Exception as e: print("==",f.name,"ERR",type(e).__name__,str(e)[:300]); return
    try: r=repr(study_results(f)); import re; print("   results len",len(r),re.findall(r"[^,{(]*n2o[^,}]*",r)[:8])
    except Exception as e: print("   RES",type(e).__name__,str(e)[:300])
    for g in sorted((f/"results").rglob("*")):
        if g.name in("comparison.csv","evaluation.yaml","figures.csv","summary.yaml","results.yaml"): print("--",g.relative_to(f)); print("\n".join(l for l in g.read_text().splitlines() if "comparison" in g.name or "arbon" in l or "n2o" in l or "N2O" in l or "co2e" in l)[:2500])
if mode=="make":
    shutil.rmtree(W,ignore_errors=True)
    for mn in("asm1","asm3_2step_n2o"):
        w=W/mn; w.mkdir(parents=True); m=aquakin.load_model(mn); p=Plant("p",time_unit="d"); k=dict(stripped={"SN2O":1.0},species="SO2") if "n2o" in mn else {}; C={"T":293.15}|({"pH":7.2} if k else {})
        p.add_unit(CSTRUnit("t",m,500.,["in"],aeration=Aeration(kla=120.,**k),conditions=C)); f=dict(SS=60.,XS=60.,XI=30.,SNH=30.,SNH4=30.,SALK=9.,XH=300.,XB_H=300.,XAOB=60.,XNOB=20.)
        p.add_influent("f",InfluentSeries.constant(m,Q=1000.,**{a:b for a,b in f.items() if a in m.species_index}),to="t.in"); p.register_stream("effluent","t.out"); p.to_spec(w/"flowsheet.yaml")
        for n,d in {"sim":{"kind":"simulate","time":T,"streams":["effluent"]},"ev":{"kind":"evaluate","simulation":"sim",**G},"sc":{"kind":"scenarios","time":T,"streams":["effluent"],**G,"scenarios":{"hi":{"t.kla":240.},"off":{"t.kla":0.}}}}.items():
            s=w/"studies"/n; s.mkdir(parents=True); (s/"study.yaml").write_text(yaml.safe_dump({"study":d}))
            try: run_study(s)
            except Exception as e: print("RUN",n,type(e).__name__,str(e)[:400])
for w in ("asm1","asm3_2step_n2o"):
    for n in ("sim","ev","sc"): show(W/w/"studies"/n)
