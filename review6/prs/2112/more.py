import warnings; warnings.simplefilter("ignore")
import aquakin, numpy as np, jax, jax.numpy as jnp, time, tempfile, os, pathlib
from aquakin.plant import *
from aquakin.plant.spec import check_spec
print(aquakin.__file__)
from aquakin.study.templates import project_templates,new_project
for t in project_templates():
    n=t["name"]; d=tempfile.mkdtemp()+"/x"; new_project(d,n)
    for f in pathlib.Path(d).rglob("flowsheet*.yaml"):
        try: r=check_spec(f); print("template",n,f.name,r["ok"],r["warnings"],[u["severity"] for u in r.get("unit_issues",[])])
        except Exception as e: print(n,f,type(e).__name__,str(e)[:200])
W=getattr
def warn(p): return p.check().warnings
def tank(m,infl,clock="d",tr=None,c=None,**k):
    p=Plant("p",time_unit=clock); p.add_unit(CSTRUnit("t",m,1000.,["in"],conditions=c or {"T":293.15})); p.add_influent("f",infl,to="t.in",**({"translator":tr} if tr else {})); return p
def show(tag,f):
    t0=time.time()
    try: print(f"-- {tag}: {f()}  [{time.time()-t0:.1f}s]")
    except Exception as e: print(f"-- {tag}: ERR {type(e).__name__} {str(e)[:250]}")
a3=aquakin.load_model("asm3"); a2=aquakin.load_model("asm2d"); a1=aquakin.load_model("asm1")
P=dict(XI=50.,XS=100.,XH=30.)
for c in "dhs": show(f"clock {c} short",lambda:warn(tank(a3,a3.influent(P,Q=100.),c)))
show("expression yearly solids only in winter",lambda:warn(tank(a3,InfluentExpression(a3,Q=100.,composition={"XI":"50*max(0, 0-cos(2*pi*t/365))"}))))
show("expr h clock",lambda:warn(tank(a3,InfluentExpression(a3,Q=100.,composition={"XI":"50"}),"h")))
D=tempfile.mkdtemp()
def ext(base,extra):
    f=f"{D}/m{time.time_ns()}.yaml"; open(f,"w").write("model: {name: d%d, extends: %s}\n"%(time.time_ns()%1000,base)+extra); return aquakin.load_model_from_file(f)
iss="species:\n  - {name: XISS, units: %s, default_concentration: 0.0, phase: particulate, description: inorganic, composition: {}}\n"
for b,m0 in (("asm1",a1),("asm2d",a2),("asm3",a3)):
    for u in ("g_TSS/m3","g/m3","kg/m3","mol/m3","g_COD/m3","g_N/m3"):
        def f():
            m=ext(b,iss%u); st=m.lumped_tss; out=[]
            for comp in ({"XISS":10.},{"XISS":10.,"XI":10.},{"XISS":10.,"XI":10.,**({st:17.5} if st else {})}):
                out.append(warn(tank(m,m.influent(comp,Q=1.))))
            return out
        show(f"{b}+XISS {u}",f)
show("asm2d reagent XMeOH no XTSS",lambda:None)
# translated influent: asm1 feed into asm3 plant, translator forgetting XSS
class T:
    source_model=a1; target_model=a3
    def translate(self,C,digester_pH=None):
        o=jnp.zeros(a3.n_species); return o.at[a3.species_index["XI"]].set(C[a1.species_index["XI"]]).at[a3.species_index["SALK"]].set(7.)
show("translated influent dropping XSS",lambda:warn(tank(a3,a1.influent(dict(XI=50.),Q=1.),tr=T())))
