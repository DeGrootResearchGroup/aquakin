from lib import *
import shutil, yaml, dataclasses
from aquakin.plant import model_edit as me
def P(l,f):
    try:
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always"); v=f()
        w=[str(x.message)[:400] for x in ws if "unclosed" not in str(x.message)]
        print(f"[{l}]",v,("| WARN "+" || ".join(w)) if w else "")
    except Exception as e: print(f"[{l}] {type(e).__name__}: {str(e)[:500]}")
    sys.stdout.flush()
# 1 absent minerals by hand
def mn(Ksp=6.0,A=1e-3,order=1,seed=1e-6,extra="",lim=""): return f'''
model: {{name: mx}}
species:
  - {{name: M, units: mol/L, default_concentration: {A}}}
  - {{name: Z, units: mol/L, default_concentration: {A}}}
  - {{name: X_MZ, units: mol/L, default_concentration: {seed}}}
  - {{name: S0, units: mol/L, default_concentration: 0.0}}
conditions:
  - {{name: T, units: K, default: 298.15}}
  - {{name: pH, units: "-", default: 7.0}}
clip_negative_states: true
{lim}
precipitation:
  temperature_units: kelvin
  minerals:
    - name: MZ
      pKsp: {Ksp}
      order: {order}
      solid: X_MZ
      rate_constant: {{value: 5.0, units: 1/h}}
      ions:
        - {{species: M, molar_mass: 1, count: 1, charge: 1}}
        - {{species: Z, molar_mass: 1, count: 1, charge: 1}}
{extra}'''
for K,A,lab in ((6.0,2e-3,"sat 2x: rate 5*(2-1)=5/h"),(6.0,5e-4,"under"),(6.0,1.0005e-3,"just above .05% -> 0.0025/h"),(6.,1e-3,"at eq")):
    m,_=load(mn(K,A)); C0=m.concentrations({"X_MZ":0.0})
    P("absent "+lab,lambda: np.asarray(aquakin.BatchReactor(m,m.default_conditions()).solve(C0,t_span=(0,1.)).C[-1]))
m,_=load(mn(6.,1e-3,extra="reactions:\n  - {name: rel, rate: 'kr*[S0]', stoichiometry: {S0: -1, M: 1}}\nparameters:\n  kr: {value: 1.0, units: 1/h}"))
C0=m.concentrations({"X_MZ":0.0,"M":0.0,"S0":4e-3})
P("becomes sat later",lambda: np.asarray(aquakin.BatchReactor(m,m.default_conditions()).solve(C0,t_span=(0,3.)).C[-1]))
P("becomes sat later, t_eval",lambda: np.asarray(aquakin.BatchReactor(m,m.default_conditions()).solve(C0,t_span=(0,3.),t_eval=jnp.linspace(0,3,31)).C[-1]))
C1=m.concentrations({"M":0.0,"S0":4e-3})
P("with seed",lambda: np.asarray(aquakin.BatchReactor(m,m.default_conditions()).solve(C1,t_span=(0,100.)).C[-1]))
# 2 no-op / value edits roundtrip on all shipped models
names=[n for n in aquakin.schema.loader.shipped_model_names()] if hasattr(aquakin.schema,"loader") else []
for n in ([] if __name__!="__main__" else names):
    def f():
        d=me.model_document(n); m0=aquakin.load_model(n)
        ed={"parameters":{},"reactions":{}}
        for p in d["parameters"]:
            if p["reaction"] is None: ed["parameters"][p["name"]]={"value":p["value"],"units":p["units"]}
            else: ed["reactions"].setdefault(p["reaction"],{}).setdefault("parameters",{})[p["name"]]={"value":p["value"],"units":p["units"]}
        for r in d["reactions"]:
            e=ed["reactions"].setdefault(r["name"],{}); e["rate"]=r["rate"]; e["stoichiometry"]={x["species"]:x["value"] for x in r["stoichiometry"]}
        errs=[]; dest=__import__("pathlib").Path(D)/f"{n}_e.yaml"
        text,errs=me._edit_errors(n,None,ed,f"{n}_e",dest)
        if errs: return errs[:3]
        dest.write_text(text); m1=aquakin.load_model_from_file(str(dest))
        return (m1.parameters==m0.parameters, float(np.max(np.abs(dc(m1)-dc(m0)))), len(d["parameters"]),len(m0.parameters))
    P("edit "+n,f)
