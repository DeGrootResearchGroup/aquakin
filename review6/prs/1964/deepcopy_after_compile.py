"""Alone: copy.deepcopy of a plant and of a solution, before and after plant.compile() is called on the plant. RIGHT: as before the call."""
import warnings; warnings.simplefilter("ignore")
import copy, aquakin, numpy as np, jax.numpy as jnp
from aquakin.plant import *
print(aquakin.__file__); m=aquakin.load_model("asm1")
def build():
    p=Plant("p",time_unit="d"); p.add_unit(CSTRUnit("t",m,1000.,["in"],aeration=Aeration(do_setpoint=2.),conditions={"T":293.15})); p.add_influent("f",InfluentSeries.constant(m,Q=1000.,SS=60.,SNH=25.,SALK=7.),to="t.in"); return p
def tr(n,f):
    try: print(f"{n:38s}",f())
    except Exception as e: print(f"{n:38s}","GOT",type(e).__name__,str(e)[:150])
p=build(); run=lambda q:round(float(q.solve((0,.1),t_eval=jnp.array([0.,.1])).state[-1,1]),8)
s=p.solve((0,.1),t_eval=jnp.array([0.,.1]))
tr("deepcopy(plant)",lambda:run(copy.deepcopy(p))); tr("deepcopy(solution)",lambda:float(copy.deepcopy(s).state[-1,1]))
if hasattr(p,"compile"):
    c=p.compile(); print("plant.compile() called"); s2=p.solve((0,.1),t_eval=jnp.array([0.,.1]))
    tr("deepcopy(plant)",lambda:run(copy.deepcopy(p))); tr("deepcopy(solution made before)",lambda:float(copy.deepcopy(s).state[-1,1])); tr("deepcopy(solution made after)",lambda:float(copy.deepcopy(s2).state[-1,1]))
    tr("deepcopy(compiled)",lambda:run(copy.deepcopy(c))); tr("deepcopy(solution of compiled)",lambda:float(copy.deepcopy(c.solve((0,.1),t_eval=jnp.array([0.,.1]))).state[-1,1]))
    a,b=p.to_spec(),c.to_spec(); print("spec diffs",[k for k in a if a[k]!=b[k]], a.get("units")==b.get("units"))
    for f in ("parameter_names","state_names","list_units","list_streams"): print(f, getattr(p,f)()==getattr(c,f)(), type(getattr(p,f)()).__name__,type(getattr(c,f)()).__name__)
