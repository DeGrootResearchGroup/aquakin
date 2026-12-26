import warnings; warnings.simplefilter("ignore")
import copy, traceback, aquakin, jax.numpy as jnp
from aquakin.plant import *
print(aquakin.__file__); m=aquakin.load_model("asm1"); C={"T":293.15}
def go(tag,a,solve):
    p=Plant("p",time_unit="d"); p.add_unit(CSTRUnit("t",m,1000.,["in"],aeration=a,conditions=C)); p.add_influent("f",InfluentSeries.constant(m,Q=1000.,SS=60.,SNH=25.,SALK=7.),to="t.in")
    if solve=="check": p.check()
    if solve=="solve": p.solve((0,.1),t_eval=jnp.array([0.,.1]))
    if solve=="steady": p.steady_state()
    try: copy.deepcopy(p); print(tag,solve,"ok")
    except Exception as e: print(tag,solve,"GOT",type(e).__name__,e); return traceback.format_exc()
for tag,a in (("DO control",Aeration(do_setpoint=2.)),("fixed kLa",Aeration(kla=100.)),("no air",None)):
    for s in ("fresh","check","steady","solve"): tb=go(tag,a,s)
print(tb)
from aquakin.plant.bsm import build_bsm1
p=build_bsm1(m); 
try: copy.deepcopy(p); print("bsm1 fresh ok")
except Exception as e: print("bsm1 fresh",e)
