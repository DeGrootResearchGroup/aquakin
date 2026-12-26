"""SBR with a holding tank on day and hour clocks, over drains to the bottom, feed small / zero / variable. RIGHT: solves (main7 does) and both clocks agree."""
import warnings; warnings.simplefilter("ignore")
import aquakin, numpy as np, jax.numpy as jnp, itertools
from aquakin.plant import *
print(aquakin.__file__); m=aquakin.load_model_from_file("/tmp/claude-0/s/258095737608/scratchpad/pr/main/tests/fixtures/simple_model.yaml"); a=aquakin.load_model("asm1")
def go(mod,clock,Q,cap,ff,f0,T=1.,rt=1e-6,osc=0.):
    k={"d":1.,"h":24.}[clock]; p=Plant("p",time_unit=clock); X=["XI","XS","XB_H","XB_A","XP"] if mod is a else ["B"]
    p.add_unit(SBRUnit("r",mod,[SBRPhase("fill",.05*k,feed=True),SBRPhase("react",.08*k,kla=(240./k if mod is a else 0.)),SBRPhase("settle",.05*k,settle=True),SBRPhase("decant",.07*k,decant=True)],full_volume=40.,feed_flow=ff/k,decant_flow=150./k,settling=InterfaceSettling(v_settle=200./k,area=20.),particulate_species=X,initial_fraction=.5,conditions={"T":293.15},feed="storage",storage_volume=cap,storage_initial_fraction=f0))
    tt=np.linspace(0,2,401); C=np.tile(np.asarray(mod.concentrations(dict(SS=60.,XS=100.,XI=50.,SNH=25.,SALK=7.) if mod is a else dict(A=1.,B=2.))),(401,1)); u=1. if mod is a else 86400.
    p.add_influent("f",InfluentSeries(t=jnp.asarray(tt*u),Q=jnp.asarray(Q*(1+osc*np.sin(2*np.pi*tt*3))/u),C=jnp.asarray(C),model=mod),to="r.feed")
    s=p.solve((0,T*k),t_eval=jnp.asarray(np.linspace(0,T*k,41)),rtol=rt,integrator=aquakin.IntegratorConfig(max_steps=20000)); return np.asarray(s.unit_state("r"))
bad=0
for mod,Q,cap,ff,f0,osc in itertools.product((m,a),(40.,100.,250.),(12.,),(300.,),(.5,.01,.004),(0.,.9)):
    r=[]
    for c in "dh":
        try: r.append(go(mod,c,Q,cap,ff,f0,osc=osc))
        except Exception as e: r.append(None); print("FAIL",mod.name,"clock",c,"Q",Q,"cap",cap,"f0",f0,"osc",osc,type(e).__name__,str(e)[:110],flush=True); bad+=1
    if None not in [x if x is None else 1 for x in r]:
        e=np.max(np.abs(r[0]-r[1])/(np.abs(r[0]).max(0)+1e-9)); 
        if e>1e-3: print("clocks differ",mod.name,Q,cap,f0,osc,e)
print("failures",bad)
