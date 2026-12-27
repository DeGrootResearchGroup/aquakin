import warnings, sys, os, time, threading
import jax, jax.numpy as jnp, numpy as np, aquakin
from aquakin import IntegratorConfig
from aquakin.plant import *
from aquakin.plant import colored
from aquakin.plant.mixer import SetpointSplitter
from aquakin.plant.influent import InfluentSeries
TREE=os.path.dirname(os.path.dirname(aquakin.__file__))
sm=aquakin.load_model_from_file(TREE+"/tests/fixtures/simple_model.yaml")
_wp,_ti=colored.wiring_pattern,colored._times_inputs_change
def break_():
    colored.wiring_pattern=lambda p:np.zeros((p._total_state_size,)*2,dtype=bool); colored._times_inputs_change=lambda *a,**k:[]
def mend(): colored.wiring_pattern,colored._times_inputs_change=_wp,_ti
def tank(n,V=200.): return CSTRUnit(n,sm,volume=V,input_port_names=["in"],conditions={k:v for k,v in {"T":293.15,"pH":7.}.items() if k in sm.conditions_required})
START=30.
def tiny(n=3,extra=()):
    p=Plant("tiny",time_unit="s"); p.add_unit(MixerUnit("mix",["feed"],sm)); N=[f"t{i}" for i in range(n)]
    for x in N: p.add_unit(tank(x))
    p.add_unit(SetpointSplitter("pump",sm,{"on":f"300*step(t-{START})"},remainder_port="out")); p.add_influent("feed",InfluentSeries.constant(sm,{"A":100.},Q=400.),to="mix.feed")
    L=["mix",*N,"pump"]; [p.connect(a,b) for a,b in zip(L,L[1:])]; p.add_unit(StorageTank("late",sm,volume=2000.)); p.connect("pump.on","late"); return p
COL,DEN=IntegratorConfig(colored_jacobian=True),IntegratorConfig(colored_jacobian=False)
def end(p,integ=COL,out=None):
    y0=p.initial_state(); e=p._state_layout["late"][0]
    def f(q):
        s=p.solve((0.,START+1),jnp.array([START+.5,START+1]),params=q,y0=y0,rtol=1e-6,**({} if integ is None else dict(integrator=integ))); return s.state[-1,e] if out is None else out(s,e)
    return f
def pat(ws): return [str(getattr(w,"message",w)) for w in ws if "sparsity pattern" in str(getattr(w,"message",w))]
def rec(f,flt="always"):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter(flt); 
        try: r=f()
        except Exception as e: r=e
        n0=len(pat(w)); 
        if not isinstance(r,Exception): jax.block_until_ready(r)
        n1=len(pat(w)); jax.effects_barrier(); return r,pat(w),(n0,n1,len(pat(w)))
def err(a,b): 
    a,b=np.asarray(a),np.asarray(b); return float(np.abs(a-b).max()/np.abs(b).max())
def T(n,f):
    t=time.time()
    try: r=f()
    except Exception as e: r=f"{type(e).__name__}: {str(e)[:300]}"
    print(f"[{time.time()-t:.0f}s]",n,"|",r,flush=True)
