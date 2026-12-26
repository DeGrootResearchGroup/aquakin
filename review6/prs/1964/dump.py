"""Numbers of a plant around each unit kind (solve, streams, balance, evaluate, steady, sensitivity): python dump.py OUT CLOCK KIND..."""
import warnings, sys, pickle, time; warnings.simplefilter("ignore")
import numpy as np, jax, jax.numpy as jnp, aquakin
from aquakin.plant.influent import InfluentExpression
from tests.one_unit_plants import CASES, one_unit_plant, feed_composition
out,clock,kinds=(sys.argv[1],sys.argv[2],sys.argv[3:] or sorted(CASES)) if __name__=='__main__' else ('','d',[])
F={"d":1.,"h":24.}[clock]
def feed(model,Q):
    comp=feed_composition(model); k=max(comp,key=comp.get); comp[k]=f"{comp[k]}*(1+0.3*sin({2*np.pi/F!r}*t))"
    return InfluentExpression(model,Q=f"{Q/F}*(1+0.2*sin({2*np.pi/F!r}*t))",composition=comp,T="288.15+2*sin(t/%g)"%F)
def flat(x):
    import dataclasses
    if dataclasses.is_dataclass(x): return {f.name:flat(getattr(x,f.name)) for f in dataclasses.fields(x) if f.name not in("plant","model","solution","settings","integrator")}
    if isinstance(x,dict) or hasattr(x,"items"): return {str(k):flat(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [flat(v) for v in x]
    if isinstance(x,(int,float,str,type(None))): return x
    try: return np.asarray(x)
    except Exception: return repr(type(x))
def tryit(f):
    try: return f()
    except Exception as e: return f"{type(e).__name__}: {str(e)[:300]}"
def numbers(p):
    r={}
    te=jnp.linspace(0,.25*F,6)
    s=tryit(lambda:p.solve((0.,.25*F),t_eval=te))
    if isinstance(s,str): r["solve"]=s
    else:
        r["solve"]=np.asarray(s.state)
        for st in p.list_streams() if hasattr(p,"list_streams") else []:
            r["st "+str(st)]=tryit(lambda:[np.asarray(p.stream(s,st).Q),np.asarray(p.stream(s,st).C),flat(p.stream(s,st).T)])
        r["bal"]=tryit(lambda:flat(p.mass_balance(s)))
        r["eval"]=tryit(lambda:flat(p.evaluate(s)))
        r["srt"]=tryit(lambda:flat(p.sludge_age(s)))
        r["gas"]=tryit(lambda:flat(p.digester_gas(s)))
        q=p.default_parameters()
        r["grad"]=tryit(lambda:np.asarray(jax.jvp(lambda x:p.solve((0.,.05*F),params=x,**FW).state[-1],(q,),(q,))[1]))
    r["steady"]=tryit(lambda:np.asarray(p.steady_state().state))
    return r
from aquakin.integrate import *
FW={}
try:
    from aquakin import DifferentiationConfig; FW=dict(diff=DifferentiationConfig(mode="forward",method="through_solve")) 
except Exception as e: print(e)
def build(k):
    o=one_unit_plant(k,clock=clock,feed=feed); 
    if o.effluents: o.plant.effluent_endpoint=o.effluents[0]
    return o.plant
if __name__!='__main__': kinds=[]
import os
R=pickle.load(open(out,"rb")) if out and os.path.exists(out) else {}
kinds=[k for k in kinds if (k,"live") not in R]
for k in kinds:
    t0=time.time()
    p=build(k)
    R[k,"live"]=numbers(p)
    if hasattr(p,"compile"):
        q=build(k)
        c=tryit(q.compile)
        R[k,"comp"]=numbers(c) if not isinstance(c,str) else {"compile":c}
    print(k,round(time.time()-t0,1),{a:(b if isinstance(b,str) else "ok") for a,b in R[k,"live"].items() if isinstance(b,str)},flush=True)
    pickle.dump(R,open(out,"wb"))
