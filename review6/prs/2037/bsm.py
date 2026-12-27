import warnings; warnings.simplefilter("ignore")
import sys,time,hashlib,json,numpy as np,jax,jax.numpy as jnp,aquakin,inspect
from aquakin.plant import *; from aquakin.plant.bsm import *
import aquakin.plant.bsm.bsm2 as B; from aquakin.plant.bsm.bsm2 import *; from aquakin.plant.temperature import HeatBalanceTemperature
h=lambda x:hashlib.sha256(np.asarray(x).tobytes()).hexdigest()[:14]
def feed(p):
    a=p.units["tank1"].model if "tank1" in p.units else bsm2_asm1_model()
    if "feed" not in p.influents: 
        tt=np.linspace(0,1,49); c=dict(SS=59.,XS=224.,XI=92.,SI=27.,SNH=23.9,SND=5.65,XND=16.,SALK=7.,XB_H=50.)
        p.add_influent("feed",InfluentSeries(t=jnp.asarray(tt),Q=jnp.asarray(20648*(1+.3*np.sin(6.28*tt))),C=jnp.tile(a.concentrations(c,base="zero"),(49,1)),T=jnp.asarray(288.15+2*tt),model=a))
    return p
C={"open":{},"closed":{"do_control":True} if "do_control" in inspect.signature(build_bsm2).parameters else {}}
for kv in sys.argv[1:]: C[kv]=eval("dict("+kv+")")
for n,k in C.items():
    if n=="closed": continue
    try:
        p=feed(build_bsm2(**k)); p.check(); P=p.default_parameters(); y=p.initial_state(); s=p.solve((0,.3),y0=y,t_eval=jnp.linspace(0,.3,4)); T=[]
        for _ in range(4): b=time.time(); jax.block_until_ready(p.solve((0,.3),y0=y,t_eval=jnp.linspace(0,.3,4)).state); T.append(time.time()-b)
        f=jax.jit(p._rhs) if hasattr(p,"_rhs") else None
        print(n,"solve",h(s.state),"rhs",h(p.derivative(y)),"evaluate",h(np.frombuffer(repr(p.evaluate(s)).encode(),np.uint8)),"solve s",round(min(T),3),flush=True)
        if n=="open": 
            w=jnp.arange(1.,y.size+1); g=jax.vjp(lambda yy,q:p._rhs(jnp.asarray(0.1),yy,q),y,P)[1](w) if hasattr(p,"_rhs") else None; print("   vjp rhs",g and [h(x) for x in g],flush=True)
    except Exception as e: print(n,type(e).__name__,str(e)[:300],flush=True)
    jax.clear_caches()
