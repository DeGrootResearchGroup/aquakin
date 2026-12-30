import warnings; warnings.simplefilter("ignore")
import sys,time,numpy as np,jax.numpy as jnp
sys.path.insert(0,sys.argv[1]); 
from tests import golden_numbers as G
from aquakin import IntegratorConfig as IC
from aquakin.plant.influent import load_bsm1_influent
from aquakin.plant.bsm import build_bsm1,bsm1_warm_start,build_bsm2,bsm2_warm_start
from aquakin.plant.bsm import bsm2 as B
from aquakin.plant.influent import load_bsm2_influent
import aquakin
def get(n):
    if n=="bsm1": m=aquakin.load_model("asm1"); p=build_bsm1(m); p.add_influent("feed",load_bsm1_influent("dry",m)); return p,p.default_parameters(),bsm1_warm_start(p),7.
    if n=="bsm2": a,d=B.bsm2_asm1_model(),aquakin.load_model("adm1"); p=build_bsm2(a,d); p.add_influent("feed",load_bsm2_influent("dry",a)); return p,B.bsm2_parameters(a,d),bsm2_warm_start(p),3.
    p,y,_=G._BUILDERS["a2o"](); return p,p.default_parameters(),p.initial_state()*0.5+0.5*y,5.
p,P,y,T=get(sys.argv[2]); te=jnp.linspace(0,T,25)
f=lambda **k:p.solve((0.,T),te,params=P,y0=y,**k).state.block_until_ready()
ref=np.asarray(f(rtol=1e-9))
for rt in (1e-4,1e-6):
    R={}
    for lab,i in (("default",IC()),("reuse",IC(reuse_jacobian=True))):
        x=np.asarray(f(rtol=rt,integrator=i)); ts=[]
        for _ in range(5): t=time.perf_counter(); f(rtol=rt,integrator=i); ts.append(time.perf_counter()-t)
        s=rt*np.maximum(np.abs(ref),np.abs(ref).max(0)*1e-3)+1e-12; e=(x-ref)/s; R[lab]=np.median(ts); print(sys.argv[2],"rtol",rt,lab,f"median {np.median(ts):.2f} s  rms error {np.sqrt((e**2).mean()):.3f} max {np.abs(e).max():.1f} (of rtol*|y|)",flush=True)
    print("   share",round(R["reuse"]/R["default"],2),flush=True)
