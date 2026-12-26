import time,sys,aquakin,jax,numpy as np,jax.numpy as jnp
from battery import *
print(aquakin.__file__)
from aquakin.plant.bsm import build_bsm1,bsm1_warm_start
from aquakin.plant.influent import load_bsm1_influent
def b1(tak):
    p=build_bsm1(a,use_takacs=tak); p.add_influent("feed",load_bsm1_influent("dry",a)); return p,2.,"tank5","SNH",bsm1_warm_start(p,a)
def four(): p,T,u,s,_=C["several"](); return p,T,u,s,None
for nm,mk in [("four",four),("bsm1",lambda:b1(False)),("bsm1tak",lambda:b1(True))]:
    p,T,u,s,y0=mk(); v0=p.default_parameters(); p.initial_state(); j=p._state_layout[u][0]+a.species_index[s]; kw={} if y0 is None else dict(y0=y0)
    te=np.linspace(0,T,9); t=time.time(); z=p.solve((0,T),te,params=v0,**kw); t1=time.time()-t; t=time.time(); z=p.solve((0,T),te,params=v0,**kw); np.asarray(z.state); t2=time.time()-t
    np.save(f"sol_{nm}_{sys.argv[1]}.npy",np.asarray(z.state)); print(nm,"n",z.state.shape,"steps",getattr(z,"stats",None) if not hasattr(z,"n_steps") else z.n_steps,f"solve first {t1:.1f} again {t2:.2f}")
    f=lambda v:p.solve((0,T),jnp.asarray([T]),params=v,**kw).state[-1,j]
    g=jax.jit(jax.value_and_grad(f)); t=time.time(); v,G=g(v0); G=np.asarray(G); t1=time.time()-t; ts=[]
    for _ in range(4): t=time.time(); np.asarray(g(v0)[1]); ts.append(time.time()-t)
    np.save(f"g_{nm}_{sys.argv[1]}.npy",G); bb=p._colored._adjoint_builder
    print(nm,"value",repr(float(v)),"colours",bb[1],f"grad first {t1:.1f} again min {min(ts):.2f}  all {np.round(ts,2)}",flush=True)
