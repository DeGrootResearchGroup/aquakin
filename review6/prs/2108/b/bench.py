import warnings,sys,os,time,resource,copy,pickle,json; warnings.simplefilter("ignore")
import jax,jax.numpy as jnp,numpy as np,aquakin,logging
from aquakin import *; from aquakin.plant import *; from aquakin.plant.bsm import *
tag=os.path.dirname(aquakin.__file__).split("/")[-2]; case,days,order,low=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),sys.argv[4]=="low"
N=[0]; 
from jax import monitoring
monitoring.register_event_duration_secs_listener(lambda e,d,**k:N.__setitem__(0,N[0]+(e=="/jax/core/compile/backend_compile_duration")))
a1=aquakin.load_model("asm1")
if case=="bsm1": p=build_bsm1(a1); p.add_influent("feed",bsm1_constant_influent(a1) if "bsm1_constant_influent" in globals() else bsm2_constant_influent(a1)); q=p.default_parameters()
elif case=="bsm2": p=build_bsm2(a1,aquakin.load_model("adm1")); p.add_influent("feed",bsm2_constant_influent(a1)); q=bsm2_parameters(a1,aquakin.load_model("adm1"))
else:
    from aquakin.plant import build_a2o; m=aquakin.load_model("asm2d"); p=build_a2o(m); f={k:v for k,v in dict(SF=30.,SA=20.,SNH4=25.,SPO4=6.,XI=50.,XS=120.,XH=30.,SALK=7.,XTSS=150.).items() if k in m.species_index}; p.add_influent("feed",InfluentSeries.constant(m,Q=18446.,**f)); q=p.default_parameters()
y0=p.initial_state()
from aquakin import DifferentiationConfig
import inspect
def loss(x):
    kw={"diff":DifferentiationConfig(low_memory=True)} if low else {}
    s=p.solve((0.,days),jnp.linspace(0,days,5)[1:],params=x,y0=y0,rtol=1e-5,integrator=IntegratorConfig(order=order),**kw); return jnp.sum(s.state[:, :40]**2)/1e4
g=jax.jit(jax.value_and_grad(loss)); t=time.time(); c0=N[0]; v,G=jax.block_until_ready(g(q)); t1=time.time()-t; c1=N[0]
R=[]
for i in range(3): t=time.time(); jax.block_until_ready(g(q*(1+1e-9*i))); R.append(time.time()-t)
c2=N[0]; e0=time.time(); jax.block_until_ready(jax.grad(loss)(q)); e1=time.time()-e0; c3=N[0]; e0=time.time(); jax.block_until_ready(jax.grad(loss)(q)); e2=time.time()-e0; c4=N[0]
rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6
try: z=copy.deepcopy(p); d="deepcopy ok"
except Exception as e: d="deepcopy "+str(e)[:80]
try: pickle.loads(pickle.dumps(p)); d+=" pickle ok"
except Exception as e: d+=" pickle "+type(e).__name__+str(e)[:80]
np.save(f"2108/b/g_{tag}_{case}_{order}_{low}.npy",np.asarray(G)); print(tag,case,len(y0),"order",order,"low",low,f"value {float(v):.17g} |g| {float(jnp.abs(G).max()):.6g} first {t1:.1f}s runs {[round(x,2) for x in R]} compiles first {c1-c0} repeat {c2-c1} eager {c3-c2},{c4-c3} eager {e1:.1f}s {e2:.1f}s peak {rss:.2f} GB {d}",flush=True)
