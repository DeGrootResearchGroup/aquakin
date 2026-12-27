import warnings; warnings.simplefilter("ignore")
import sys,time,hashlib,numpy as np,jax,jax.numpy as jnp,aquakin,resource
from aquakin.plant.bsm import *
import aquakin.plant.bsm as B
h=lambda x:hashlib.sha256(np.asarray(x).tobytes()).hexdigest()[:16]
from aquakin.plant import InfluentSeries
which=sys.argv[1]
if which=="1":
    a=aquakin.load_model("asm1"); p=build_bsm1(a); p.add_influent("feed",InfluentSeries.constant(a,Q=18446.,SS=69.5,XS=202.32,XI=51.2,SI=30.,SNH=31.56,SND=6.95,XND=10.59,SALK=7.,XB_H=28.17))
else:
    p=build_bsm2(); a=p.units["tank1"].model if "tank1" in p.units else None
    if not p.influents:
        p.add_influent("feed",InfluentSeries.constant(bsm2_asm1_model() if a is None else a,Q=20648.,T=288.15,SS=59.,XS=224.,XI=92.,SI=27.,SNH=23.9,SND=5.65,XND=16.,SALK=7.,XB_H=50.))
p.check(); P=p.default_parameters(); y=p.initial_state()
r=lambda y,P:p._rhs(jnp.asarray(.3),y,P) if hasattr(p,"_rhs") else None
s=p.solve((0,.5),t_eval=jnp.linspace(0,.5,6)); print("solve",h(s.state)); 
mb=p.mass_balance(s); print("mb",[(k,float(mb[k].inflow).hex(),float(mb[k].relative_imbalance).hex()) for k in ("COD","N")])
s2=p.solve((0,.5),t_eval=jnp.linspace(0,.5,6),balance=True); mb=p.mass_balance(s2); print("mb balance",[(k,float(mb[k].inflow).hex(),float(mb[k].relative_imbalance).hex()) for k in ("COD","N")])
ev=p.evaluate(s); print("evaluate",h(np.frombuffer(repr(ev).encode(),np.uint8)))
if which=="1" or len(sys.argv)>2:
    i=p.parameter_index("asm1.i_XB" if which=="1" else [n for n in p.parameters_named(P) if n.endswith("i_XB")][0]) if which=="1" else 0
    f=jax.jit(jax.grad(lambda q:jnp.sum(p.solve((0,.5),t_eval=jnp.array([.5]),params=q).state[-1]**2)))
    t=time.time(); g=np.asarray(f(P)); t1=time.time(); T=[]
    for _ in range(4): b=time.time(); np.asarray(f(P)); T.append(time.time()-b)
    print("grad",h(g)); print("time first",round(t1-t,1),"again",round(min(T),2),file=sys.stderr)
print("peak MB",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,file=sys.stderr)
