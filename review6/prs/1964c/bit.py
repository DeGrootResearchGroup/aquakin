"""Hashes of solve, evaluate, gradient on one tree; and through compile() where it exists."""
import warnings; warnings.simplefilter("ignore")
import sys,os,hashlib,time,resource,json,numpy as np,jax,jax.numpy as jnp,aquakin
from aquakin.plant import *
from aquakin.plant.a2o import build_a2o; from aquakin.plant.bsm.bsm1 import build_bsm1,build_bsm1_closed_loop; from aquakin.plant.bsm.bsm2 import build_bsm2
TREE=os.environ["TREE"]; W=sys.argv[1]; h=lambda y:hashlib.sha256(np.asarray(y).tobytes()).hexdigest()[:12]; a=aquakin.load_model("asm1")
f=dict(SI=30.,SS=69.5,XI=51.2,XS=202.32,XB_H=28.17,SNH=31.56,SND=6.95,XND=10.59,SALK=7.)
R=os.path.dirname(os.path.dirname(aquakin.__file__))
def mk():
    if W=="bsm1": P=build_bsm1(a); P.add_influent("feed",InfluentExpression(a,Q="18446+4000*sin(2*pi*t)",composition=f,time_unit="d"),to="inlet_mix.fresh"); return P,2.,"asm1.muA"
    if W=="cl": P=build_bsm1_closed_loop(a); P.add_influent("feed",a.influent(f,Q=18446.),to="inlet_mix.fresh"); return P,.2,"asm1.muA"
    if W=="bsm2": return Plant.from_spec(R+"/aquakin/projects/bsm2/flowsheet.yaml"),.5,None
    if W=="a2o": m=aquakin.load_model("asm2d"); P=build_a2o(use_takacs=False); P.add_influent("feed",InfluentSeries.constant(m,dict(SF=60.,SA=60.,SNH4=30.,SPO4=8.,SI=30.,XI=40.,XS=160.,XH=30.,SALK=.007,XTSS=180.),Q=18446.),to="front_mix.fresh"); return P,.1,None
rss=lambda:round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024); T0=time.time()
P,T,nm=mk(); print(TREE,W,"load",os.getloadavg()[0],"built",round(time.time()-T0,1),"s",rss(),"MB",flush=True); te=jnp.linspace(0,T,9)
def do(lab,X):
    q=X.default_parameters(); nm_=nm or [n for n in X.parameter_names() if n.split(".")[0] not in P.units][3]; i=X.parameter_index(nm_); o=[]; t=time.time(); s=X.solve((0.,T),t_eval=te); y=np.asarray(s.state); o.append(("solve",h(y),time.time()-t))
    r=[]; 
    for _ in range(3): t=time.time(); np.asarray(X.solve((0.,T),t_eval=te).state); r.append(time.time()-t)
    o.append(("again",min(r)*1e3)); t=time.time(); e=X.evaluate(s); o.append(("evaluate",hashlib.sha256(repr([(k,v) for k,v in vars(e).items() if isinstance(v,(dict,float,tuple))]).encode()).hexdigest()[:12],time.time()-t))
    if (W!="bsm2" or "grad" in sys.argv) and "nograd" not in sys.argv:
        L=lambda z:X.solve((0.,T),t_eval=te,params=q.at[i].set(z)).state[-1].sum(); t=time.time(); g=float(jax.grad(L)(float(q[i]))); o.append(("grad "+nm_,g.hex(),time.time()-t)); r=[]
        for _ in range(3): t=time.time(); float(jax.grad(L)(float(q[i]))); r.append(time.time()-t)
        o.append(("grad again",min(r)*1e3))
    print("  ",lab," | ".join(f"{x[0]} "+" ".join(f"{z:.1f}" if isinstance(z,float) else z for z in x[1:]) for x in o),"max",rss(),"MB",flush=True)
if "comp" in sys.argv: 
    t=time.time(); C=P.compile(); t1=time.time()-t; t=time.time(); P.compile(); print("   compile()",round(t1*1e3),"ms, again",round((time.time()-t)*1e3,1),"ms"); do("compiled",C)
else: do("live",P)
