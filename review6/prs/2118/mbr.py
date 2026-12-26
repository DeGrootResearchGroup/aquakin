import warnings; warnings.simplefilter("ignore")
import aquakin, numpy as np, jax.numpy as jnp, sys, time
from aquakin.plant import Plant, CSTRUnit, SetpointSplitter, MBRUnit
from aquakin.plant.influent import InfluentSeries
print(aquakin.__file__)
F="/tmp/claude-0/s/258095737608/scratchpad/pr/main/tests/fixtures/simple_model.yaml"
m=aquakin.load_model_from_file(F)
C0=(1.,0.)
def run(tag,ts,Qs,R,W,wiring,T=60.,tol="default"):
    kw={} if tol=="default" else dict(recycle_tol=tol)
    p=Plant("p",time_unit="s",**kw)
    draw=R+W
    p.add_unit(CSTRUnit("anoxic",m,500.,["feed","return"],conditions={"T":293.15}))
    p.add_unit(MBRUnit("mbr",m,1000.,waste_flow=draw,conditions={"T":293.15}))
    if wiring=="w": p.add_unit(SetpointSplitter("sl",m,{"waste":W},remainder_port="return"))
    else: p.add_unit(SetpointSplitter("sl",m,{"return":R},remainder_port="waste"))
    p.add_influent("f",InfluentSeries(t=jnp.asarray(ts,float),Q=jnp.asarray(Qs,float),C=jnp.asarray(np.tile(C0,(len(ts),1))),model=m),to="anoxic.feed")
    p.connect("anoxic","mbr"); p.connect("mbr.waste","sl"); p.connect("sl.return","anoxic.return")
    s0=time.time(); t=np.linspace(0,T,2401)
    try: sol=p.solve((0,T),t_eval=jnp.asarray(t),rtol=1e-7,atol=1e-9,integrator=aquakin.IntegratorConfig(max_steps=100000))
    except Exception as e: print(f"{tag:40s} ERR {type(e).__name__}: {str(e)[:170]}"); return
    g=lambda s:(np.asarray(sol.stream(s).Q),np.asarray(sol.stream(s).C).sum(1))
    I=lambda f:np.trapezoid(f,t); q=np.interp(t,ts,Qs)
    qa,ca=g("anoxic.out");qp,cp=g("mbr.permeate");qw,cw=g("sl.waste");qr,cr=g("sl.return");qd,_=g("mbr.waste")
    y=np.asarray(sol.state)
    acc=500*(y[-1,:2].sum()-y[0,:2].sum())+1000*(y[-1,2:4].sum()-y[0,2:4].sum())
    print(f"{tag:40s} water {I(q)-I(qp)-I(qw):9.2e}/{I(q):8.1f} mass {I(q)-I(qp*cp)-I(qw*cw)-acc:9.2e} end: anox {qa[-1]:7.1f} draw {qd[-1]:7.1f} perm {qp[-1]:7.1f} waste {qw[-1]:6.1f} ret {qr[-1]:7.1f} minQ {min(qa.min(),qp.min(),qw.min(),qr.min()):.1f} yend {np.round(y[-1,:4],4)} {time.time()-s0:.0f}s")
for w in "wr":
  for r in (.5,1,2,4,5):
    run(f"{w} R={r}Q const",[0,1000],[100,100],r*100,5,w)
  run(f"{w} R=0 ",[0,1000],[100,100],0 if w=='w' else 1e-9,5,w)
  tt=np.linspace(0,60,241)
  run(f"{w} R=4Q varying",tt,100+60*np.sin(tt/3),400,5,w)
  run(f"{w} R=4Q feed stops",[0,20,20.01,40,40.01,1000],[100,100,0,0,100,100],400,5,w)
  run(f"{w} R=4Q feed stops W=0",[0,20,20.01,40,40.01,1000],[100,100,0,0,100,100],400,0,w)
  run(f"{w} R=4Q feed 3 < W=5",[0,1000],[3,3],400,5,w)
  run(f"{w} R=4Q tol=None",[0,1000],[100,100],400,5,w,tol=None)
