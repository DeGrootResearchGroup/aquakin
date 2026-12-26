import warnings; warnings.simplefilter("ignore")
import aquakin, numpy as np, jax, jax.numpy as jnp, time
from aquakin.plant import *
from aquakin.plant.storage import StorageTank
print(aquakin.__file__)
m=aquakin.load_model_from_file("/tmp/claude-0/s/258095737608/scratchpad/pr/main/tests/fixtures/simple_model.yaml")
def build(Q=10.,T=None,clock="s",temp=False,Ts=None,C=None,**kw):
    p=Plant("p",time_unit=clock,**({"temperature_model":HeatBalanceTemperature()} if temp else {})) if not temp else Plant("p",time_unit=clock)
    if temp: p.temperature_model=HeatBalanceTemperature()
    f={"s":1.,"h":1/3600.,"d":1/86400.}[clock]
    p.add_unit(StorageTank("store",m,**{**dict(volume=50.,initial_concentrations=jnp.array([3.,0.])),**kw}))
    if callable(Q): ts=np.linspace(0,400,4001); q=np.array([Q(x) for x in ts])
    else: ts=np.array([0.,1e5]); q=np.array([Q,Q])
    kwT={} if T is None else {"T":jnp.asarray([T(x) for x in ts] if callable(T) else [T]*len(ts),float)}
    p.add_influent("f",InfluentSeries(t=jnp.asarray(ts),Q=jnp.asarray(q),C=jnp.asarray(np.tile((1.,2.),(len(ts),1))),model=m,**kwT),to="store.in"); return p
def run(tag,T_end=60.,ss=True,**kw):
    try:
        p=build(**kw); clock=kw.get("clock","s"); k={"s":1.,"h":1/3600.}[clock]; TE=T_end*k
        y0=p.initial_state()
        if kw.get("temp"): y0=y0.at[-1].set(280.)
        t=np.linspace(0,TE,30001); s0=time.time(); sol=p.solve((0,TE),y0=y0,t_eval=jnp.asarray(t),rtol=1e-8,atol=1e-9)
        y=np.asarray(sol.unit_state("store")); V=y[:,2]; o,b=sol.stream("store.out"),sol.stream("store.bypass"); Qo,Qb=np.asarray(o.Q),np.asarray(b.Q)
        inf=p.influents["f"]; qi=np.interp(t/k,np.asarray(inf.t)/(1 if clock=='s' else 1),np.asarray(inf.Q))/ (k if clock!='s' else 1); I=lambda f:np.trapezoid(f,t)
        s=lambda C:np.asarray(C)[:,:2].sum(1)
        w=I(qi)-I(Qo+Qb)-(V[-1]-V[0]); ma=I(3*qi)-I(Qo*s(o.C)+Qb*s(b.C))-(V[-1]*y[-1,:2].sum()-V[0]*y[0,:2].sum())
        msg=f"V0 {V[0]:.3f} Vend {V[-1]:.5f} Vmax {V.max():.4f} out {I(Qo):.4f} max|out| {np.abs(Qo).max():.3g} outend {Qo[-1]:.4f} byp {I(Qb):.4f} bypend {Qb[-1]:.4f} water {w:.1e} mass {ma:.1e}"
        if kw.get("temp"):
            Tt=np.asarray(sol.state)[:,-1]; Ti=np.interp(t/k,np.asarray(inf.t),np.asarray(inf.T)) if inf.T is not None else None
            if Ti is not None: h=I(qi*Ti)-I(Qo*np.asarray(o.T)+Qb*np.asarray(b.T))-(V[-1]*Tt[-1]-V[0]*Tt[0]); msg+=f" Tend {Tt[-1]:.4f} heat {h:.1e}"
            else: msg+=f" Tend {Tt[-1]:.4f} byp.T {b.T is None} out.T {None if o.T is None else float(np.asarray(o.T)[-1])}"
        if ss:
            z=p.steady_state(); q=p.outputs_at(0.,z.state); msg+=f" | steady V {float(p.named_state(z.state)['store']['V']):.5f} conv {bool(z.converged)} out {float(q['store','out'].Q):.4f} byp {float(q['store','bypass'].Q):.4f}"
        print(f"{tag:32s} {msg} [{time.time()-s0:.0f}s]",flush=True)
    except Exception as e: print(f"{tag:32s} ERR {type(e).__name__} {str(e)[:200]}",flush=True)
if __name__=="__main__":
    run("fill closed",output_flow=0.); run("fill release 5",output_flow=5.); run("empty 40",output_flow=40.); run("balance 10",output_flow=10.)
    for v in (.95,1.,1.08): run(f"above full {v} closed",output_flow=0.,initial_fraction=v); run(f"above full {v} rel 5",output_flow=5.,initial_fraction=v)
    run("above full, rel 40",output_flow=40.,initial_fraction=1.); run("above full rel 10 =feed",output_flow=10.,initial_fraction=1.)
    run("above full, no feed closed",Q=0.,output_flow=0.,initial_fraction=1.); run("above full, feed 0.1 closed",Q=.1,output_flow=0.,initial_fraction=1.,T_end=300.)
    run("near empty .002 rel 40",output_flow=40.,initial_fraction=.002); run("near empty .05 no feed",Q=0.,output_flow=40.,initial_fraction=.05); run("near empty .05 rel 4",output_flow=4.,initial_fraction=.05)
    run("unfed drain",Q=0.,output_flow=40.); run("full_fraction 1",output_flow=5.,full_fraction=1.)
    for sp in (.2,.5,.85,.893,.895,.8999,.9,.95): run(f"level sp {sp}",level_setpoint=50*sp,level_gain=2.,output_flow_bias=10.)
    run("level sp .895 from above",level_setpoint=50*.895,level_gain=2.,output_flow_bias=10.,initial_fraction=.899)
    run("level sp .895 hi gain",level_setpoint=50*.895,level_gain=200.,output_flow_bias=10.)
    run("release cap",level_setpoint=25.,level_gain=2.,output_flow_bias=10.,output_flow_max=6.)
    osc=lambda t:10+9*np.sin(t/3); run("osc feed rel 10",Q=osc,output_flow=10.,ss=False); run("osc feed rel 10 start .895",Q=osc,output_flow=10.,initial_fraction=.895,ss=False)
    run("hour clock closed",clock="h",output_flow=0.); run("hour empty",clock="h",output_flow=40.*3600)
    for tg,k in (("fill closed",dict(output_flow=0.)),("above full closed",dict(output_flow=0.,initial_fraction=1.)),("above rel 5",dict(output_flow=5.,initial_fraction=1.05)),("empty 40",dict(output_flow=40.)),("near empty",dict(output_flow=40.,initial_fraction=.03)),("level .895",dict(level_setpoint=44.75,level_gain=2.,output_flow_bias=10.))):
        run("T "+tg,temp=True,T=lambda t:290+5*np.sin(t/7),ss=False,**k)
    run("T hour fill",temp=True,T=295.,clock="h",output_flow=0.); run("T none in feed",temp=True,output_flow=0.,ss=False)
