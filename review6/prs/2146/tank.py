import warnings; warnings.simplefilter("ignore")
import aquakin, numpy as np, jax.numpy as jnp, sys, time
from aquakin.plant import Plant, CSTRUnit, SetpointSplitter
from aquakin.plant.influent import InfluentSeries
from aquakin.plant.storage import StorageTank
print(aquakin.__file__)
F="/tmp/claude-0/s/258095737608/scratchpad/pr/main/tests/fixtures/simple_model.yaml"
m=aquakin.load_model_from_file(F)
def feed(ts,Qs,C=(1.,2.)):
    ts=np.asarray(ts,float); 
    return InfluentSeries(t=jnp.asarray(ts),Q=jnp.asarray(Qs,float),C=jnp.asarray(np.tile(C,(len(ts),1))),model=m)
def run(tag,Qfeed,T=10.,clock="s",recyc=False,**kw):
    p=Plant("p",time_unit=clock)
    p.add_unit(StorageTank("store",m,**{**dict(volume=50.,initial_concentrations=jnp.array([3.,0.])),**kw}))
    if recyc:
        p.add_unit(CSTRUnit("r",m,20.,["feed","back"],conditions={"T":293.15}))
        p.add_unit(SetpointSplitter("sp",m,{"rec":recyc},remainder_port="eff"))
        p.add_influent("f",feed(*Qfeed),to="r.feed"); p.connect("r","sp"); p.connect("sp.rec","store"); p.connect("store.out","r.back") if False else None
        from aquakin.plant import Mixer
    else: p.add_influent("f",feed(*Qfeed),to="store.in")
    n=20001; t=np.linspace(0,T,n)
    s0=time.time()
    try:
        sol=p.solve((0.,T),t_eval=jnp.asarray(t),rtol=1e-7,atol=1e-9,integrator=aquakin.IntegratorConfig(max_steps=200000))
    except Exception as e: print(f"{tag:34s} ERR {type(e).__name__} {str(e)[:150]}"); return
    y=np.asarray(sol.unit_state("store")); V=y[:,-1]; o=sol.stream("store.out"); b=sol.stream("store.bypass")
    Qo,Qb=np.asarray(o.Q),np.asarray(b.Q); qi=np.interp(t,*map(np.asarray,Qfeed))
    I=lambda f:np.trapezoid(f,t)
    wat=I(qi)-I(Qo)-I(Qb)-(V[-1]-V[0])
    tot=lambda C:np.asarray(C)[:,:2].sum(1)
    mass=I(qi*3)-I(Qo*tot(o.C))-I(Qb*tot(b.C))-(V[-1]*y[-1,:2].sum()-V[0]*y[0,:2].sum())
    print(f"{tag:34s} Vmin {V.min():9.5f} Vend {V[-1]:9.5f} Vmax {V.max():8.4f} out {I(Qo):9.4f} byp {I(Qb):9.4f} water {wat:9.2e} mass {mass:9.2e} Cmin {y[:,:2].min():.1e} sumC {y[-1,:2].sum():.5f} {time.time()-s0:.1f}s")
c10=([0,1000],[10,10]); c0=([0,1000],[0,0]); stop=([0,2,2.001,6,6.001,1000],[10,10,0,0,40,40])
for e in (0,.001,.005,.0099,.01,.015,.02,.05,.1,.3,.5,.55):
    run(f"empty={e} Q10 out40",c10,output_flow=40.,empty_fraction=e)
for e in (0,.005,.01,.1,.5):
    run(f"empty={e} dry then refill",stop,output_flow=25.,empty_fraction=e)
for e in (0,.005,.1,.5):
    run(f"level sp=5% e={e}",stop,level_setpoint=2.5,level_gain=5.,output_flow_bias=10.,empty_fraction=e)
    run(f"level sp=0 e={e}",stop,level_setpoint=0.,level_gain=5.,empty_fraction=e)
run("fill, no release",c10,output_flow=0.); run("fill, release 5",c10,output_flow=5.)
run("full=1",c10,output_flow=5.,full_fraction=1.)
run("start at full",c10,output_flow=10.,initial_fraction=.9)
run("init 0 e=0",c10,output_flow=5.,initial_fraction=1e-4,empty_fraction=0.)
run("init .002, demand 40",c10,output_flow=40.,initial_fraction=.002,empty_fraction=0.)
run("init .002, no feed",c0,output_flow=40.,initial_fraction=.002,empty_fraction=0.)
run("tiny tank",c10,volume=1e-2,output_flow=40.,empty_fraction=0.)
run("huge tank",c10,volume=1e6,output_flow=4e5,empty_fraction=0.)
run("hour clock",c10,clock="h",output_flow=40.,empty_fraction=0.)
run("size param",c10,output_flow=40.,empty_fraction=0.,size_parameters=True)
