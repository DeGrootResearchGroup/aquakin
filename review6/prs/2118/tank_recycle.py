import warnings; warnings.simplefilter("ignore")
import aquakin, numpy as np, jax.numpy as jnp, time
from aquakin.plant import Plant, CSTRUnit, SetpointSplitter
from aquakin.plant.influent import InfluentSeries
from aquakin.plant.storage import StorageTank
print(aquakin.__file__)
m=aquakin.load_model_from_file("/tmp/claude-0/s/258095737608/scratchpad/pr/main/tests/fixtures/simple_model.yaml")
def run(tag,T=20.,feed=lambda t:100+0*t,rec=30.,tol="d",**kw):
    p=Plant("p",time_unit="s",**({} if tol=="d" else {"recycle_tol":tol}))
    p.add_unit(CSTRUnit("r",m,100.,["feed","back","by"],conditions={"T":293.15}))
    p.add_unit(SetpointSplitter("sp",m,{"rec":rec},remainder_port="eff"))
    p.add_unit(StorageTank("store",m,volume=50.,**kw))
    tt=np.linspace(0,T+1,421); Q=feed(tt)
    p.add_influent("f",InfluentSeries(t=jnp.asarray(tt),Q=jnp.asarray(Q),C=jnp.asarray(np.tile((1.,0.),(len(tt),1))),model=m),to="r.feed")
    p.connect("r","sp"); p.connect("sp.rec","store"); p.connect("store.out","r.back"); p.connect("store.bypass","r.by")
    t=np.linspace(0,T,8001); s0=time.time()
    try: sol=p.solve((0,T),t_eval=jnp.asarray(t),rtol=1e-7,atol=1e-9,integrator=aquakin.IntegratorConfig(max_steps=100000))
    except Exception as e: print(f"{tag:30s} ERR {type(e).__name__} {str(e)[:120]}"); return
    y=np.asarray(sol.unit_state("store"));V=y[:,-1]; r=np.asarray(sol.unit_state("r")); e=sol.stream("sp.eff"); I=lambda f:np.trapezoid(f,t); q=np.interp(t,tt,Q); qe=np.asarray(e.Q)
    acc=(V[-1]*y[-1,:2].sum()-V[0]*y[0,:2].sum())+100*(r[-1].sum()-r[0].sum())
    print(f"{tag:30s} Vmin {V.min():8.4f} Vend {V[-1]:8.4f} eff {I(qe):10.4f} water {I(q)-I(qe)-(V[-1]-V[0]):9.2e} mass {I(q)-I(qe*np.asarray(e.C).sum(1))-acc:9.2e} r_end {np.round(r[-1],5)} {time.time()-s0:.0f}s")
dip=lambda t:np.where((t>5)&(t<12),0.,100.)
for e in (0,.005,.1):
    run(f"e={e} drain",empty_fraction=e,output_flow=60.)
    run(f"e={e} fill",empty_fraction=e,output_flow=10.)
    run(f"e={e} dip",empty_fraction=e,output_flow=60.,feed=dip)
    run(f"e={e} level",empty_fraction=e,level_setpoint=5.,level_gain=4.,output_flow_bias=30.,feed=lambda t:100+50*np.sin(t))
    run(f"e={e} drain tol None",empty_fraction=e,output_flow=60.,tol=None)
