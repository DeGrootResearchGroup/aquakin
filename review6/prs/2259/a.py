# second minima: a profiled rate; a plant; a substrate-inhibited rate. Against an exhaustive closed-form or scipy search
import warnings,sys,os,tempfile,time; warnings.simplefilter("ignore")
root=os.path.dirname(os.path.dirname(__import__("aquakin").__file__)); src=open("2259/two.py").read()
exec(src.split("@pytest.fixture")[0]); from pathlib import Path; from aquakin.plant import *; from aquakin.plant import Plant
f=Path(tempfile.mkdtemp())/"pools.yaml"; f.write_text(MODEL); m=aquakin.load_model_from_file(f); r=aquakin.BatchReactor(m,aquakin.SpatialConditions.uniform(1))
def ref(cost,grid,starts,lo,hi): 
  c=np.array([min(least_squares(lambda q:cost(g,np.exp(q)),np.log(s),bounds=(np.log(lo),np.log(hi))).cost for s in starts) for g in grid]); return c-c.min()
S0=[(s,x,k) for s in (.2,.5,.8) for x in (.2,.5,.8) for k in (.03,.1,.6,2.)]
def show(tag,go):
  t=time.time()
  with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    try: p=go()
    except Exception as e: print(f"   {tag:36s} RAISES {type(e).__name__} {str(e)[:250]}",flush=True); return
  print(f"   {tag:36s} mle {p.mle:.3g} ci {[None if c is None else round(float(c),4) for c in p.ci]} rise {np.round(p.delta_loss,2)} {time.time()-t:.0f}s",[str(x.message)[:80] for x in w if "x64" not in str(x.message)][:3],flush=True); return p
both=BOTH; J=OptimizerConfig(n_starts=8,jitter=1.5); cold=SweepConfig(warm_start=False)
OPT={"default":{},"both starts":dict(optimizer=OptimizerConfig(starts=both)),"both starts, cold":dict(optimizer=OptimizerConfig(starts=both),sweep=cold),"advice: 8, jitter 1.5, cold":dict(optimizer=J,sweep=cold),"8, jitter 1.5, default sweep":dict(optimizer=J)}
# 1 profile a rate, pools free
G=np.geomspace(.03,2.,13); rr=ref(lambda k,q:(_product(q[0],q[1],k,q[2])-OBS)/SIGMA,G,S0,(.01,.01,.005),(10,10,20)); print("rate kS: exhaustive ci",_interp_ci(G,rr,1.92),"rise",np.round(rr,2))
for k,o in OPT.items(): show(k,lambda:aquakin.profile_likelihood(r,jnp.array([.5,.5,0.]),jnp.array(OBS),T_OBS,["one.kS","two.kX"],grid=G,profile_param="one.kS",free_ic=FreeICConfig(["S","X"],bounds=(.01,10.)),observed_species=["P"],loss="nll",sigma=SIGMA,priors=None,**o))
sig=OptimizerConfig(starts=both); show("both, sigma estimate",lambda:aquakin.profile_likelihood(r,jnp.array([.5,.5,0.]),jnp.array(OBS),T_OBS,["one.kS","two.kX"],grid=GRID,profile_ic="S",free_ic=FreeICConfig(["X"],bounds=(.01,10.)),observed_species=["P"],loss="nll",sigma="estimate",priors=None,optimizer=sig))
arr=OptimizerConfig(starts=[np.array([.5,.1]),np.array([.1,.5])]); show("array starts",lambda:aquakin.profile_likelihood(r,jnp.array([.5,.5,0.]),jnp.array(OBS),T_OBS,["one.kS","two.kX"],grid=GRID,profile_ic="S",free_ic=FreeICConfig(["X"],bounds=(.01,10.)),observed_species=["P"],loss="nll",sigma=SIGMA,priors=None,optimizer=arr))
# 2 a plant: two parallel first-order tanks measured only mixed; exchange of roles. Tank volumes give the two times.
p=Plant("two",time_unit="d"); p.add_unit(RatioSplitter("s",m,{"a":.4,"b":.6})); 
