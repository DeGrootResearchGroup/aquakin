exec(open("2198/a.py").read().split('if __name__')[0])
import dataclasses,copy
import aquakin.plant.steady_solve as ss
show=[("dig","X_ac")]
# fallback forced: max_iter=1 never converges, so the forward run gives the answer
def fb(tag,p,**k):
  k={"max_iter":1,**k}; s=time.time()
  with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    try: r=p.steady_state(**k)
    except Exception as e: print(f"{tag:40s} RAISES {type(e).__name__} {str(e)[:200]}",flush=True); return
  st=np.asarray(r.state); print(f"{tag:40s} {r.method} {r.converged} res {r.residual:.3e} t {r.time:.6g} sum {st.sum():.12g} {time.time()-s:.1f}s",flush=True); return st
K=dict(fallback_kwargs={"max_time":300.})
p=dig(); fb("digester",p,**K); fb("again",p,**K)
def fresh(tag,edit,**k):
  """edit the used plant, and a plant never solved, the same way"""
  a=dig(); fb("  before",a,**{**K,**k}); edit(a); x=fb(tag+" (edited after a run)",a,**{**K,**k}); b=dig(); edit(b); y=fb(tag+" (fresh)",b,**{**K,**k})
  if x is not None and y is not None: print("   ==> max rel diff",np.max(np.abs(x-y)/(np.abs(y)+1e-9)),flush=True)
def feed(p,**k): p.influents["feed_dig"]=dataclasses.replace(p.influents["feed_dig"],**k)
def vol(p): p.units["dig"].volume=3000.
def cond(p): p.set_temperature(26.85) if hasattr(p,"set_temperature") else None
fresh("set_temperature",cond)
def ctemp(p): p.units["dig"].conditions["T"]=300.
fresh("conditions dict",ctemp)
def addu(p): p.add_unit(CSTRUnit("x",adm,10.,["in"],conditions={"T":308.15})) if 0 else p.add_unit(ADM1DigesterUnit(name="b",model=adm,volume=500.)); p.connect("dig","b")
fresh("second unit added",addu)
# parameters, influent time
pp=p.default_parameters(); fb("other params",p,params=pp*1.01,**K); fb("other params, fresh",dig(),params=pp*1.01,**K)
# odd arguments
fb("tol jnp scalar",p,tol=jnp.asarray(1e-6),**K); fb("tol np.float64",p,tol=np.float64(1e-6),**K)
fb("norm criterion",p,fallback_kwargs={"max_time":300.,"criterion":"norm"}); fb("norm jnp ss_rtol",p,fallback_kwargs={"max_time":300.,"criterion":"norm","ss_rtol":jnp.asarray(1e-3)})
fb("atol scalar",p,fallback_kwargs={"max_time":300.,"atol":1e-9}); fb("atol vector",p,fallback_kwargs={"max_time":300.,"atol":jnp.full(p.initial_state().shape,1e-9)}); fb("scale_floor vector",p,scale_floor=jnp.full(p.initial_state().shape,1e-4),**K)
fb("rtol 1e-4",p,fallback_kwargs={"max_time":300.,"rtol":1e-4}); fb("max_steps 5",p,fallback_kwargs={"max_steps":5}); fb("max_time int",p,fallback_kwargs={"max_time":300})
fb("design",p,design={"dig.volume":2500.} if 0 else None,**K)
# time varying influent
q=Plant("v",time_unit="d"); q.add_unit(ADM1DigesterUnit(name="dig",model=adm,volume=2000.)); base=InfluentSeries.constant(adm,Q=100.,S_ac=20.,S_IN=.02,S_IC=.02,S_cat=.1,S_su=0.); 
q.add_influent("feed",dataclasses.replace(base,t=jnp.array([0.,10.]),Q=jnp.array([100.,50.]),C=jnp.stack([base.C[0]]*2)) if np.ndim(base.C)==2 else base,to="dig")
for t in (0.,10.,0.): fb(f"influent_time {t}",q,influent_time=t,**K)
# copy and pickle, params gradient
import pickle
try: c=copy.deepcopy(p); vol(c); fb("deepcopy then volume",c,**K); fb("original",p,**K)
except Exception as e: print("deepcopy",type(e).__name__,str(e)[:150])
b=dig(); fb("bsm1-like check",b,**K)

# plants of one spec share programs
sp=dig().to_spec(); a=Plant.from_spec(sp); b=Plant.from_spec(sp); fb("spec A",a,**K); fb("spec B (shared)",b,**K); vol(b); fb("spec B volume 3000",b,**K); fb("spec A again",a,**K); c=Plant.from_spec(sp); fb("spec C",c,**K)
sp["units"]["dig"]["volume"]=3000.; fb("spec with volume 3000",Plant.from_spec(sp),**K)
