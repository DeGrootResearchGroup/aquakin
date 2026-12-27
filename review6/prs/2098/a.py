import warnings, numpy as np, jax.numpy as jnp, aquakin, os, traceback
ROOT=os.path.dirname(os.path.dirname(aquakin.__file__))
simple=aquakin.load_model_from_file(ROOT+"/tests/fixtures/simple_model.yaml"); R=aquakin.BatchReactor(simple,simple.default_conditions())
asm=aquakin.load_model("asm1"); B=aquakin.BatchReactor(asm,asm.default_conditions()); C=asm.default_concentrations()
O=aquakin.OptimizerConfig
def go(tag,f,want):
  with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    try: r=f(); out=f"conv={r.converged} n={r.n_iter} loss={r.loss:.4g} p={ {k:round(v,5) for k,v in r.params_named.items()} } msg={r.message[:60]}"
    except Exception as e: out="EXC "+type(e).__name__+" "+str(e)[:200]
  told=any("no observation responds" in str(x.message) for x in w)
  print(("ok  " if told==want else "*** "),tag,"told" if told else "quiet",out,[(os.path.basename(x.filename),x.lineno) for x in w if "no observation" in str(x.message)],flush=True)
t=jnp.array([1.,2.,4.,8.]); k=0.1; clean=np.exp(-k*np.asarray(t))
noise=np.array([.02,-.03,.01,.01]); d=(clean+noise)[:,None]
fit=lambda data,free=["A_to_B.k"],C0=[1.,0.],obs=["A"],T=t,**kw: aquakin.calibrate(R,jnp.array(C0),jnp.asarray(data),T,free,observed_species=obs,**{"laplace":False,**kw})
go("ordinary",lambda:fit(d),False)
r=fit(d); go("start at its own optimum",lambda:fit(d,initial_params=jnp.array([r.params_named["A_to_B.k"]])),False)
for tr in ("none","positive_log","logit"):
  for b,s in (((1e-6,.05),.05),((.2,1.),.2),((.2,1.),1.)):
    go(f"at bound {tr} {b} start {s}",lambda:fit(d,optimizer=O(bounds={"A_to_B.k":b}),transforms={"A_to_B.k":tr},initial_params=jnp.array([s])),False)
go("all-zero data",lambda:fit(0*d),False); go("zero data, zero predictions",lambda:fit(0*d,C0=[0.,0.]),False)
go("nothing to decay, data not zero",lambda:fit(d,C0=[0.,0.]),True)
nd=d.copy(); nd[1]=np.nan; go("a missing value",lambda:fit(nd),False)
# an inert species' initial pool, start at the mean of the data
T3=jnp.array([.5,1.,1.5,2.])
def pool(data,start,**kw):
  return aquakin.calibrate(B,C.at[asm.species_index["SI"]].set(start),jnp.asarray(data,float)[:,None],T3,[],observed_species=["SI"],free_ic=aquakin.FreeICConfig(["SI"],bounds=(1.,100.)),laplace=False,**kw)
for start in (30.,29.,25.):
  for kw in ({},{"loss":"nll","sigma":1.},{"loss":"nll","sigma":"estimate"},{"optimizer":O(method="gauss_newton")}):
    go(f"SI pool, start {start}, data 28 32 29 31 {kw}",lambda:pool([28.,32.,29.,31.],start,**kw),False)
