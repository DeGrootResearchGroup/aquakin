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
# an inert species' initial pool, start at the mean of the data
T3=jnp.array([.5,1.,1.5,2.])
def pool(data,start,**kw):
  return aquakin.calibrate(B,C.at[asm.species_index["SI"]].set(start),jnp.asarray(data,float)[:,None],T3,[],observed_species=["SI"],free_ic=aquakin.FreeICConfig(["SI"],bounds=(1.,100.)),laplace=False,**kw)

hits=[]
for start in list(range(1,41)):
  for name,off in (("pair",[-.25*1,.25,-.5,.5]),):
    dat=[start+x*(1 if start<4 else 4) for x in off]
    for kw in ({},{"loss":"nll","sigma":1.}):
      with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); r=pool(dat,float(start),**kw)
      if any("no observation" in str(x.message) for x in w): hits.append((start,bool(kw),r.converged))
print("false alarms, pool at the mean of its data:",hits,flush=True)
# a fit continued from its own result, several
bad=[]
for seed in range(12):
  y=(clean+np.random.default_rng(seed).normal(size=4)*.03)[:,None]
  p=[.1]
  for i in range(4):
    with warnings.catch_warnings(record=True) as w:
      warnings.simplefilter("always"); r=fit(y,initial_params=jnp.array(p),optimizer=O(tol=1e-14,method="gauss_newton")); p=[r.params_named["A_to_B.k"]]
    if any("no observation" in str(x.message) for x in w): bad.append((seed,i))
print("false alarms, refits from own optimum",bad)
# time-shift: observation 'responds' only through the stop time; tiny effect
Y=np.asarray(B.solve(C,t_span=(0.,2.),t_eval=T3).C_named("SNH"))
def asmfit(sp,data,free,C0=C,**kw): return aquakin.calibrate(B,C0,jnp.asarray(data)[:,None],T3,free,observed_species=[sp],laplace=False,**kw)
C_noA=C.at[asm.species_index["XB_A"]].set(0.)
go("muA with no nitrifiers",lambda:asmfit("SNH",Y*.9,["muA"],C0=C_noA),True)
go("tiny response: SI beside",lambda:asmfit("SNH",Y*.9,["muA"]),False)
go("prior and data",lambda:asmfit("SNH",Y*.9,["muA"],loss="nll",sigma=.5,priors=aquakin.PriorConfig(use_model=False,extra={"muA":(.6,.1)})),False)
go("prior strong, weak data",lambda:asmfit("SNH",Y*.9,["muA"],loss="nll",sigma=1e5,priors=aquakin.PriorConfig(use_model=False,extra={"muA":(.6,1e-3)})),False)
go("prior strong, weaker data",lambda:asmfit("SNH",Y*.9,["muA"],loss="nll",sigma=1e7,priors=aquakin.PriorConfig(use_model=False,extra={"muA":(.6,1e-4)})),False)
go("two fits quietened by default filter?",lambda:asmfit("SI",[31.,31.,31.,31.],["muA"]),True)
