exec(open("2197/a.py").read().split('if __name__')[0])
def data(p,truth,units,noise,y0):
  sol=p.solve((0.,10.),t_eval=T,params=p.parameter_values(truth),y0=y0); D=np.stack([np.asarray(sol.C_named(u,"A")) for u in units],1); return D+noise*np.random.default_rng(0).normal(size=D.shape)
def prof(tag,truth,grid,start=(.3,.3),names=None,who="s.a",units=None,params=None,noise=0.,**kw):
  p=mk(start); y0=jnp.zeros(p.initial_state().shape); n=len(start); names=names or [f"s.{x}" for x in "abcd"[:n]]; units=units or [f"st{x}" for x in "abcd"[:n]]; D=data(p,truth,units,noise,y0)
  if params is not None: kw["params"]=p.parameter_values(params)
  kw.setdefault("sigma",.01)
  with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    try: r=plant_profile_likelihood(p,D,T,names,profile_param=who,grid=np.array(grid),t_span=(0.,10.),y0=y0,observables=[(u+".out","A") for u in units],**kw)
    except Exception as e: print(f"{tag:42s} RAISES {type(e).__name__} {str(e)[:230]}",flush=True); return
  print(f"{tag:42s} loss {np.round(np.asarray(r.loss),4)} mle {r.mle} ci {getattr(r,'ci',None)} others",[None if f is None else {k:round(float(v),4) for k,v in f.params_named.items() if k!=who} for f in r.fits],"\n      ",sorted({str(x.message)[:150] for x in w if "64" not in str(x.message)[:60]}),flush=True)
t={"s.a":.75,"s.b":.1}; g=[.74,.75,.76]
prof("issue",t,g); prof("held b .3",t,g,names=["s.a","A_to_B.k"] if 0 else ["s.a",mk().parameter_names()[0]])
prof("held b .1 in params",t,g,names=["s.a",mk().parameter_names()[0]],params={"s.b":.1})
prof("wide grid to 1",t,[.5,.7,.75,.9,.99,1.]); prof("grid past 1",t,[.75,1.2])
prof("grid 1, no truth room",{"s.a":.95,"s.b":0.},[.9,.95,1.])
for tr in ("positive_log","logit"): prof("grid to 1, "+tr,t,[.7,.75,.9,1.],transforms={"s.b":tr})
prof("b bounded >= .3",t,[.6,.7,.76],optimizer=aquakin.OptimizerConfig(bounds={"s.b":(.3,1.)}))
prof("three fractions",{"s.a":.6,"s.b":.05,"s.c":.3},[.55,.6,.65],start=(.25,.25,.25))
prof("three, c held .25",{"s.a":.6,"s.b":.05,"s.c":.25},[.55,.6,.7,.76],start=(.25,.25,.25),names=["s.a","s.b"])
prof("sigma estimate, noise",t,g+[.8],noise=.01,sigma="estimate"); prof("sigma given, noise",t,g+[.8],noise=.01)
prof("no warm start",t,g,sweep=aquakin.SweepConfig(warm_start=False))
prof("4 starts",t,g,optimizer=aquakin.OptimizerConfig(n_starts=4)); prof("gauss newton",t,g,optimizer=aquakin.OptimizerConfig(method="gauss_newton"),sigma=.01)
prof("start by the user",t,g,optimizer=aquakin.OptimizerConfig(starts=[{"s.a":.3,"s.b":.3}]))
prof("start above in params",t,[.4,.5],params={"s.a":.1,"s.b":.8})
