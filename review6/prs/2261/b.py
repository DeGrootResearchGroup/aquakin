exec(open("2261/a.py").read().split('t={"s.a"')[0])
# sigma="estimate": noise level, both versions, over kinds of fit; then the issue's case
def est(tag,truth,bounds=None,transforms=None,**kw):
  p=mk(); y0=jnp.zeros(p.initial_state().shape); D=data(p,truth,["sta","stb"],.01,y0); o={k:kw.pop(k) for k in("method","n_starts") if k in kw}
  if bounds: o["bounds"]=bounds
  with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    try: f=p.calibrate(D,T,kw.pop("names",["s.a","s.b"]),t_span=(0.,10.),y0=y0,observables=[("sta.out","A"),("stb.out","A")],loss="nll",sigma="estimate",optimizer=aquakin.OptimizerConfig(**o),**({"transforms":transforms} if transforms else {}),**kw)
    except Exception as e: print(f"{tag:30s} RAISES {type(e).__name__} {str(e)[:160]}",flush=True); return
  print(f"{tag:30s}",{k:round(float(v),9) for k,v in f.params_named.items()},"sigma",[repr(float(x)) for x in np.ravel(f.sigma_estimate)],"std",f.params_named_std if hasattr(f,"params_named_std") else None,[str(x.message)[:130] for x in w if "calibrate" in str(x.message)],flush=True)
t={"s.a":.75,"s.b":.1}; u={"s.a":.35,"s.b":.25}
est("ordinary",u); est("ordinary laplace",u,laplace=True); est("ordinary gn",u,method="gauss_newton"); est("3 starts",u,n_starts=3)
est("past 1",t,bounds={"s.a":(0.,1.),"s.b":(.3,1.)}); est("past 1 laplace",t,bounds={"s.a":(0.,1.),"s.b":(.3,1.)},laplace=True); est("past 1 gn",t,bounds={"s.a":(0.,1.),"s.b":(.3,1.)},method="gauss_newton"); est("no room",t,bounds={"s.a":(.8,1.),"s.b":(.3,1.)}); est("rate too",u,names=["s.a","s.b",mk().parameter_names()[0]])
# reactors, several data sets and pools
r=aquakin.BatchReactor(m); C=m.default_concentrations(); k=m.parameter_names()[0] if hasattr(m,"parameter_names") else list(m.parameters)[0]
s=r.solve(C,m.default_parameters(),(0.,10.),t_eval=T) if 1 else 0; D=np.asarray(s.C)+.01*np.random.default_rng(1).normal(size=s.C.shape)
def rf(tag,**kw):
  try: f=aquakin.calibrate(r,D,T,[k],C0=C,loss="nll",sigma="estimate",**kw); print(tag,repr(float(f.params_named[k])),[repr(float(x)) for x in np.ravel(f.sigma_estimate)],flush=True)
  except Exception as e: print(tag,type(e).__name__,str(e)[:200],flush=True)
rf("reactor"); rf("reactor laplace",laplace=True); rf("reactor pools",free_ic=aquakin.FreeICConfig(species=["A"]))
