exec(open("2197/a.py").read().split("def mk(")[0])
mk0="A_to_B.k"
# reactors, several data sets and pools
r=aquakin.BatchReactor(m,aquakin.SpatialConditions.uniform(1,T=293.15)); C=m.default_concentrations(); k=mk0
s=r.solve(C,m.default_parameters(),(0.,10.),t_eval=T) if 1 else 0; D=np.asarray(s.C)+.01*np.random.default_rng(1).normal(size=s.C.shape)
def rf(tag,**kw):
  try: f=aquakin.calibrate(r,D,T,[k],C0=C,loss="nll",sigma="estimate",**kw); print(tag,repr(float(f.params_named[k])),[repr(float(x)) for x in np.ravel(f.sigma_estimate)],flush=True)
  except Exception as e: print(tag,type(e).__name__,str(e)[:200],flush=True)
rf("reactor"); rf("reactor laplace",laplace=True); rf("reactor pools",free_ic=aquakin.FreeICConfig(species=["A"]))
