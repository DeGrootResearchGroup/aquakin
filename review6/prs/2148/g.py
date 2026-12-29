exec(open("2148/b.py").read().split("r=np.random")[0])
def one(tag,R,y,T,chk):
  N[:]=[0,0]
  try: C=np.asarray(R.solve(y,(0.,T),np.array([T])).C); jax.effects_barrier(); print(f"{tag}: err {chk(C[0]):.0e} steps {N[0]}+{N[1]}",flush=True)
  except Exception as x: print(f"{tag}: RAISES {type(x).__name__}",flush=True)
for n in ("ozone_bromate","uv_h2o2"):
  m=aquakin.load_model(n)
  for T in (6e2,3600.,86400.,1e6):
    for kw in ({},dict(rtol=1e-4)): 
      R=aquakin.BatchReactor(m,m.default_conditions(),settings=aquakin.SolverSettings(**kw)); ref=np.asarray(aquakin.BatchReactor(m,m.default_conditions(),settings=aquakin.SolverSettings(rtol=1e-8)).solve(m.default_concentrations(),(0.,T),np.array([T])).C)[0]
      one(f"{n} T {T:g} {kw}",R,m.default_concentrations(),T,lambda c:np.max(np.abs(c-ref))/np.max(np.abs(ref)))
for kf in 10**np.arange(11,15.1,.5):
  for o in (3,5):
    m=mk(kf,kf)
    for kw in ({},dict(rtol=1e-4,atol=1e-3)):
      R=aquakin.BatchReactor(m,m.default_conditions(),settings=aquakin.SolverSettings(integrator=aquakin.IntegratorConfig(order=o),**kw))
      for T in (10.,30.,100.): one(f"kf {kf:.0e} order {o} {'loose' if kw else 'default'} T {T:g}",R,m.default_concentrations(),T,lambda c:abs(c[0]+c[1]-10*np.exp(-.05*T))/10)
