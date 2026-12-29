exec(open("2101/a.py").read())
from aquakin.plant.sensitivity import PlantSensitivitySettings as PS
def T(tag,f):
  try: print(f"{tag:58s}",f(),flush=True)
  except Exception as e: print(f"{tag:58s} RAISES {type(e).__name__} {str(e)[:170]}",flush=True)
  jax.clear_caches()
# derivatives of the CSTR/delay/storage across several switches by flow size, tank volume, tau
def pl(kind,expr="q*step(t-1)-q*step(t-2)+2*q*step(t-4)+0.5*q*step(mod(t,0.7)-0.3)",f0=.0):
  u={"cstr":lambda:CSTRUnit("u",m,50.,["in"],conditions={"T":293.15},size_parameters=True),"delay":lambda:HydraulicDelayUnit("u",m,tau=.5),"storage":lambda:StorageTank("u",m,volume=2000.,initial_fraction=f0,output_flow=5.,size_parameters=True)}[kind]()
  p=Plant("p",time_unit="d"); p.add_unit(SetpointSplitter("pump",m,{"on":expr},remainder_port="out",constants={"q":100.})); p.add_unit(u); p.add_influent("f",InfluentSeries.constant(m,{"SI":100.},Q=1000.),to="pump"); p.connect("pump.on","u"); return p
for kind in ("cstr","delay","storage"):
  p=pl(kind); pp=p.default_parameters(); nm=[n for n in p.parameter_names() if n in("pump.q","u.volume","u.output_flow")]; ix=[p.parameter_index(n) for n in nm]; y0=p.initial_state(); n=p.named_state(jnp.arange(y0.size)*1.)["u"]; j=int([v for k,v in n.items() if k.endswith("SI")][0])
  def f(x,**k): return p.solve((0.,5.5),t_eval=jnp.array([5.5]),y0=y0,params=pp.at[jnp.array(ix)].set(x),**k).state[-1,j]
  x0=pp[jnp.array(ix)]; ref=dict(rtol=1e-10,atol=1e-10)
  def fd():
    return np.array([(float(f(x0.at[i].multiply(1+1e-4),**ref))-float(f(x0.at[i].multiply(1-1e-4),**ref)))/(2e-4*float(x0[i])) for i in range(len(ix))])
  T(f"{kind} {nm} differences",lambda:fd().round(8)); T("   reverse",lambda:np.asarray(jax.grad(f)(x0)).round(8)); T("   reverse order 5",lambda:np.asarray(jax.grad(lambda x:f(x,integrator=aquakin.IntegratorConfig(order=5)))(x0)).round(8))
  T("   forward",lambda:np.asarray(jax.jacfwd(lambda x:f(x,diff=aquakin.DifferentiationConfig(mode="forward",method="through_solve")))(x0)).round(8))
  for c in ("staggered","simultaneous"): T("   sensitivity "+c,lambda:np.asarray(p.solve_sensitivity(pp,ix,t_span=(0.,5.5),t_eval=jnp.array([5.5]),y0=y0,settings=PS(corrector=c))[2])[-1,j].round(8))
# saves around a switch
p=mk("100*step(t-5)",HydraulicDelayUnit("d",m,tau=.5)); y0=p.initial_state(); te=np.array([0,4.999999,5-1e-13,5-3e-14,5.,5+3e-14,5+1e-13,5.000001,5.1,8.]); ex=100*(1-np.exp(-np.maximum(te-5,0)/.5))
for k,v in {"o3":{},"o5":dict(integrator=aquakin.IntegratorConfig(order=5)),"fast":dict(forward_fast=True)}.items(): T("saves around a switch "+k,lambda:"max err %.1e"%np.max(np.abs(np.asarray(p.solve((0.,8.),t_eval=jnp.asarray(te),y0=y0,**v).stream("d.out").Q)-ex)))
for t0 in (5.,5.0000000001,4.99999999999999,-3.):
  for k,v in {"o3":{},"fast":dict(forward_fast=True)}.items(): T(f"span from {t0} {k}",lambda:"err %.1e"%abs(float(p.solve((t0,8.),t_eval=jnp.array([8.]),y0=y0,**v).stream("d.out").Q[-1])-100*(1-np.exp(-(8-max(t0,5.))/.5))))
q=mk("100*step(t)+50*step(t+1)",HydraulicDelayUnit("d",m,tau=.5)); T("switches at 0 and -1, span from -3",lambda:"err %.1e"%abs(float(q.solve((-3.,2.),t_eval=jnp.array([2.]),y0=y0).stream("d.out").Q[-1])-(150*(1-np.exp(-4.))+(50*(1-np.exp(-2.))-0)*np.exp(-4.)))) 
T("budget of 12 steps",lambda:p.solve((0.,8.),t_eval=jnp.array([8.]),y0=y0,max_steps=12).state.shape)
T("budget of 12 steps, fast",lambda:p.solve((0.,8.),t_eval=jnp.array([8.]),y0=y0,max_steps=12,forward_fast=True).state.shape)
T("budget of 40 steps",lambda:p.solve((0.,8.),t_eval=jnp.array([8.]),y0=y0,max_steps=40).state.shape)
# record with samples on the switch
def rec():
  p=Plant("p",time_unit="d"); p.add_unit(SetpointSplitter("pump",m,{"on":"100*step(t-5)"},remainder_port="out")); p.add_unit(HydraulicDelayUnit("d",m,tau=.5)); c=np.asarray(m.influent({"SI":100.},Q=1.).C); c=c[0] if c.ndim==2 else c
  p.add_influent("f",InfluentSeries(t=np.array([0.,4.,5.,5.+5e-14,6.,9.]),Q=np.array([900.,1000,1000,1000,1100,1000]),C=np.tile(c,(6,1)),model=m),to="pump"); p.connect("pump.on","d"); return "err %.1e"%abs(float(p.solve((0.,8.),t_eval=jnp.array([8.])).stream("d.out").Q[-1])-100*(1-np.exp(-6.)))
T("record sampled on the switch",rec)
# empty tank
for fr in (0.,1e-7,1e-3):
  for Q in (100.,1e-3):
    for k,v in {"o3":{},"o5":dict(integrator=aquakin.IntegratorConfig(order=5)),"fast":dict(forward_fast=True),"tight":dict(rtol=1e-9)}.items():
      def g():
        p=mk(f"{Q}*step(t-1)",StorageTank("s",m,volume=1000.,initial_fraction=fr)); y=p.initial_state(); n=p.named_state(y)["s"]; s=p.solve((0.,3.),t_eval=jnp.array([1.0001,3.]),y0=y,**v); a=[p.named_state(z)["s"] for z in s.state]; V=[float(z["V"]) for z in a]; ex=[1000*fr+Q*d for d in(1e-4,2.)]; Ce=[(1000*fr*float(n["SI"])+Q*d*100)/e if e else 0 for d,e in zip((1e-4,2.),ex)]
        return f"V err {max(abs(x-e)/max(e,1e-12) for x,e in zip(V,ex)):.0e} SI at 9 s after, at the end: {float(a[0]['SI']):.4g} {float(a[1]['SI']):.6g} exact {Ce[0]:.4g} {Ce[1]:.6g}"
      T(f"tank from {fr:g} full, {Q:g} m3/d, {k}",g)
