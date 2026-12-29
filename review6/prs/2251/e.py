exec(open("2251/b.py").read().split("def revert()")[0])
def cal():
  p=mk(); n=[x for x in p.parameter_names() if x.endswith("muH")][0]; y0=p.initial_state(); s=sv(p); d=np.asarray(s.stream("clar.overflow").C)[:,m.species_index["SNH"]][:,None]*1.02; k=dict(t_span=(0.,1.),y0=y0,observables=[("clar.overflow",["SNH"])])
  r=p.calibrate(d,TE,[n],**k); V(p); r2=p.calibrate(d,TE,[n],**k); w=mk(); V(w); r3=w.calibrate(d,TE,[n],**k); eq("fit after an edit = fit of a fresh plant",r2.params,r3.params); print("    ",[float(x.params_named[n]) for x in (r,r2)]); w=mk(); eq("first fit",r.params,w.calibrate(d,TE,[n],**k).params)
T("calibrate",cal)
def one(v=700.,Q=500.):
  p=Plant("p",time_unit="d"); p.add_unit(CSTRUnit("aer",m,v,["in"],conditions={"T":293.15},aeration=Aeration(kla=120.,do_sat=8.))); p.add_influent("feed",m.influent(F,Q=Q),to="aer.in"); return p
def tr():
  p=one(); fd=p.influents["feed"]; y0=p.initial_state(); go=lambda z:z.solve((0.,1.),t_eval=jnp.array([1.]),y0=y0).state[-1]
  def g(Q): p.influents["feed"]=dataclasses.replace(fd,Q=fd.Q*0+Q); return go(p)[8]
  b0=go(p); a=float(jax.grad(g)(500.)); p.influents["feed"]=fd; eq("solve after a gradient by the influent",go(p),b0); h=float(g(501.)-g(499.))/2; eq("gradient right",a,h,1e-3*abs(h)); eq("jit of a traced influent",jax.jit(g)(800.),go(one(Q=800.))[8],1e-6)
  p.influents["feed"]=fd; eq("concrete again",go(p),b0); eq("vmap",jax.vmap(g)(jnp.array([500.,800.]))[1],go(one(Q=800.))[8],1e-6); p.influents["feed"]=fd; eq("concrete after vmap",go(p),b0)
  f=jax.jit(lambda pp:p.solve((0.,1.),t_eval=jnp.array([1.]),y0=y0,params=pp).state[-1]); x=f(p.default_parameters()); eq("user's jit",x,b0,1e-6); V(p); eq("plant after edit",go(p),go(one(900.)))
  s=p.solve((0.,1.),t_eval=jnp.array([1.]),y0=y0); G=jax.grad(lambda pp:p.solve((0.,1.),t_eval=jnp.array([1.]),y0=y0,params=pp).stream("aer.out").C[-1,8]); g1=G(p.default_parameters()); w=one(900.); eq("grad of a stream",g1,jax.grad(lambda pp:w.solve((0.,1.),t_eval=jnp.array([1.]),y0=y0,params=pp).stream("aer.out").C[-1,8])(w.default_parameters()))
#; print("BAD",bad)
