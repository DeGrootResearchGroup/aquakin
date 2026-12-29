exec(open("2251/a.py").read().split("if __name__")[0]); warnings.simplefilter("ignore")
base=num(sv(mk())); V=lambda p,v=900.:setattr(p.units["aer"],"volume",v); f=mk(); V(f); vol=num(sv(f))
import traceback
def grads():
  p=mk(); sv(p); y0=p.initial_state(); fd=p.influents["feed"]; i=int(p.named_state(jnp.arange(y0.size,dtype=float))["aer"]["SNH"])
  def g(Q,pl=p):
    pl.influents["feed"]=dataclasses.replace(fd,Q=fd.Q*0+Q); return pl.solve((0.,1.),t_eval=jnp.array([1.]),y0=y0).state[-1,i]
  a=float(jax.grad(g)(500.)); p.influents["feed"]=fd; eq("solve after a gradient by influent",num(sv(p)),base); h=(float(g(500.5))-float(g(499.5))); print("     grad",a,"diff",h); eq("grad right",a,h,1e-4*abs(h)); p.influents["feed"]=fd
  def gv(v):
    p.units["aer"].volume=v; return p.solve((0.,1.),t_eval=jnp.array([1.]),y0=y0).state[-1,i]
  p.influents['feed']=fd; sv(p)
  try: b=float(jax.grad(gv)(700.)); print("     grad by volume",b)
  except Exception as e: print("     grad by volume",type(e).__name__,str(e)[:120])
  V(p,700.); eq("solve after a gradient by volume",num(sv(p)),base)
  k=p.parameter_index([n for n in p.parameter_names() if n.endswith("muA")][0]); pp=p.default_parameters()
  G=jax.grad(lambda x:p.solve((0.,1.),t_eval=jnp.array([1.]),y0=y0,params=pp.at[k].set(x)).state[-1,i]); a=float(G(float(pp[k]))); V(p); b=float(G(float(pp[k]))); q=mk(); V(q); c=float(jax.grad(lambda x:q.solve((0.,1.),t_eval=jnp.array([1.]),y0=y0,params=pp.at[k].set(x)).state[-1,i])(float(pp[k]))); eq("gradient after edit",b,c); print("     moved",a,b)
  J=jax.jit(lambda x:p.solve((0.,1.),t_eval=jnp.array([1.]),y0=y0,params=pp.at[k].set(x)).state[-1]); J(.5); eq("jit",J(float(pp[k])),sv(p).state[-1],1e-9*3000)

try: grads()
except Exception: print("".join(traceback.format_exc().splitlines(True)[-28:]))

def leaks(n):
  p=mk(); sv(p); fd=p.influents["feed"]; y0=p.initial_state()
  @jax.jit
  def traced(Q):
    p.influents["feed"]=dataclasses.replace(fd,Q=fd.Q*0+Q); return p.solve((0.,1.),t_eval=jnp.array([1.]),y0=y0).state[-1]
  x=traced(800.); q(p,800.) if 0 else None; p.influents["feed"]=dataclasses.replace(fd,Q=fd.Q*0+800.); eq("jit over influent = plain",x,p.solve((0.,1.),t_eval=jnp.array([1.]),y0=y0).state[-1],1e-9*3000); eq("traced twice",traced(500.),sv(mk()).state[-1],1e-9*3000)
  z=jax.vmap(lambda Q:traced(Q))(jnp.array([500.,800.])); eq("vmap",z[1],x,1e-6)
  p.influents["feed"]=fd; eq("after all",num(sv(p)),base)
  c=p.compile(); G=lambda Q:float(p.steady_state(max_iter=60).state[5]); 
T("traced influent",lambda:leaks(1))
def cal():
  p=mk(); n=[x for x in p.parameter_names() if x.endswith("muH")][0]; y0=p.initial_state(); s=sv(p); d=np.asarray(s.stream("clar.overflow").C)[:,m.species_index["SS"]][:,None]
  r=p.calibrate(d,TE,[n],t_span=(0.,1.),y0=y0,observables=[("clar.overflow","SS")]); V(p); r2=p.calibrate(d,TE,[n],t_span=(0.,1.),y0=y0,observables=[("clar.overflow","SS")]); w=mk(); V(w); r3=w.calibrate(d,TE,[n],t_span=(0.,1.),y0=y0,observables=[("clar.overflow","SS")]); eq("fit after an edit = fit of fresh",r2.params,r3.params); print("    ",float(r.params_named[n]),float(r2.params_named[n]))
T("calibrate",cal)
def sens():
  p=mk(); n=[x for x in p.parameter_names() if x.endswith("muH")]; pp=p.default_parameters(); y0=p.initial_state(); g=lambda z:np.asarray(z.solve_sensitivity(pp,n,t_span=(0.,1.),t_eval=TE,y0=y0)[2]); a=g(p); V(p); b=g(p); w=mk(); V(w); eq("sensitivity after edit",b,g(w)); st=lambda z:np.asarray(z.steady_state_sensitivity(lambda y:y[:3],n).sensitivity if 0 else z.steady_state(max_iter=80).state); eq("steady after",st(p),st(w)); V(p,700.); eq("sens back",g(p),a)
T("sens",sens)
def thread():
  from concurrent.futures import ThreadPoolExecutor as E
  p=mk()
  with E(4) as ex: R=list(ex.map(lambda i:num(sv(p)),range(8)))
  for r in R: eq("threads",r,base)
T("threads",thread); print("BAD",bad)
