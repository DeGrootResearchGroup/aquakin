exec(open("2251/a.py").read().split("if __name__")[0]); warnings.simplefilter("ignore")
base=num(sv(mk())); V=lambda p,v=900.:setattr(p.units["aer"],"volume",v); f=mk(); V(f); vol=num(sv(f))
import traceback
def grads():
  p=mk(); y0=p.initial_state(); fd=p.influents["feed"]; i=int(p.named_state(jnp.arange(y0.size,dtype=float))["aer"]["SNH"])
  def g(Q,pl=p):
    pl.influents["feed"]=dataclasses.replace(fd,Q=fd.Q*0+Q); return pl.solve((0.,1.),t_eval=jnp.array([1.]),y0=y0).state[-1,i]
  a=float(jax.grad(g)(500.)); p.influents["feed"]=fd; eq("solve after a gradient by influent",num(sv(p)),base); h=(float(g(500.5))-float(g(499.5))); print("     grad",a,"diff",h); eq("grad right",a,h,1e-4*abs(h)); p.influents["feed"]=fd
  def gv(v):
    p.units["aer"].volume=v; return p.solve((0.,1.),t_eval=jnp.array([1.]),y0=y0).state[-1,i]
  try: b=float(jax.grad(gv)(700.)); print("     grad by volume",b)
  except Exception as e: print("     grad by volume",type(e).__name__,str(e)[:120])
  V(p,700.); eq("solve after a gradient by volume",num(sv(p)),base)
  k=p.parameter_index([n for n in p.parameter_names() if n.endswith("muA")][0]); pp=p.default_parameters()
  G=jax.grad(lambda x:p.solve((0.,1.),t_eval=jnp.array([1.]),y0=y0,params=pp.at[k].set(x)).state[-1,i]); a=float(G(float(pp[k]))); V(p); b=float(G(float(pp[k]))); q=mk(); V(q); c=float(jax.grad(lambda x:q.solve((0.,1.),t_eval=jnp.array([1.]),y0=y0,params=pp.at[k].set(x)).state[-1,i])(float(pp[k]))); eq("gradient after edit",b,c); print("     moved",a,b)
  J=jax.jit(lambda x:p.solve((0.,1.),t_eval=jnp.array([1.]),y0=y0,params=pp.at[k].set(x)).state[-1]); J(.5); eq("jit",J(float(pp[k])),sv(p).state[-1],1e-9*3000)

try: grads()
except Exception: print("".join(traceback.format_exc().splitlines(True)[-28:]))
def leak():
  import resource
  from aquakin.plant.compiled import CompiledPlant as C
  p=mk(); L=[]
  for j in range(16):
    V(p,700.+j); sv(p)
    if j%5==0: gc.collect(); L.append((sum(isinstance(o,C) for o in gc.get_objects()),sum(type(o) is Plant for o in gc.get_objects()),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024))
  print("compiled, plants, MB after 1,6,11,16 edits",L)
leak()

