exec(open("2251/a.py").read().split("if __name__")[0]); warnings.simplefilter("ignore")
base=num(sv(mk())); V=lambda p,v=900.:setattr(p.units["aer"],"volume",v); f=mk(); V(f); vol=num(sv(f))
def revert():
  p=mk(); sv(p); V(p); eq("edit",num(sv(p)),vol); V(p,700.); eq("edit undone",num(sv(p)),base); s=sv(p); V(p); eq("old sol after 2nd edit, resolved",num(sv(s.plant)),base); eq("plant",num(sv(p)),vol)
T("revert",revert)
def kept():
  p=mk(); c=p.compile(); V(p); eq("compiled before any solve, plant edited",num(sv(c)),base); eq("plant",num(sv(p)),vol); eq("compiled again",num(sv(c)),base); c2=p.compile(); eq("2nd compiled",num(sv(c2)),vol); V(p,700.); eq("back",num(sv(p)),base); eq("2nd compiled again",num(sv(c2)),vol); eq("1st again",num(sv(c)),base)
  eq("c derivative",c.derivative(c.initial_state()),mk().derivative(mk().initial_state()))
T("kept",kept)
def copies():
  p=mk(); s=sv(p); d=copy.deepcopy(p); V(d); eq("deep copy edited",num(sv(d)),vol); eq("original after",num(sv(p)),base); V(p); eq("original edited",num(sv(p)),vol); V(d,700.); eq("copy back",num(sv(d)),base)
  c=copy.copy(p); eq("shallow copy",num(sv(c)),vol)
  ds=copy.deepcopy(s); eq("deep copied solution",num(ds),base); 
T("copies",copies)
def pick():
  p=mk(); 
  try: pickle.dumps(p); print("     pickles before a solve")
  except Exception as e: print("     pickle plant:",type(e).__name__,str(e)[:80])
  s=sv(p)
  for n,o in (("plant",p),("solution",s)):
    try: q=pickle.loads(pickle.dumps(o)); eq("pickled "+n,num(sv(q)) if n=="plant" else num(q),base)
    except Exception as e: print("     pickle after solve:",n,type(e).__name__,str(e)[:80])
T("pickle",pick)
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
T("grads",grads)
class My(Plant):
  def derivative(self,*a,**k): self.seen=getattr(self,"seen",0)+1; return super().derivative(*a,**k)
  def initial_state(self): return super().initial_state()*2.
def sub():
  p=mk(); p.__class__=My; s=sv(p); q=mk(); eq("subclass of Plant with its own initial_state",s.state,sv(q,y0=2*q.initial_state()).state)
T("subclass",sub)
def swp():
  p=mk(); sv(p); L=[]; t=time.time()
  for j in range(6): V(p,700.+j); sv(p); L.append(round(time.time()-t,1)); t=time.time()
  print("     edit+solve, s",L); t=time.time()
  for j in range(5): sv(p)
  print("     repeat solve ms",round((time.time()-t)*200)); t=time.time()
  for j in range(20): p.compile()
  print("     compile unchanged ms",round((time.time()-t)*50,1)); gc.collect()
  try:
    from aquakin.plant.compiled import CompiledPlant as C; print("     live CompiledPlants",sum(isinstance(o,C) for o in gc.get_objects()),"Plants",sum(type(o) is Plant for o in gc.get_objects()))
  except Exception as e: print(e)
T("sweep",swp)
def order():
  p=mk(); s=sv(p); 
  for n,fn in (("mass balance",lambda x:str(x.mass_balance(s))[:0]),("srt",lambda x:x.sludge_age(s).SRT),("check",lambda x:x.check().ok),("spec",lambda x:str(x.to_spec())==str(mk().to_spec())),("fig",lambda x:0)):
    try: print("     sol.plant",n,fn(s.plant),"| plant",fn(p))
    except Exception as e: print("     ",n,type(e).__name__,str(e)[:120])
  p.named_streams["wasted"]="spl.was"; print("     stream named later:",np.asarray(s.stream("wasted").Q).shape); p.set_temperature(10.); 
  try: s.plant.set_temperature(10.)
  except Exception as e: print("     edit sol.plant:",type(e).__name__,str(e)[:150])
T("order",order); print("BAD",bad)
