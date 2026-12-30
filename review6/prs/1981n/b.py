exec(open("2251/a.py").read().split("if __name__")[0]); warnings.simplefilter("ignore")
def ex(tag,f):
  try: x=f(); print(tag,x,flush=True)
  except Exception as e: print(tag,"RAISES",type(e).__name__,str(e)[:140],flush=True)
p=mk(); y=p.initial_state(); q0=p.default_parameters(); sv(p); base=num(sv(p)); fd=p.influents["feed"]; TT=jnp.array([1.])
g=lambda Q,pl=None:(lambda pl:(pl.influents.__setitem__("feed",dataclasses.replace(fd,Q=fd.Q*0+Q)),pl.solve((0.,1.),t_eval=TT,y0=y,params=q0).state[-1])[1])(pl or p)
def then(): p.influents["feed"]=fd; return np.array_equal(num(sv(p)),base)
ex("traced feed under jit",lambda:(float(np.abs(np.asarray(jax.jit(g)(800.))-np.asarray(g(800.))).max()),then())); p.influents["feed"]=fd
ex("traced feed, fresh plant",lambda:float(np.abs(np.asarray(jax.jit(lambda Q:g(Q,mk()))(800.))-np.asarray(g(800.))).max())); p.influents["feed"]=fd
ex("gradient by the feed",lambda:(float(jax.grad(lambda Q:g(Q)[8])(500.)),float((g(501.)-g(499.))[8]/2),then())); p.influents["feed"]=fd
def vol(v): p.units["aer"].volume=v; return p.solve((0.,1.),t_eval=TT,y0=y,params=q0).state[-1]
ex("traced volume",lambda:(float(np.abs(np.asarray(jax.jit(vol)(900.))-np.asarray(vol(900.))).max()),vol(700.).shape,then()))
import time
for w in (mk,):
  z=w(); f=lambda:z.solve((0.,.01),t_eval=jnp.array([.01]),y0=y,params=q0).state.block_until_ready(); f(); [f() for _ in range(5)]; t=[]; 
  for _ in range(60): a=time.time(); f(); t.append(time.time()-a)
  print("repeated short solve ms",round(1e3*np.median(t),2)); f=lambda:z.steady_state(params=q0,y0=y,fallback=False,check_washout=False); f(); t=[]
  for _ in range(20): a=time.time(); f(); t.append(time.time()-a)
  print("repeated steady ms",round(1e3*np.median(t),2))
c=Plant("closed",time_unit="d"); c.add_unit(MixerUnit("mix",input_port_names=["f","r"],model=m)); c.add_unit(CSTRUnit("t",m,100.,["in"],conditions={"T":293.15})); c.connect("mix.out","t.in"); c.connect("t.out","mix.r"); c.add_influent("feed",m.influent(F,Q=10.),to="mix.f")
ex("closed loop outside",lambda:c.solve((0.,1.),t_eval=TT).state.shape); ex("closed loop inside",lambda:jax.jit(lambda s:c.solve((0.,1.),t_eval=TT).state*s)(1.).shape)
