# plants: time once compiled, steps and error with the option, from usual and moved starts; the errors against a tight solve
import warnings,sys,time; warnings.simplefilter("ignore")
sys.argv=["l",sys.argv[1],"0","x"]; import os; os.chdir(".."); exec(open("2262/l.py").read().split("f=np.asarray(p.derivative")[0])
I=aquakin.IntegratorConfig; base=p._coerce_params(base)
from aquakin.core.tolerance import default_atol
def tm(f): a=time.time(); f(); return time.time()-a
te=np.array([1.,3.,7.,14.])
for s in range(int(os.environ['S0']),int(os.environ['S1'])):
  y=y0 if s==0 else y0*jnp.asarray(1+np.random.default_rng(s).uniform(-.4,.4,y0.size)); 
  try: t=np.asarray(p.solve((0.,14.),t_eval=te,y0=y,params=base,rtol=1e-9,integrator=I(max_steps=500000)).state)
  except Exception as e: print("tight",str(e)[:80]); continue
  for rt in (1e-4,1e-6):
    o=[]
    for l,i in (("off",I(max_steps=200000)),("on",I(reuse_jacobian=True,max_steps=200000))):
      f=lambda:np.asarray(p.solve((0.,14.),t_eval=te,y0=y,params=base,rtol=rt,integrator=i).state)
      try: z=f(); d=float(np.median([tm(f) for _ in range(5)])); w=1e-6*np.abs(np.asarray(y)).max()*0+np.asarray(default_atol(y,p.initial_state()))+rt*np.abs(t).max(0); e=np.abs((z-t)/w); o.append(f"{l} {d:.2f}s worst {e.max():.3g} rms {np.sqrt((e**2).mean()):.2g}")
      except Exception as e: o.append(l+" FAILED "+str(e)[:80])
    print(which,"start",s,"rtol",rt,"|",o,flush=True)
