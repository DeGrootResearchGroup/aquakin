# threads: plants built and solved in 4 threads, released at every program (and everything cleared at every program)
exec(open("2263/a.py").read().split("n0=[0,0]")[0])
from concurrent.futures import ThreadPoolExecutor as E; import threading,traceback
T=jnp.array([.5,1.]); vols=[100.+k for k in range(12)]; tr.PROGRAMS_BETWEEN=float("inf"); tr.MAPS_SHARE=float("inf")
f=lambda v:np.asarray(mk(v).solve((0.,1.),t_eval=T).state)
def g(v): p=mk(v); q=p.default_parameters(); return np.asarray(jax.grad(lambda z:p.solve((0.,1.),t_eval=T,params=z).state[-1].sum())(q))
refs=[f(v) for v in vols]; gr=[g(v) for v in vols[:4]]
for tag,(pb,ms) in {"traces":(1,float("inf")),"everything":(1,0.)}.items():
  tr.PROGRAMS_BETWEEN,tr.MAPS_SHARE=pb,ms
  for rnd in range(3):
    bad=err=0; s=time.time()
    with E(4) as ex:
      fs=[ex.submit(f,v) for v in vols]+[ex.submit(g,v) for v in vols[:4]]
      for k,(h,r) in enumerate(zip(fs,refs+gr)):
        try: bad+=not np.array_equal(h.result(),r)
        except Exception as e: err+=1; print("   ",k,type(e).__name__,str(e)[:200].replace("\n"," ")); 
    print(tag,"round",rnd,"different",bad,"raised",err,f"{time.time()-s:.0f}s",flush=True)
