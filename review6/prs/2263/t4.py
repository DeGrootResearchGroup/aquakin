# threads: plants built and solved in 4 threads, released at every program (and everything cleared at every program)
exec(open("2263/a.py").read().split("n0=[0,0]")[0])
from concurrent.futures import ThreadPoolExecutor as E; import threading,traceback
T=jnp.array([.5,1.]); vols=[100.+k for k in range(12)]; tr.PROGRAMS_BETWEEN=float("inf"); tr.MAPS_SHARE=float("inf")
f=lambda v:np.asarray(mk(v).solve((0.,1.),t_eval=T).state)
def g(v): p=mk(v); q=p.default_parameters(); return np.asarray(jax.grad(lambda z:p.solve((0.,1.),t_eval=T,params=z).state[-1].sum())(q))

mode=sys.argv[1]; tr.PROGRAMS_BETWEEN=1 if mode=="release" else float("inf"); seen={}
s=time.time(); n=0
while time.time()-s<float(sys.argv[2]):
  with E(4) as ex:
    fs=[ex.submit(f,100.+k) for k in range(12)]+[ex.submit(g,100.+k) for k in range(4)]; n+=16
    for h in fs:
      try: h.result()
      except Exception as e: k=type(e).__name__+": "+str(e)[:80]; seen[k]=seen.get(k,0)+1; (print("".join(traceback.format_exception(e)[-7:]),flush=True) if seen[k]<=2 else None)
  print(mode,"solves",n,"raised",seen,f"{time.time()-s:.0f}s",flush=True)
  if mode!="release": jax.clear_caches()
