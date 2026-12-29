exec(open("2198/a.py").read().split('if __name__')[0])
import dataclasses,copy
import aquakin.plant.steady_solve as ss
show=[("dig","X_ac")]
# fallback forced: max_iter=1 never converges, so the forward run gives the answer
def fb(tag,p,**k):
  k={"max_iter":1,**k}; s=time.time()
  with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    try: r=p.steady_state(**k)
    except Exception as e: print(f"{tag:40s} RAISES {type(e).__name__} {str(e)[:200]}",flush=True); return
  st=np.asarray(r.state); print(f"{tag:40s} {r.method} {r.converged} res {r.residual:.3e} t {r.time:.6g} sum {st.sum():.12g} {time.time()-s:.1f}s",flush=True); return st
K=dict(fallback_kwargs={"max_time":300.})
p=dig(); fb("digester",p,**K); fb("again",p,**K)
def vol(p): p.units['dig'].volume=3000.
# copy and pickle, params gradient
import pickle
try: c=copy.deepcopy(p); vol(c); fb("deepcopy then volume",c,**K); fb("original",p,**K)
except Exception as e: print("deepcopy",type(e).__name__,str(e)[:150])
b=dig(); fb("bsm1-like check",b,**K)

# plants of one spec share programs
sp=dig().to_spec(); a=Plant.from_spec(sp); b=Plant.from_spec(sp); fb("spec A",a,**K); fb("spec B (shared)",b,**K); vol(b); fb("spec B volume 3000",b,**K); fb("spec A again",a,**K); c=Plant.from_spec(sp); fb("spec C",c,**K)
sp["units"]["dig"]["volume"]=3000.; fb("spec with volume 3000",Plant.from_spec(sp),**K)
