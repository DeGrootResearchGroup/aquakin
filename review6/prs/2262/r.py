exec(open("2262/l.py").read().split("f=np.asarray(p.derivative")[0].replace("which=sys.argv[1]","which='a2o'").replace("int(sys.argv[2])","0"))
w=[n for n in names if "was" in n.lower() or "underflow" in n]; print(w); K=dict(fallback=False,check_washout=False); 
from aquakin.plant.steady_solve import *
n="clarifier.underflow_Q"; i=p.parameter_index(n); print(n,float(base[i])); Qr=float(base[p.parameter_index("underflow_split.ras")]); print(Qr)
def T(q,y): 
  s=p.solve((0.,3000.),t_eval=jnp.array([1500.,3000.]),y0=y,params=q,integrator=aquakin.IntegratorConfig(max_steps=100000)).state; return np.asarray(s)
pr=None
for W in (100.,200.,400.,600.,800.,1000.,1500.):
  q=base.at[i].set(Qr+W); t=time.time(); r=p.steady_state(params=q,y0=y0,**K); dt=time.time()-t; line=f"wastage {W:g}: conv {r.converged} its {r.iterations} res {r.residual:.1e} {dt:.1f}s"
  if "p2262" in aquakin.__file__:
    s=T(q,y0); d=lambda a,b:np.max(np.abs(a-b)/(np.abs(b)+1e-2)); line+=f" vs time {d(np.asarray(r.state),s[1]):.2g} settled {d(s[0],s[1]):.2g} XPAO,XAUT in time {[float(p.named_state(s[1])['aer3'][k]) for k in ('XPAO','XAUT','XH')]} found {[float(p.named_state(r.state)['aer3'][k]) for k in ('XPAO','XAUT','XH')]}"
  print(line,flush=True)
q=base.at[i].set(Qr+1000.); t=time.time(); r=p.steady_state(params=q,y0=y0); print("1000 with fallback",r.method,r.converged,round(time.time()-t,1))
r0=p.steady_state(params=base,y0=y0,**K).state; t=time.time(); r=p.steady_state(params=q,y0=y0,continuation_from=(base,r0)); print("1000 by continuation",r.method,r.converged,round(time.time()-t,1)) if 1 else 0
