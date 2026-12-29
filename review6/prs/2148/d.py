exec(open("2148/a.py").read().split("# fast reversible")[0])
import textwrap
from aquakin.plant import *
from aquakin.plant import Plant
src=open(sys.argv[3]+"/tests/integration/test_unsolved_stage.py").read(); MODEL=src.split('_MODEL = """')[1].split('"""')[0]
def mk(ks,r):
  f=D+f"/k{ks:e}_{r:g}.yaml"; open(f,"w").write(MODEL.format(ks=f"{ks:e}").replace("0.1*max",f"{r:.6f}*max")); return aquakin.load_model_from_file(f)
rg=np.random.default_rng(int(sys.argv[1])); cnt={}
for i in range(int(sys.argv[2])):
  ks=10**rg.uniform(-13,-4); r=round(10**rg.uniform(-2,0),4); V=rg.uniform(1.2,3); ts=50+(V-1)/r; T=ts+rg.uniform(10,60); kw={} if rg.random()<.5 else dict(rtol=1e-4,atol=1e-3); o=int(rg.choice([3,5]))
  A=r/2*(T-ts)**2; dV=-(T-ts); m=mk(ks,r); j=m.param_index["uptake.V"]; p=m.default_parameters().at[j].set(V)
  R=aquakin.BatchReactor(m,m.default_conditions(),settings=aquakin.SolverSettings(integrator=aquakin.IntegratorConfig(order=o),**kw))
  P=Plant("one",time_unit="d"); P.add_unit(CSTRUnit("tank",m,1.,["inlet"],conditions={"T":293.15})); P.add_influent("feed",InfluentSeries(t=jnp.array([0.,400.]),Q=jnp.full(2,1e-12),C=jnp.zeros((2,2)),model=m),to="tank.inlet"); pj=P.parameter_index("tank.uptake.V" if 0 else [n for n in P.parameter_names() if n.endswith("uptake.V")][0]); pp=P.default_parameters().at[pj].set(V); y0=jnp.zeros(2); te=jnp.array([T])
  def t(name,f,right):
    try: v=float(f()); e=abs(v/right-1); q="ok" if e<.02 else "WRONG"
    except Exception as x: v=0; q=type(x).__name__; e=np.nan
    cnt.setdefault((name,"def" if not kw else "loose"),[]).append(q); 
    if q!="ok": print(f"{i} {name} Ks {ks:.0e} r {r} V {V:.2f} T-ts {T-ts:.0f} order {o} {'def' if not kw else 'loose'}: {v:.4g} right {right:.4g} {q}",flush=True)
  t("reactor",lambda:R.solve(jnp.zeros(2),(0.,T),te,params=p).C[-1,0],A)
  t("reactor grad",lambda:jax.grad(lambda v:R.solve(jnp.zeros(2),(0.,T),te,params=p.at[j].set(v)).C[-1,0])(V),dV)
  t("plant",lambda:P.solve((0.,T),t_eval=te,y0=y0,params=pp,**kw).state[-1,0],A)
  t("plant fast",lambda:P.solve((0.,T),t_eval=te,y0=y0,params=pp,forward_fast=True,**kw).state[-1,0],A)
  from aquakin.plant.sensitivity import PlantSensitivitySettings as PS
  for c in ("staggered","simultaneous"):
    try: tol=dict(rtol=1e-4,atol=1e-3) if kw else {}; q=P.solve_sensitivity(pp,[pj],t_span=(0.,T),t_eval=te,y0=y0,settings=PS(corrector=c,**tol)); q=float(np.ravel(np.asarray(q[2])[-1])[0])
    except Exception as x: q=x
    def g(q=q):
      if isinstance(q,Exception): raise q
      return q
    if i==0 and isinstance(q,Exception): print(repr(q)[:300])
    t("sens "+c,g,dV)
  def rs(): return np.ravel(np.asarray(R.solve_sensitivity(jnp.zeros(2),(0.,T),te,params=p,sens_params=["uptake.V"])[1])[-1])[0]
  if i==0:
    try: rs()
    except Exception as x: print(repr(x)[:300])
  t("reactor sens",rs,dV)
from collections import Counter
for k,v in cnt.items(): print(k,dict(Counter(v)))
