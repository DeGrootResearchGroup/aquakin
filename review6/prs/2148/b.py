exec(open("2148/a.py").read().split("for kf in (1e4")[0])
import diffrax
from aquakin.integrate import _solver as sv
N=[0,0]
# count steps through a wrapped solve
import aquakin.integrate._solver as _s
old=diffrax.diffeqsolve
def wrap(*a,**k):
  r=old(*a,**k)
  try: jax.debug.callback(lambda x,y:N.__setitem__(slice(None),[int(np.max(x)),int(np.max(y))]),r.stats["num_accepted_steps"],r.stats["num_rejected_steps"])
  except Exception as e: pass
  return r
diffrax.diffeqsolve=wrap
r=np.random.default_rng(int(sys.argv[1])); bad=0
for i in range(int(sys.argv[2])):
  kf=10**r.uniform(9,15.5); rb=10**r.uniform(-3,3); T=10**r.uniform(0,3); o=int(r.choice([3,5])); m=mk(kf,kf*rb); kw={} if r.random()<.6 else dict(rtol=1e-4,atol=1e-3)
  R=aquakin.BatchReactor(m,m.default_conditions(),settings=aquakin.SolverSettings(integrator=aquakin.IntegratorConfig(order=o),**kw)); N[:]=[0,0]
  try: C=np.asarray(R.solve(m.default_concentrations(),(0.,T),np.array([T])).C); jax.effects_barrier(); e=f"err {abs(C[0,0]+C[0,1]-10*np.exp(-.1/(1+rb)*T))/10:.0e} steps {N[0]}+{N[1]}"
  except Exception as x: e=f"RAISES {type(x).__name__}"
  print(f"{i} kf {kf:.1e} kb {kf*rb:.1e} T {T:.0f} order {o} {'default' if not kw else 'loose'}: {e}",flush=True)
