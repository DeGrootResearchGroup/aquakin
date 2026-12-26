"""optimize_*: SLSQP evaluates a design whose samples are out of order, and the solve refuses it."""
from common import *
import re
src=open("sweep_disc.py").read()
src=src[src.index("def mk"):src.index("worst=0")]; exec(src)
kw=dict(observed_species=["A","B"],loss="nll",sigma=jnp.array([.01,.02]),free_ic=aquakin.FreeICConfig(["A"]),laplace=aquakin.LaplaceConfig(include_ic=True),optimizer=aquakin.OptimizerConfig(n_starts=1))
f1,f2=[aquakin.calibrate(r,jnp.asarray(C0),jnp.asarray(Y),jnp.asarray(t),["r.k"],**kw) for r in(r1,r2)]
for unit,f in (("min",60.),(None,1.)):
  for hi in (40.,50.,60.):
    ex=[aquakin.Experiment(jnp.asarray(c),jnp.asarray(tt/f),1.,time_unit=unit) for c,tt in((C0,np.array([1.,2,3])),(np.array([.5,.2]),np.array([8.,30.])))]
    try:
        o=aquakin.optimize_discrimination((r1,f1),(r2,f2),ex,design=aquakin.DesignConfig(time_bounds=(.1/f,hi/f),min_spacing=.5/f,initial_bounds={(1,"A"):(.1,3.)}))
        print(unit or "s",hi,"got a design",round(o.value,1),o.success)
    except Exception as e:
        print(unit or "s",hi,"got",type(e).__name__,re.findall(r"saveat[^\n]*",str(e))[:1],"| right: a design in the box with samples at least 0.5 s apart")
