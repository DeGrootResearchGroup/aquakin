import exactlin,counter
from common import *
from counter import report,F
from aquakin.plant import *
from aquakin.plant import Plant
import aquakin.plant as ap
sm=load_model_from_file('/tmp/claude-0/s/258095737608/scratchpad/pr/main/tests/fixtures/simple_model.yaml')
bad=0;N=0;er=[]; tot=0;worst=0
def params0(p): return p.default_parameters()
for mod,comp in((sm,{"A":1.}),(load_model("asm1"),dict(SI=30.,SS=69.5,XS=202.,SNH=31.,XB_H=28.,SALK=7.))):
  for q in(15.,20.):
    p=Plant("s",time_unit="d"); p.add_unit(StorageTank("tank",mod,volume=50.,output_flow=q)); p.add_influent("f",InfluentSeries.constant(mod,comp,Q=10.),to="tank.in")
    out={}
    for rt in np.logspace(-3,-9,9):
        N+=1; F.clear()
        try: s=np.asarray(p.solve((0.,8.),jnp.asarray([.04,1.,8.]),rtol=float(rt),integrator=IntegratorConfig(max_steps=3000)).state); jax.effects_barrier(); out[rt]=s; r="ok"
        except Exception as e: bad+=1; r=type(e).__name__; jax.effects_barrier()
        n=len(F); w=max([a for a,b in F],default=0); tot+=n; worst=max(worst,w)
        if n or r!="ok": print(f"  {mod.name} q={q:g} rtol={rt:.1e} {r} branch={n} worst stage err {w:.2g} tol, ratios {sorted(set(b for a,b in F))[:4]}",flush=True)
    ref=out[min(out)] if out else None
    print(f"  {mod.name} q={q:g} largest diff from finest, in rtol: ",{f"{k:.0e}":f"{np.max(np.abs(out[k]-ref)/np.maximum(np.abs(ref),1e-3*np.max(np.abs(ref))))/k:.2g}" for k in out},flush=True)
print(f"storage, rounding removed: fail {bad} of {N}, branch {tot}, worst {worst:.3g}")
