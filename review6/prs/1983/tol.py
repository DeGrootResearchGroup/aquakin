"""Where the rtol-1e-10 regression starts: S of a tank, residence time tau (s), decay k (1/s), seconds and days clock. RIGHT: closed form."""
from common import *
import fast
from fast2d import mk
from fast import tank
for u in("d",):
  for tau in(.007,1.,60.,3600.):
    for k in(1000.,10.,.1):
        d=1. if u=="s" else 86400.; fast.QU=1./d
        m=mk(k*d,u); P,y,_=tank(m,u,[1.,0.],tau,[1.,0.]); p=P.default_parameters(); nm=[n for n in P.parameter_names() if n.endswith("r1.k")]
        T=60./d*(1 if tau<100 else 60); D=1/tau; L=D+k; dA=-D/L**2
        for rt in(1e-6,1e-8,1e-9,1e-10):
            t0=time.time(); STEPS.clear()
            try: _,_,s=P.solve_sensitivity(p,nm,t_span=(0.,T),t_eval=jnp.asarray([T]),y0=y,settings=PS(rtol=rt,atol=rt*1e-3,max_steps=200000))[:3]; jax.effects_barrier(); r=f"{STEPS[0]} S rel err {abs(float(s[-1,0,0])*d/dA-1):.1e}"
            except Exception as e: r=type(e).__name__
            print(f"tau={tau:g}s k={k:g}/s {u} rtol={rt:g}: {r}  {time.time()-t0:.1f}s",flush=True)
from mix import fbrecycle
P,y=fbrecycle("d",True); p=P.default_parameters()
for lab,kw in {"atol0":dict(atol=0.),"atol1e-12":dict(atol=1e-12)}.items():
    run("recycle S "+lab,lambda:P.solve_sensitivity(p,P.parameter_names()[:2],t_span=(0.,1.),t_eval=jnp.asarray([1.]),y0=y,settings=PS(**kw))[2],rep=False)
