"""The test's closed form, value and gradient with relative noise as another machine's rounding would give; both versions."""
src=open("synth.py").read(); exec(src[:src.index("class Pr:")])
import jax,jax.numpy as jnp
from aquakin.integrate.experiment_design import _times_from_gaps,_gaps_from_times
def run(span,eps,bf,n,seed):
    gap=.01; rng=np.random.default_rng(seed)
    def cr(x):
        t=_times_from_gaps(x,span,gap); d=jnp.exp(-.3*t)-1/(1+.38*t)
        if not bf: return jnp.sum(d**2)/(2e-4)
        j1=-t*jnp.exp(-.3*t); j2=-t/(1+.38*t)**2; M=2e-4*jnp.eye(2)+2e-5*jnp.outer(j1,j1)+4.6e-5*jnp.outer(j2,j2); return d@jnp.linalg.solve(M,d)
    class P:
        g=staticmethod(jax.jit(jax.value_and_grad(cr))); v_=staticmethod(jax.jit(jax.vmap(cr)))
        def __call__(s,x): v,g=P.g(jnp.asarray(x)); return float(v)*(1+eps*rng.normal()),np.asarray(g)*(1+eps*rng.normal(size=2))
        def values(s,X): v=np.asarray(P.v_(X)); return v*(1+eps*rng.normal(size=v.shape))
    p=P(); out={"base":[],"new":[]}; L=NS(time_slices=((0,2),)); W=NS(span=span,gap=gap)
    for _ in range(n):
        if rng.random()<.5: a=span-gap-10**rng.uniform(-2,1)
        else: a=rng.uniform(0,span-1)
        u=_gaps_from_times(np.array([a,rng.uniform(a+gap,span)]),span,gap)
        for k,fn in (("base",BASE),("new",NEW)): LOG.clear(); x,r=fn(p,u,False,-1.,L,W,100,1e-6); out[k].append((float(P.g(jnp.asarray(x))[0]),bool(r.success),len(LOG)))
    NEWV=out["new"]; b=max(v for k in out for v,_,_ in out[k]); print('   new, short ones:',[(round(x[0],3),round(b,3),x[1],x[2]) for x in out['new'] if x[0]<b*(1-2e-3)]); return {k:(f"short {sum(x[0]<b*(1-2e-3) for x in v)}",f"failed {sum(not x[1] for x in v)}",f"max searches {max(x[2] for x in v)}") for k,v in out.items()}

for bf in (0,1):
    for eps in (1e-15,1e-8,1e-7):
        for seed in (1,2,3,4): print("BF" if bf else "HR",eps,seed,run(3000.,eps,bf,400,seed),flush=True)
