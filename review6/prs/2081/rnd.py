"""200 random smooth constrained problems (sums of exponentials, powers, quadratics), and each in other units. One JSON line; compared afterwards. Constants are passed as arrays so few compiles."""
import warnings; warnings.simplefilter("ignore")
import os,json,time,numpy as np,jax,jax.numpy as jnp,aquakin
from aquakin import optimize_design as OD
from aquakin.integrate.design import Constraint as K
T=os.environ["TREE"]; rng=np.random.default_rng(11); out=open(f"rnd_{T}.jsonl","w")
for i in range(200):
    d=int(rng.integers(1,4)); kind=i%4; A=rng.normal(size=(d,d)); H=A@A.T+.2*np.eye(d); c=rng.uniform(.1,.9,d); w=rng.uniform(.5,5,d); s=10**rng.uniform(-1,2); a=rng.uniform(1,6,d); lim=float(np.exp(-a@np.full(d,rng.uniform(.2,.7)))); off=rng.choice([0.,100.]); lo=10**rng.uniform(-2,2,d); hi=lo*rng.uniform(2,30,d); ns=int(rng.choice([1,8])); 
    def u(x): return (x-lo)/(hi-lo)
    def f0(x,kind=kind):
        z=u(x)
        if kind==0: return s*((z-c)@H@(z-c))+off
        if kind==1: return s*jnp.sum(w*(z+.05)**.6)+off
        if kind==2: return s*(jnp.sum(w*z)+.3*jnp.sum(jnp.exp(-w*z*2)))+off
        return s*jnp.sum(w*z**2+.02/(z+.02))+off
    g0=lambda x:jnp.exp(-a@u(x))
    for lab,so,sg,sx in (("own",1.,1.,np.ones(d)),("units",1e-6,1e6,10.**rng.integers(-4,5,d))):
        try: r=OD(lambda x:so*f0(x/sx),list(zip(lo*sx,hi*sx)),constraints=[K(lambda x:sg*g0(x/sx),upper=sg*lim)],n_starts=ns); res=dict(x=u(r.x/sx).tolist(),obj=float(f0(r.x/sx)),g=float(g0(r.x/sx))/lim,feas=r.feasible,ok=r.success)
        except Exception as e: res=dict(err=f"{type(e).__name__} {str(e)[:80]}")
        out.write(json.dumps(dict(i=i,lab=lab,kind=kind,s=s,off=off,ns=ns,**res))+"\n")
    if i%25==0: out.flush(); jax.clear_caches()
