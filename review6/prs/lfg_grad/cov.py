"""The coloured backward Jacobian (with the time state) of each plant against the dense one, at random states before and after its late change."""
from plants import *; import time
from aquakin.integrate.colored_jacobian import materialize_colored_jacobian
from aquakin.integrate.seam import _autonomize
print(aquakin.__file__,flush=True)
for n in (sys.argv[1].split(",") if len(sys.argv)>1 and sys.argv[1]!="all" else [k for k in P if k!="bsm2"]):
    t0=time.time()
    try:
        p,w=P[n](); y0=p.initial_state(); v=p.default_parameters(); N=y0.size
        with warnings.catch_warnings(record=True) as W:
            warnings.simplefilter("always"); b=p._colored.adjoint_jacobian_builder(0.,1e-6,1e-6,y0); B=p._colored._adjoint_builder
        msg=[str(x.message)[:140] for x in W if "olor" in str(x.message)]; t1=time.time()-t0
        rhs,s=_autonomize(lambda t,y,q:p._rhs(t,y,q),y0,0.); f=lambda y:rhs(0.,y,v); D=jax.jit(jax.jacfwd(f)); worst=(0,None); miss=0
        if b is not None:
            C=jax.jit(lambda y:materialize_colored_jacobian(B[4],f,y)); pat=np.asarray(B[4].pattern)!=0; rng=np.random.default_rng(3); names=[f"{u}.{q}" for u,st in p.state_names().items() for q in st]+["t"]*30; base=np.maximum(np.abs(np.asarray(y0)),.1)
            for tt in (0.,12.,17.,25.,29.5,30.2,31.,33.,45.):
                for sp in (.3,1.5):
                    y=jnp.asarray(np.r_[base*10.**rng.uniform(-sp,sp,N),tt]); d,c=np.asarray(D(y)),np.asarray(C(y)); m=(d!=0)&~pat; miss=max(miss,int(m.sum())); r=np.abs(d-c)/np.maximum(np.abs(d).max(1,keepdims=True),1e-300); k=np.unravel_index(np.nanargmax(r),r.shape)
                    if r[k]>worst[0]: worst=(float(r[k]),f"d{names[k[0]]}/d{names[k[1]]} at t={tt}")
        print(f"{n:22s} n={N} {'DENSE FALLBACK' if b is None else f'colours {B[1]}'} missed {miss} worst error / row {worst[0]:.1e} {worst[1] if worst[0]>1e-9 else ''} build {t1:.0f}s {msg}",flush=True)
    except Exception as e: print(f"{n:22s} {type(e).__name__} {str(e)[:260]}".replace("\n"," "),flush=True)
