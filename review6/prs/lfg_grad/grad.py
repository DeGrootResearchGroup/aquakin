"""Default reverse gradient of every state of the late unit (weighted sum) and of its trajectory routes, against the dense backward, differences, forward mode."""
from plants import *; import time
from aquakin import DifferentiationConfig as D
print(aquakin.__file__,flush=True); full="full" in sys.argv
for n in sys.argv[1].split(","):
    t0=time.time()
    try:
        p,w=P[n](); y0=p.initial_state(); v=p.default_parameters(); T=31.3; o,m=p._state_layout[w]; sc=1/(1+jnp.abs(p.solve((0,T),jnp.array([T]),params=v,rtol=1e-6).state[-1,o:o+m]))
        f=lambda q,r=1e-7,**k:(sc*p.solve((0,T),jnp.array([T]),params=q,rtol=r,**k).state[-1,o:o+m]).sum()
        with warnings.catch_warnings(record=True) as W:
            warnings.simplefilter("always"); g=np.asarray(jax.grad(f)(v)); 
        msg=[str(x.message)[:110] for x in W if "olor" in str(x.message)]; B=p._colored._adjoint_builder
        d=np.asarray(jax.grad(lambda q:f(q,integrator=IntegratorConfig(colored_jacobian=False)))(v)); e,ed=g*np.asarray(v),d*np.asarray(v); top=np.argsort(-np.abs(np.nan_to_num(ed)))[:2]; nm=p.parameter_names(); fd=[]
        for i in top[:1 if not full else 2]:
            h=1e-3; fd.append(float((f(v.at[i].multiply(1+h),1e-9)-f(v.at[i].multiply(1-h),1e-9))/2/h))
        print(f"{n:22s} coloured={p.colored_jacobian_decision()} {B and B[1:3]} | GOT {np.round(e[top],6)} dense {np.round(ed[top],6)} fd {np.round(fd,6)} {[nm[i] for i in top]} worst diff/max {np.nanmax(np.abs(e-ed))/np.nanmax(np.abs(ed)):.1e} nan {np.isnan(g).any()} {msg} {time.time()-t0:.0f}s",flush=True)
    except Exception as e: print(f"{n:22s} {type(e).__name__} {str(e)[:300]}".replace("\n"," "),flush=True)
