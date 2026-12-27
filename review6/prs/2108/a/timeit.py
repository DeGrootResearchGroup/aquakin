"""Time of a compiled gradient (jit(grad), best of 5, taken in turns in one process): no check (as base), the present forward check, the reverse check (and its second version). BSM1 or another plant."""
import vjp,sys; from fa import *
import importlib; from aquakin.integrate.colored_jacobian import materialize_colored_jacobian
SC=DA._EsdirkStages.stage_cotangents
def setmode(mode,CH=None):
    P.PatternedJacobian.checked=ORIG[0]; P.step_miss=ORIG[1]; DA._EsdirkStages.stage_cotangents=SC
    if mode.startswith('reverse'): vjp.patch(sysw=1e-5 if mode.endswith('2') else 0.)
c=sys.argv[1]; F={}
for mode in('none','forward','reverse','reverse 2'):
    setmode(mode); p,y0,_=make(c); q=p.default_parameters(); y=p.initial_state() if y0 is None else jnp.asarray(y0)
    b=p._colored.adjoint_jacobian_builder(0.,1e-6,1e-8,y0=y)
    if mode=='none': L=list(p._colored._adjoint_builder); rf=L[4]; L[0]=lambda f,yy,rf=rf:materialize_colored_jacobian(rf,f,yy); p._colored._adjoint_builder=tuple(L)
    g=jax.jit(jax.grad(lambda z,p=p,y=y:jnp.sum(p.solve((0.,.5),jnp.array([.5]),params=z,y0=y,rtol=1e-6,atol=1e-6,integrator=IntegratorConfig(colored_jacobian=True)).state[-1]/(1+jnp.abs(y)))))
    a=time.time(); v=np.asarray(g(q)); F[mode]=(g,q,v); print(TREE,c,mode,'first',round(time.time()-a,1),'s',flush=True)
B={m:[] for m in F}
for _ in range(7):
    for m,(g,q,v) in F.items(): a=time.perf_counter(); np.asarray(g(q)); B[m].append(time.perf_counter()-a)
r=min(B['none']); print(TREE,c,{m:f'{min(b):.3f} s (x{min(b)/r:.2f}, median {np.median(b):.3f})' for m,b in B.items()},'same gradient',{m:f"{np.max(abs(v-F['none'][2]))/np.max(abs(v)):.0e}" for m,(_,_,v) in F.items()},flush=True)
