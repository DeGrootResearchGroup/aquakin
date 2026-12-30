"""Items 3 and 4: rate laws at C=0 (and -0.0, negative, NaN): value, first, second derivatives, forward/reverse/vmap; a short solve from 0 with its gradient by the start and by k."""
import warnings; warnings.simplefilter('ignore'); import sys,tempfile,time,numpy as np,jax,jax.numpy as jnp,aquakin; TREE=aquakin.__file__.split('/')[-3]
from aquakin import SolverSettings
Y='''model: {name: t, version: "1.0", description: d, references: []}
clip_negative_states: true
positivity_limiter: {threshold: 1.0e-4}
species:
  - {name: A, description: a, units: g/m3, default_concentration: 0.0}
  - {name: B, description: b, units: g/m3, default_concentration: 0.0}
  - {name: X, description: x, units: g/m3, default_concentration: 2.0}
conditions: [{name: T, description: t, units: K, default: 293.15}]
reactions:
  - name: r
    description: r
    rate: "%s"
    parameters: {k: {value: 1.5, units: "s-1"}, K: {value: %s, units: "g/m3"}, n: {value: %s, units: "-"}}
    stoichiometry: {A: -1, B: 1}
  - name: f
    description: f
    rate: "s*[X]"
    parameters: {s: {value: 0.1, units: "s-1"}}
    stoichiometry: {A: 1, X: -1}
'''
L=[('k*[A]**0.5*[X]/(K+K+n)',1,1),('k*[A]**n/(K+[X])',1,.7),('k*[A]**n/(K+[X])',1,1),('k*[A]**n/(K+[X])',1,2),('k*[X]*[A]/(K+[A])*n',.5,1),('k*[X]*[A]/(K+[A])*n',0,1),('k*[X]*([A]/[X])/(K+[A]/[X])*n',.1,1),('k*[X]*([B]/[A])/(K+[B]/[A])*n',.1,1),('k*sqrt([A])*K*n+0*[X]',1,1),('k*[A]*max([A]-K,0)*n',0,1),('k*min([A],[B])*K*n',1,1),('k*log(1+[A])*K*n',1,1),('k*[A]*exp(-n*[A])/(K+[B])',1,1),('k*max([A],0)*K*n',1,1),('k*[A]**n*[B]**n*K',1,.5),('k*[A]*K/(K+[B])*n',0,1)]
def g(x): return np.array2string(np.asarray(x),precision=5,max_line_width=200).replace('\n','')
for e,K,n in L:
    f=tempfile.mktemp(suffix='.yaml'); open(f,'w').write(Y%(e,K,n))
    try: m=aquakin.load_model_from_file(f)
    except Exception as x: print(TREE,e,'LOAD',str(x)[:200]); continue
    p,c=m.default_parameters(),m.default_conditions().fields; r=lambda C:m.dCdt(C,p,c,0)[0]; out=[]
    for a,b in((0.,0.),(-0.,0.),(0.,.5),(1e-12,.5),(-1e-3,.5),(np.nan,.5)):
        x=jnp.array([a,b,2.]); G=jax.grad(r)(x); H=jax.hessian(r)(x); Q=np.asarray(jax.jacfwd(r)(x)); V=np.asarray(jax.vmap(jax.grad(r))(jnp.stack([x,x]))[1]); w=('' if np.allclose(G,Q,rtol=1e-10,equal_nan=True) else ' FWD '+g(Q))+('' if np.allclose(G,V,equal_nan=True) else ' VMAP '+g(V)); out.append(f'{a:g},{b:g}: {float(r(x)):.4g} g{g(G)} H{g(np.diag(H))}{w}')
    print(f'{TREE} {e} K={K} n={n}\n    '+'\n    '.join(out))
    R=aquakin.BatchReactor(m,m.default_conditions(),settings=SolverSettings(rtol=1e-7,atol=1e-10)); T=jnp.array([1.]); F=lambda a,q:R.solve(jnp.array([a,0.,2.]),params=q,t_span=(0.,1.),t_eval=T).C[-1,0]
    try:
        s=R.solve(jnp.array([0.,0.,2.]),params=p,t_span=(0.,1.),t_eval=T); d=[(float(F(h,p))-float(F(0.,p)))/h for h in(1e-4,1e-5)]; G=jax.grad(F,(0,1))(0.,p); print('    solve',g(s.C[-1]),'min',float(s.C.min()),'d/dA0',float(G[0]),'fd',d,'d/dp',g(G[1]),flush=True)
    except Exception as x: print('    SOLVE FAIL',type(x).__name__,str(x)[:150],flush=True)
