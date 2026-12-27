"""One plant: rhs, solve, steps, steady state, forward and reverse sensitivity, colours, times, memory -> npz and one JSON line."""
from plants import *
import json,resource
c=sys.argv[1]; R={}; J={'case':c,'tree':TREE}
def T(n,f):
    s=time.perf_counter()
    try: r=f()
    except Exception as e: J[n]='ERR '+type(e).__name__+' '+str(e)[:160]; return None
    J['t_'+n]=round(time.perf_counter()-s,2); return r
p,y0,_=make(c); q=p.default_parameters(); y0=p.initial_state() if y0 is None else jnp.asarray(y0); J['n']=int(y0.size); IC=IntegratorConfig(colored_jacobian=True); CK=dict(colored_jacobian=True); te=jnp.array([0.,.25,.5,1.])
span=(0.,1.); s=None
def sv(): return np.asarray(p.solve(span,t_eval=te,params=q,y0=y0,rtol=1e-6,atol=1e-4,integrator=IC).state)
R['solve']=T('first',sv); J['steps']=STEPS[-1:]; T('repeat',sv)
rf=p._colored._root_finder; J['colF']=rf and int(rf[1]); J['nnzF']=rf and rf[0] is not None and int(np.asarray(rf[0].pattern).sum())
w=int(np.argmax(np.asarray(R['solve'][-1] if R['solve'] is not None else y0))) ; names=[n for n in p.parameter_names()]
idx=[i for i in np.argsort(-np.abs(np.asarray(q)))[:0]]
def loss(z): return jnp.sum(p.solve(span,t_eval=te,params=z,y0=y0,rtol=1e-6,atol=1e-4,integrator=IC).state[-1]/(1.+jnp.abs(y0)))
g=jax.grad(loss)
if c in BIG: R['grad']=T('grad1',lambda:np.asarray(g(q)))
else: T('adj',lambda:p._colored.adjoint_jacobian_builder(0.,1e-6,1e-4,y0=y0))
if c in BIG: T('grad2',lambda:np.asarray(g(q)))
ab=p._colored._adjoint_builder; J['colA']=ab and [str(x)[:40] for x in ab if isinstance(x,(int,bool,np.integer))]
of=lambda sol:sol.state[-1]
if 1:
    i=[int(k) for k in np.flatnonzero(np.asarray(q))[[0,3,7]]]
    R['fwd']=T('fwd',lambda:np.asarray(p.dynamic_sensitivity(q,output_fn=lambda s:s.state[-1][jnp.asarray([0,J['n']//2,J['n']-1])],t_span=span,wrt=i,mode='forward',y0=y0)))
if '-noss' not in sys.argv:
    r=T('steady',lambda:p.steady_state(q,y0=y0,colored_jacobian=True) if hasattr(p,'steady_state') else None)
    if r is not None: R['ss']=np.asarray(r.state); J['ssok']=bool(getattr(r,'converged',False)); st=p._colored._steady_builder; J['colS']=st and int(st[1])
J['steps_all']=STEPS[:3]; J['rss']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024
np.savez(f'o_{c}_{TREE}',**{k:v for k,v in R.items() if v is not None}); print(json.dumps(J),flush=True)
