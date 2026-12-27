"""Units of my own, records, control loops, edits, jit/vmap, deepcopy: does the wiring trace fail, warn, or give a stale or too small pattern?"""
from plants import *
warnings.simplefilter("always")
import copy,traceback
from aquakin.plant.units import *
A=aquakin.load_model('asm1'); IC=IntegratorConfig(colored_jacobian=True); te=jnp.array([0.,.5]); feed=lambda Q=1000.:A.influent(F,Q=Q)
def chk(p,t=.3,y0=None):
    """entries of the dense jacobian (3 random states) missing from the pattern used"""
    q=p.default_parameters(); y0=np.asarray(p.initial_state()); P=p._colored._structural_plant_pattern(); g=np.random.default_rng(0); n=0
    for _ in range(3):
        y=jnp.asarray(np.maximum(abs(y0),.1)*10**g.uniform(-1,1,y0.size)); J=np.asarray(jax.jacfwd(lambda y:p.derivative(y,t=t,params=q))(y)); n+=int(((J!=0)&~P).sum())
    return f'missing {n} nnz {int(P.sum())}/{P.size}'
def two(extra=None,q2=600.):
    p=Plant('w',time_unit='d'); [p.add_unit(tank(n,A,ports=('in','rec') if n=='a' else ('in',),aer=Aeration(kla=100.))) for n in 'ab']
    p.add_unit(RatioSplitter('s',A,{'out':.6,'back':.4})); p.connect('b','s'); p.connect('s.back','a.rec'); p.add_influent('feed',feed(),to='a.in')
    if extra is None: p.connect('a','b')
    else: p.add_unit(extra); p.connect('a',extra.name); p.connect(extra.name,'b')
    return p
def sol(p,**k):
    s=p.solve((0.,.5),t_eval=te,rtol=1e-6,atol=1e-4,integrator=IC,**k); return np.asarray(s.state[-1])
def gr(p,**k):
    q=p.default_parameters(); y=p.initial_state(); return np.asarray(jax.grad(lambda z:jnp.sum(p.solve((0.,.5),t_eval=te,params=z,rtol=1e-6,atol=1e-4,integrator=IC,**k).state[-1]/(1+abs(y))))(q))
def go(n,f):
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter('always')
        s=time.perf_counter()
        try: r=f()
        except Exception as e: r=f'{type(e).__name__}: {str(e)[:260]}'
    if isinstance(r,np.ndarray): r=f'sum {r.sum():.12g} max {abs(r).max():.12g} fin {np.isfinite(r).all()}'
    print(TREE,n,'|',r,'|',sorted({f'{w.category.__name__}: {str(w.message)[:200]}' for w in W if 'x64' not in str(w.message)}),f'{time.perf_counter()-s:.0f}s',flush=True)
