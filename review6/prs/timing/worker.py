import sys,time,warnings; warnings.simplefilter('ignore')
import aquakin,jax,jax.numpy as jnp,numpy as np
from aquakin.plant.bsm import build_bsm1,bsm1_warm_start
from aquakin.plant.influent import load_bsm1_influent
out=sys.stdout; print('at',aquakin.__file__,file=sys.stderr)
a=aquakin.load_model('asm1')
def mk(tak):
    p=build_bsm1(a,use_takacs=tak); p.add_influent('feed',load_bsm1_influent('dry',a)); return p,bsm1_warm_start(p,a),p.default_parameters()
B={k:mk(k) for k in (False,True)}
te=np.linspace(0,2,9)
def solve(tak,**k):
    p,y,v=B[tak]; return lambda: np.asarray(p.solve((0,2.),te,params=v,y0=y,**k).state)
def grad(tak):
    p,y,v=B[tak]; j=p._state_layout['tank5'][0]+a.species_index['SNH']
    g=jax.jit(jax.grad(lambda q:p.solve((0,2.),jnp.asarray([2.]),params=q,y0=y).state[-1,j])); return lambda: np.asarray(g(v))
def sens():
    p,y,v=B[False]; ks=[n for n in p.parameter_names() if 'muH' in n or 'muA' in n][:2]
    return lambda: np.asarray(p.solve_sensitivity(v,ks,t_span=(0.,1.),t_eval=te[:5],y0=y)[2])
C={'solve':solve(False),'solve_tak':solve(True),'forward_fast':solve(False,forward_fast=True),'sens':sens(),'grad':grad(False),'grad_tak':grad(True)}
print('ready',flush=True)
for line in sys.stdin:
    t=time.perf_counter()
    try: r=C[line.strip()](); s=repr(float(np.abs(r).sum()))
    except Exception as e: s=type(e).__name__+str(e)[:100].replace('\n',' ')
    print(time.perf_counter()-t,s,flush=True)
