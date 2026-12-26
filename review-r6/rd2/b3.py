import aquakin as A, os, shutil, numpy as np, jax.numpy as jnp, yaml, traceback, sys
from aquakin.study import *
R='/home/user/aquakin'
shutil.rmtree('pr3',ignore_errors=True); os.makedirs('pr3/models'); shutil.copy(R+'/examples/ozone_demand.yaml','pr3/models/')
def T(l,f):
    try: r=f()
    except Exception as e: r='!! '+type(e).__name__+': '+str(e)[:500]
    print(f'[{l}]',r,flush=True)
def go(name,cfg):
    create_study('pr3',name,cfg); st=run_study(f'pr3/studies/{name}'); d=f'pr3/studies/{name}/results/design.yaml'
    return (st.state, getattr(st,'error',None), open(d).read()[:900] if os.path.exists(d) else str(study_results(f'pr3/studies/{name}'))[:400])
rx=dict(model='models/ozone_demand.yaml',conditions={'T':293.15})

import aquakin.integrate.experiment_design as ed
ed._design_scale=lambda v0,*,logarithmic: max(abs(v0),1.0)

n=0
for lo,hi,t0,obs,free,ib,gap in [
 (1,1800,(5,900,8),['O3'],['fast.k1','slow.k2'],{'O3':[20,150]},5),
 (1,1800,(5,900,8),['O3','M'],['fast.k1','slow.k2'],{'O3':[20,150]},5),
 (1,1800,(5,900,8),['O3'],['fast.k1','slow.k2'],None,5),
 (1,86400,(600,7200,8),['O3'],['fast.k1','slow.k2'],{'O3':[20,150]},60),
 (0,7200,(60,600,6),['O3'],['fast.k1','slow.k2'],{'O3':[20,150]},10),
 (1,1800,(60,1700,12),['O3'],['fast.k1','slow.k2'],{'O3':[1,500]},5),
 ]:
    n+=1
    c=dict(kind='design',reactor=rx,experiments=[dict(initial={'O3':50.,'D':15.,'M':1000.},t_obs=[float(x) for x in np.linspace(*t0)])],observed=obs,free=free,sigma=1.,criterion='D',time_bounds=[lo,hi],min_spacing=gap)
    if ib: c['initial_bounds']=ib
    T(f'{n} {lo}-{hi} {obs} {gap}',lambda:str(go(f'x{n}',c))[:230])
