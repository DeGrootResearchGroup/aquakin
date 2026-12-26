import aquakin as A, os, shutil, numpy as np, jax.numpy as jnp, yaml, traceback, sys
from aquakin.study import *
R='/home/user/aquakin'
shutil.rmtree('pr',ignore_errors=True); os.makedirs('pr/models'); shutil.copy(R+'/examples/ozone_demand.yaml','pr/models/')
def T(l,f):
    try: r=f()
    except Exception as e: r='!! '+type(e).__name__+': '+str(e)[:500]
    print(f'[{l}]',r,flush=True)
def go(name,cfg):
    create_study('pr',name,cfg); st=run_study(f'pr/studies/{name}'); d=f'pr/studies/{name}/results/design.yaml'
    return (st.state, getattr(st,'error',None), open(d).read()[:900] if os.path.exists(d) else str(study_results(f'pr/studies/{name}'))[:400])
rx=dict(model='models/ozone_demand.yaml',conditions={'T':293.15})
doc=dict(kind='design',reactor=dict(rx,conditions={'T':293.15,'pH':7.5}),base_experiments=[dict(initial={'O3':1.,'D':12.,'M':800.},t_obs=[5,10,20,40])],experiments=[dict(initial={'O3':2.,'D':12.,'M':800.},t_obs=[5,10,20,40])],observed=['O3'],free=['fast.k1','slow.k2'],sigma=.02,time_unit='min',criterion='D',time_bounds=[1,60],min_spacing=2,initial_bounds={'O3':[.5,3.]})
T('doc as is',lambda:go('d0',doc))
T('doc w/o pH',lambda:go('d1',dict(doc,reactor=rx)))
wide=dict(kind='design',reactor=rx,experiments=[dict(initial={'O3':50.,'D':15.,'M':1000.},t_obs=[60,195,330,465,600])],observed=['O3'],free=['fast.k1','slow.k2'],sigma=1.,criterion='D',time_bounds=[1,3600],initial_bounds={'O3':[10,100]})
T('wide D',lambda:go('w1',wide)); 
T('wide D spacing',lambda:go('w2',dict(wide,min_spacing=5)))
T('wide D 8pts',lambda:go('w3',dict(wide,experiments=[dict(initial={'O3':50.,'D':15.,'M':1000.},t_obs=[float(x) for x in np.linspace(60,3600,8)])],min_spacing=5)))
T('wide A',lambda:go('w4',dict(wide,criterion='A')))
# paste
def paste():
    y=yaml.safe_load(open('pr/studies/d1/results/design.yaml')); ex=y['experiments']; print(ex)
    T('fisher',lambda:go('pf',dict(kind='fisher',reactor=rx,experiments=ex,observed=['O3'],free=['fast.k1','slow.k2'],sigma=.02,time_unit='min')))
    open('pr/run1.csv','w').write('t,O3\n'+''.join(f'{t},{v}\n' for t,v in zip(ex[0]['t_obs'],[.9,.7,.5,.3])))
    T('calibrate+data',lambda:go('pc',dict(kind='calibrate',reactor=rx,experiments=[dict(ex[0],data='run1.csv')],observed=['O3'],free=['slow.k2'],time_unit='min',estimate_sigma=True)))
T('paste',paste)
