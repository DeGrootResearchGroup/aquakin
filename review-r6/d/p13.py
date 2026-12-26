import aquakin,warnings,numpy as np,jax.numpy as jnp,re
def T(name,f):
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always'); r=f()
        print(f'## {name}: {str(r)[:900]}', [str(x.category.__name__)+': '+str(x.message)[:200] for x in w if x.category is not ResourceWarning] or '',flush=True)
    except Exception as e: print(f'## {name}: EXC {type(e).__name__}: {str(e)[:450]}',flush=True)
import glob,os
for p in sorted(glob.glob('/home/user/aquakin/aquakin/models/parameter_sets/*/*.yaml')):
    n,s=p.split('/')[-2],p.split('/')[-1][:-5]
    def g():
        m=aquakin.load_model(n,parameter_set=s); ps=m.parameter_set; b=aquakin.load_model(n)
        return ps.temperature,ps.complete if hasattr(ps,'complete') else None,len(ps.values),len(b.parameters)
    T(n+'/'+s,g)
# "A value you set yourself on top of a set is read at the set's temperature"
m=aquakin.load_model('asm1',parameter_set='petersen_2002_zele'); print(re.search('muA.*',m.summary()).group(0))
b=aquakin.load_model('asm1',parameter_set='bsm'); print(re.search('muA.*',b.summary()).group(0)); print(re.search('muA.*',aquakin.load_model('asm1').summary()).group(0))
# evaluation: percentile semantic, digester etc. 
from aquakin.plant import *
import aquakin.plant as P
a=aquakin.load_model('asm1')
F={"SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17,"SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0}
from aquakin.plant.bsm import build_bsm1,bsm1_warm_start
p=build_bsm1(a,use_takacs=False); p.add_influent('feed',a.influent(F,Q=18446.))
T('ff+int',lambda:p.solve((0,.01),y0=bsm1_warm_start(p),forward_fast=True,integrator=aquakin.IntegratorConfig(order=5)))
T('ff+ev',lambda:p.solve((0,.01),y0=bsm1_warm_start(p),forward_fast=True,events=[aquakin.Event(at_times=[.005],apply=lambda t,y,q:y)]))
T('range warn',lambda:(lambda t:(t.add_influent('feed',P.InfluentSeries(t=jnp.array([0.,1.]),Q=jnp.array([1.,2.])*1e4,C=jnp.stack([a.concentrations(F,base='zero')]*2),model=a)),t.solve((0.,2.)))[1].t)(build_bsm1(a,use_takacs=False)))
T('sum check',lambda:p.check_units().summary()); T('dup units Uncolored',lambda:p.colored_jacobian_decision())
s=p.run_to_steady_state(); T('ss default',lambda:(s.converged,s.time,s.residual))
T('time_unit h',lambda:(lambda q:(q.t,q.time_unit))(p.solve((0.,24.),t_eval=jnp.array([24.]),y0=s.state,time_unit='h')))
T('SRT',lambda:p.sludge_age(s.solution).summary())
T('size',lambda:P.size_activated_sludge(SRT=10.0, Q=18446.0, HRT_h=8.0, n_tanks=5, ras_ratio=1.0))
T('settemp',lambda:p.set_temperature(10.).units['tank1'].conditions)
T('digester N2 sed',lambda:0)
