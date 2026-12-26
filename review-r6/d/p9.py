# misc behavioural claims
import aquakin,numpy as np,jax,jax.numpy as jnp,re,warnings,inspect,os,tempfile
import aquakin.plant as P, aquakin.study as S
from aquakin.plant import bsm
def T(name,f):
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always'); r=f()
        print(f'## {name}: {str(r)[:900]}', [str(x.category.__name__)+': '+str(x.message)[:300] for x in w] or '',flush=True)
    except Exception as e: print(f'## {name}: EXC {type(e).__name__}: {str(e)[:450]}',flush=True)
m=aquakin.load_model('ozone_bromate')
r=aquakin.BatchReactor(m,m.default_conditions()); C0=m.default_concentrations(); t=jnp.linspace(30.,600.,12)
s=r.solve(C0,t_span=(0.,600.),t_eval=t); ob=jnp.stack([s.C_named('O3'),s.C_named('BrO3-')],1)
sg=.03*ob.max(0); rng=np.random.default_rng(0); ob=ob+sg*rng.standard_normal(ob.shape)
fp=["O3_Br_direct.k1","O3_decay_OH.k_dec"]
res=aquakin.calibrate(r,C0,ob,t,fp,observed_species=['O3','BrO3-'],loss='nll',sigma=sg)
T('params_named',lambda:(res.params_named,res.params_named_std))
T('band',lambda:res.predictive_band(r,C0,t,n_draw=10).median.shape)
T('draws',lambda:res.posterior_draws(m,n_draw=5,seed=0).shape)
T('priors',lambda:res.priors_applied)
r2=aquakin.calibrate(r,C0,ob,t,fp,observed_species=['O3','BrO3-'],loss='wmse',sigma=sg)
T('wmse ratio sqrt(N/2)=%.3f'%np.sqrt(12),lambda:[r2.params_named_std[k]/res.params_named_std[k] for k in fp])
T('grad shape',lambda:jax.grad(lambda p:r.solve(C0,t_span=(0.,600.),params=p).C_named('BrO3-')[-1])(m.default_parameters()).shape)
T('jacfwd raise',lambda:jax.jacfwd(lambda p:r.solve(C0,t_span=(0.,600.),params=p).C_named('BrO3-')[-1])(m.default_parameters()).shape)
T('asm1 free prior default',lambda: None)
T('aic mse',lambda:aquakin.aic(aquakin.calibrate(r,C0,ob,t,fp,observed_species=['O3','BrO3-'])))
T('sigma units',lambda:aquakin.Experiment(C0,t,sigma=20.0,observed_species=['O3'],sigma_units={'O3':'ug/L'}) and aquakin.fisher_information(r,aquakin.Experiment(C0,t,sigma=20.0,observed_species=['O3'],sigma_units={'O3':'ug/L'}),fp[1:]).std())
T('obs units mg/L',lambda:aquakin.calibrate(r,C0,ob,t,fp,observed_species=['O3','BrO3-'],observation_units={'O3':'mg/L'}))
# wrt_initial
a=aquakin.load_model('asm1')
F={"SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17,"SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0}
b=bsm.build_bsm1(a,use_takacs=False); b.add_influent('feed',a.influent(F,Q=18446.))
for nm in ('tank3.XBA','tank3.XB_A'):
    T('wrt_initial '+nm,lambda:b.solve_sensitivity(b.default_parameters(),['asm1.muA'],t_span=(0.,.01),t_eval=jnp.array([.01]),wrt_initial=[nm])[2].shape)
b2=bsm.build_bsm2(); 
from aquakin.plant.bsm import bsm2_constant_influent
b2.add_influent('feed',bsm2_constant_influent(b2.units['tank1'].model) if 'tank1' in b2.units else None)
T('bsm2 n',lambda:(b2.initial_state().shape,len(b2.parameter_names())))
T('HRT digester',lambda: 3400/ 178.)
T('n2o aeration',lambda:0)
