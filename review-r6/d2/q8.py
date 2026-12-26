import aquakin,os,shutil,jax.numpy as jnp,numpy as np,warnings,yaml
import aquakin.plant as ap
src=open('q1.py').read().split('def loads')[0].replace("aeration=aquakin.Aeration(kla=200.*f)","aeration=AER"); exec(src)
from aquakin.study import *
def sol(p):
    s=p.steady_state(); return aquakin.PlantSolution(t=jnp.zeros(1),state=s.state[None],plant=p,params=p.default_parameters()),s
def show(l,aer,settings=None):
    global AER; AER=aer
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try:
            p=plant('d'); so,s=sol(p); e=p.stream(so,'effluent'); ev=p.evaluate(so,settings=settings or aquakin.EvaluationSettings())
            c=p.check(); print(f'[{l}] conv',s.converged,'SNH %.3f'%float(e.C_named('SNH')[-1]),'DO %.3f'%float(e.C_named('SO')[-1]),{k:round(ev.energy.get(k,0),1) for k in('aeration','total')},'check ok:',getattr(c,'ok',None) , ev.cost and round(ev.cost.total_per_day,1))
        except Exception as ex: print(f'[{l}]',type(ex).__name__,str(ex)[:300])
    for x in w: print('    W',str(x.message)[:250])
A=aquakin.Aeration
show('ref 293.15',A(kla=200.,temperature_correction=True)); show('ref 20',A(kla=200.,temperature_correction=True,ref_T=20.)); show('ref 20 bsm2',A(kla=200.,temperature_correction=True,ref_T=20.,saturation_model='bsm2'))
show('DO ref20',A(do_setpoint=2.,temperature_correction=True,ref_T=20.))
show('alpha .6',A(kla=200.,alpha=.6)); show('alpha 60',A(kla=200.,alpha=60.)); show('beta 95',A(kla=200.,beta=95.))
AS=aquakin.AerationSystem; ES=aquakin.EvaluationSettings; CF=aquakin.CostFactors()
show('eff .6',A(kla=200.),ES(aeration_system=AS(depth=4.5,blower_efficiency=.6),cost_factors=CF)); show('eff 60',A(kla=200.),ES(aeration_system=AS(depth=4.5,blower_efficiency=60.),cost_factors=CF))
# through a study and a spec
AER=A(kla=200.); shutil.rmtree('pe',ignore_errors=True); os.makedirs('pe'); plant('d').to_spec('pe/flowsheet.yaml')
create_study('pe','sim',{'kind':'simulate','streams':['effluent']}); run_study('pe/studies/sim')
for e in (.6,60): 
    create_study('pe',f'e{int(e)}',{'kind':'evaluate','simulation':'sim','aeration_system':{'depth':4.5,'blower_efficiency':e},'costs':{'energy_price':.12}}); st=run_study(f'pe/studies/e{int(e)}'); r=study_results(f'pe/studies/e{int(e)}'); print('study eff',e,r['evaluation']['energy'],r['evaluation']['cost']['total_per_day'],r['evaluation']['notes'],r['warnings'],st.state)
sp=yaml.safe_load(open('pe/flowsheet.yaml')); k=[u for u in sp['units'].values() if u['kind']=='cstr'][0]; k['aeration']={'kla':200.,'temperature_correction':True,'ref_T':20.}
print({a:b for a,b in ap.check_spec(sp).items() if a in('ok','warnings','error','unit_issues')})
s=ap.StorageTank('st',m,volume=100.,output_flow=10.,initial_fraction=50.); print('storage V0',np.asarray(s.initial_state())[-1])
