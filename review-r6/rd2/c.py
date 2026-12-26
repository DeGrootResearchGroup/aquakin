exec(open('a.py').read().split("for u in 'dh': T('load '")[0])
from aquakin.study import *; import os,shutil
from aquakin.plant import stream_chart
S='BOD5 = 0.65*[SS] + 0.65*[XS]'
def own(u):
    p=plant(u); e,sol,s=ev(p,channels=['COD','BOD',S],limits=(A.Limit('effluent','COD',500.,basis='load'),))
    return e.effluent,[(r.value,r.unit,r.passed) for r in e.compliance],p.check_units().ok if hasattr(p.check_units(),'ok') else ''
T('own d',lambda:own('d'))
def sbr(u,**k):
    f={'d':1.,'h':1/24}[u]; p=A.Plant('s',time_unit=u); h=1/24/f
    ph=[ap.SBRPhase('fill',duration=2*h,feed=True,kla=100*f),ap.SBRPhase('react',duration=2*h,kla=100*f),ap.SBRPhase('settle',duration=1*h,settle=True),ap.SBRPhase('decant',duration=1*h,decant=True)]
    sb=ap.SBRUnit('sbr',m,phases=ph,full_volume=1000.,feed_flow=3600*f,decant_flow=7200*f,feed='storage',settling=ap.LayeredSettling(area=250.,**k),conditions={'T':288.15})
    p.add_unit(sb); c=dict(feed); c['XB_H']=1500.; p.add_influent('feed',m.influent(c,Q=3600.),to='sbr.feed')
    s=p.solve((0,6*h),t_eval=jnp.linspace(0,6*h,121)); e=s.stream('sbr.effluent'); q=np.asarray(e.Q); x=np.asarray(ap.derived_TSS(e.C,m)); t=np.asarray(s.t)
    return 'decant TSS mean',float((q*x)[101:].sum()/q[101:].sum()), 'msgs',str(p.check_units())[:300].replace('\n',' '),str(p.check())[:200]
T('sbr d',lambda:sbr('d'));T('sbr h default',lambda:sbr('h'));T('sbr h 100/24',lambda:sbr('h',v_settle=100/24))
def ch(names):
    p=A.plant.bsm.build_bsm1(); 
    from aquakin.plant.bsm import bsm1_constant_influent
    p.add_influent('feed',m.influent(feed,Q=18446.)) if 0 else None
p=plant('d'); s=p.steady_state(); sol=A.PlantSolution(t=jnp.zeros(1),state=s.state[None],plant=p,params=p.default_parameters())
T('chart influent',lambda:stream_chart(sol,['influent','effluent'],'SNH').title); T('chart feed',lambda:stream_chart(sol,['feed','effluent'],'SNH').title)
shutil.rmtree('ph',ignore_errors=True)
for u in 'dh':
    os.makedirs(f'ph/{u}'); plant(u).to_spec(f'ph/{u}/flowsheet.yaml')
    lim=[{'stream':'effluent','channel':'TSS','max':20.,'basis':'load'}]
    def st(n,c):
        create_study(f'ph/{u}',n,c); r=run_study(f'ph/{u}/studies/{n}'); return study_results(f'ph/{u}/studies/{n}')
    def ex():
        st('sim',{'kind':'simulate','streams':['effluent']}); st('ev',{'kind':'evaluate','simulation':'sim','limits':lim}); return open(f'ph/{u}/studies/ev/results/compliance.csv').read()
    T('study '+u,ex)
    def sc():
        return str(st('sc',{'kind':'scenarios','base':'sim','scenarios':{'more_air':{'t.volume':2500.}},'evaluate':{'limits':lim}}))[:900]
    T('scen '+u,sc)
