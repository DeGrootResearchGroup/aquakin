exec(open('a.py').read().split("for u in 'dh': T('load '")[0])
from aquakin.study import *; import os,shutil
from aquakin.plant import stream_chart
S='BOD5 = 0.65*[SS] + 0.65*[XS]'
def own(u):
    p=plant(u); e,sol,s=ev(p,channels=['COD','BOD',S],limits=(A.Limit('effluent','COD',500.,basis='load'),))
    return e.effluent,[(r.value,r.unit,r.passed) for r in e.compliance],p.check_units().ok if hasattr(p.check_units(),'ok') else ''
0 and T('own d',lambda:own('d'))
def sbr(u,**k):
    f={'d':1.,'h':1/24}[u]; p=A.Plant('s',time_unit=u); h=1/24/f
    ph=[ap.SBRPhase('fill',duration=2*h,feed=True,kla=100*f),ap.SBRPhase('react',duration=2*h,kla=100*f),ap.SBRPhase('settle',duration=SET*h,settle=True),ap.SBRPhase('decant',duration=1*h,decant=True)]
    sb=ap.SBRUnit('sbr',m,phases=ph,full_volume=1000.,feed_flow=3600*f,decant_flow=7200*f,feed='storage',storage_volume=2000.,settling=ap.LayeredSettling(area=250.,**k),conditions={'T':288.15})
    p.add_unit(sb); c=dict(feed); c['XB_H']=1500.; p.add_influent('feed',m.influent(c,Q=3600.),to='sbr.feed')
    H=(5+SET)*h; s=p.solve((0,H),t_eval=jnp.linspace(0,H,401)); e=s.stream('sbr.effluent'); q=np.asarray(e.Q); x=np.asarray(ap.derived_TSS(e.C,m)); t=np.asarray(s.t)
    return 'decant TSS mean',float((q*x)[320:].sum()/q[320:].sum()), 'msgs',str(p.check_units())[:300].replace('\n',' '),str(p.check())[:200]
for SET in (.25,.5):
    T(f'sbr d {SET}',lambda:sbr('d'));T('sbr h default',lambda:sbr('h'));T('sbr h 100/24',lambda:sbr('h',v_settle=100/24))
def ch(names):
    p=A.plant.bsm.build_bsm1(); 
    from aquakin.plant.bsm import bsm1_constant_influent
    p.add_influent('feed',m.influent(feed,Q=18446.)) if 0 else None
p=plant('d'); s=p.steady_state(); sol=A.PlantSolution(t=jnp.zeros(1),state=s.state[None],plant=p,params=p.default_parameters())
T('chart influent',lambda:stream_chart(sol,['influent','effluent'],'SNH').title); T('chart feed',lambda:stream_chart(sol,['feed','effluent'],'SNH').title)
