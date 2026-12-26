import aquakin, jax.numpy as jnp, numpy as np, traceback, warnings
from aquakin.plant import *
import aquakin.plant as ap
m=aquakin.load_model('asm1')
def T(f):
    print('==',f.__name__)
    try: f()
    except Exception as e: print('  !!',type(e).__name__,str(e)[:600])
feed={"SI":30.,"SS":70.,"XI":50.,"XS":200.,"XB_H":30.,"SNH":30.,"SND":7.,"XND":10.,"SALK":7.}
def plant(unit):
    f=1. if unit=='d' else 1/24
    p=aquakin.Plant('w',time_unit=unit)
    p.add_unit(aquakin.CSTRUnit('aer',m,volume=3000.,input_port_names=['feed','ras'],conditions={'T':288.15},aeration=aquakin.Aeration(kla=200.*f)))
    p.add_unit(IdealClarifier('cl',m,underflow_Q=4100.*f))
    p.add_unit(ap.SetpointSplitter('sp',m,{'ras':4000.*f},remainder_port='was'))
    p.add_influent('feed',m.influent(feed,Q=4000.),to='aer.feed')
    p.connect('aer','cl');p.connect('cl.underflow','sp');p.connect('sp.ras','aer.ras')
    p.register_stream('effluent','cl.overflow');p.register_stream('wastage','sp.was');p.register_stream('ras','sp.ras')
    return p
def loads():
    for u in 'dh':
        p=plant(u); s=p.steady_state()
        sol=aquakin.PlantSolution(t=jnp.zeros(1),state=s.state[None,:],plant=p,params=p.default_parameters())
        ev=p.evaluate(sol,settings=aquakin.EvaluationSettings(indices=True,grid_factor=.1,cost_factors=aquakin.CostFactors(),limits=(aquakin.Limit('effluent','TSS',30.,basis='load'),)))
        r=ev.compliance[0]; print(u,'load',r.value,r.unit,r.passed,'| eff',{k:v for k,v in ev.effluent['TSS'].items()},'E',ev.energy,ev.sludge,ev.indices,ev.cost and ev.cost.total_per_day,ev.notes)
def uv():
    for kw in ({},dict(uvt=55.),dict(uvt=55.,uvt_ref=65.),dict(uvt_ref=65.)):
        u=ap.UVUnit('uv',m,volume=1.,intensity=10.,d10=10.,**kw); print(kw,float(u.log_inactivation(18446.)))
    print(ap.catalog.check_unit('uv','uv',dict(model='asm1',volume=1.,intensity=10.,d10=10.,uvt=55.)) if hasattr(ap,'catalog') else '')
def layered():
    for u in 'dh':
        f=1. if u=='d' else 1/24
        p=aquakin.Plant('s',time_unit=u)
        cyc=[('fill',2,dict(feed=True)),('react',3,dict(kla=200*f)),('settle',.5,dict(settle=True)),('decant',.5,dict(decant=True))]
        sb=ap.SBRUnit('sbr',m,phases=[ap.SBRPhase(n,duration=h/24/f,**k) for n,h,k in cyc],full_volume=1000.,feed_flow=6000.*f,decant_flow=24000.*f,settling=ap.LayeredSettling(area=200.,**({} if u=='d' else dict(v_settle=100/24))),feed='batch',conditions={'T':288.15})
        print(u,sb.settling)
        p.add_unit(sb)
        c=dict(feed); 
        p.add_influent('feed',ap.InfluentExpression(m,Q=f'6000*(1-step(t-{2/24}))',composition=c),to='sbr.feed')
        s=p.solve(t_span=(0,6/24/f),t_eval=jnp.linspace(0,6/24/f,61))
        e=s.stream('sbr.effluent'); from aquakin.plant import derived_TSS
        i=-2; print('  decant TSS',np.asarray(derived_TSS(e.C,m))[[50,54,56,58,59]],'Q',np.asarray(e.Q)[[50,56,58]], 'settle state',p.state_names()['sbr'][-6:],np.asarray(s.state)[55,-5:])
        print('  check',p.check_units().summary()[:600])
def note():
    print(aquakin.carbon_footprint(1000.,n2o_emission=1.,gwp_n2o=298.,gwp_ch4=25.))
for f in (layered,): T(f)
