import aquakin, numpy as np, warnings
from aquakin.plant.sbr import SBRUnit, SBRPhase
from aquakin.plant.settling import LayeredSettling, InterfaceSettling
warnings.simplefilter('always')
m=aquakin.load_model('asm1')
def run(clock,settling,lab):
    f={'d':1.,'h':24.}[clock]
    ph=[SBRPhase('fill',0.1*f,feed=True),SBRPhase('react',0.05*f,kla=200./f),SBRPhase('settle',0.04*f,settle=True),SBRPhase('decant',0.06*f,decant=True)]
    p=aquakin.Plant('s',time_unit=clock)
    p.add_unit(SBRUnit('sbr',m,phases=ph,full_volume=1000.,feed_flow=3000./f,decant_flow=5000./f,settling=settling,feed='batch',conditions={'T':293.15}))
    from aquakin.plant.influent import InfluentExpression; p.add_influent('feed',InfluentExpression(m,Q=f'{3000./f}*(1-step(mod(t,{0.25*f})-{0.1*f}))',time_unit=clock,composition={'SS':60.,'XS':100.,'SNH':30.,'XB_H':50.,'SALK':7.}),to='sbr.feed') 
    t=np.array([0.,0.19,0.2])*f
    s=p.solve((0.,0.25*f),t_eval=t); n=[x for x in p.state_names()] if callable(getattr(p,'state_names',None)) else None
    e=p.stream(s,'sbr.effluent'); X=float(e.C_named('XB_H')[-1]); B=float(s.C_named('sbr','XB_H')[-1])
    print(lab,clock,'decant XB_H %.1f of bulk %.1f -> clarity %.3f'%(X,B,X/B),[i.detail[:120] for i in p.check().unit_issues],p.units['sbr'].settling.v_settle)
for mk,lab in ((lambda f:LayeredSettling(area=250.),'layered, v_settle default'),(lambda f:LayeredSettling(area=250.,v_settle=100./f),'layered, v_settle 100 m/d given'),(lambda f:LayeredSettling(),'layered, all defaults (area 1 m2)')):
    for c,f in (('d',1.),('h',24.)):
        try: run(c,mk(f),lab)
        except Exception as x: print(lab,c,type(x).__name__,str(x)[:300])
