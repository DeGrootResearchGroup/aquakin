import aquakin, numpy as np, warnings, traceback, cust
from aquakin.plant.takacs import TakacsClarifier
from aquakin.plant.cstr import CSTRUnit, Aeration
from aquakin.plant.sbr import SBRUnit, SBRPhase
from aquakin.plant.settling import LayeredSettling
from aquakin.plant.influent import InfluentExpression
def T(f):
    print('=====',f.__name__,flush=True)
    try: f()
    except Exception: traceback.print_exc(limit=4)
def layered():
    m=aquakin.load_model('asm1')
    for clock,f in (('d',1.),('h',24.)):
      for lab,st in (('v_settle default',LayeredSettling(area=100.)),('100 m/d given on the clock',LayeredSettling(area=100.,v_settle=100./f))):
        ph=[SBRPhase('fill',.1*f,feed=True),SBRPhase('react',.07*f,kla=200./f),SBRPhase('settle',.02*f,settle=True),SBRPhase('decant',.06*f,decant=True)]
        p=aquakin.Plant('s',time_unit=clock); p.add_unit(SBRUnit('sbr',m,phases=ph,full_volume=1000.,feed_flow=3000./f,decant_flow=5000./f,settling=st,feed='batch',conditions={'T':293.15}))
        p.add_influent('feed',InfluentExpression(m,Q=f'{3000./f}*(1-step(mod(t,{0.25*f})-{0.1*f}))',time_unit=clock,composition={'SS':60.,'XS':100.,'SNH':30.,'XB_H':50.,'SALK':7.}),to='sbr.feed')
        s=p.solve((0.,.25*f),t_eval=np.array([0.,.1901,.2])*f); e=p.stream(s,'sbr.effluent'); print(clock,lab,'decant XB_H %.1f, bulk %.1f'%(float(e.C_named('XB_H')[-1]),float(s.C_named('sbr','XB_H')[-1])), 'warn/unit issues',len(p.check().unit_issues), 'written', p.units['sbr'].settling.v_settle)
    V=float(s.C_named('sbr','XB_H')[-1]); print('closed form top layer ratio, 550 m3: exp(-100*.02/(5.5/4)) =',np.exp(-100*.02/(5.5/4)))
def custom_takacs():
    # the kg model run as an ordinary g/m3 model with its own names
    import yaml; t=yaml.safe_load(open(cust.D/'kg.yaml')); t['model']['name']='own'
    for x in t['species']: x['units']=x['units'].replace('kg','g_',1); x['default_concentration']*=1000
    for k in('KS','KO'): t['parameters'][k]['value']*=1000; t['parameters'][k]['units']=t['parameters'][k]['units'].replace('kg','g_',1)
    t['parameters']['b']['value']=.1
    f=cust.D/'own.yaml'; f.write_text(yaml.safe_dump(t,sort_keys=False)); m=aquakin.load_model_from_file(str(f))
    from aquakin.plant.influent import InfluentSeries
    for lab,kw in (('factors left out',{}),('0.75 g TSS/g COD',{'tss_factors':{'XB':.75}})):
      for w in (300.,600.):
        p=aquakin.Plant('o',time_unit='d')
        p.add_unit(CSTRUnit('t',m,6000.,['in','ras'],conditions={'T':293.15},aeration=Aeration(kla=200.)))
        p.add_unit(TakacsClarifier('c',m,area=1500.,height=4.,underflow_Q=18446.+w,particulate_species=['XB'],**kw))
        from aquakin.plant import SetpointSplitter
        p.add_unit(SetpointSplitter(name='sp',model=m,output_port_flows={'ras':18446.},remainder_port='waste'))
        p.connect('t','c'); p.connect('c.underflow','sp'); p.connect('sp.ras','t.ras'); p.add_influent('feed',m.influent({'SS':350.,'XB':20.},Q=18446.,T=293.15),to='t.in')
        s=p.solve((0.,100.),t_eval=np.array([100.])); e=p.stream(s,'c.overflow'); print(lab,'waste',w,'effluent TSS (0.75*COD) %.1f'%(.75*float(e.C_named('XB')[-1])),'MLSS %.0f'%(.75*float(s.C_named('t','XB')[-1])),'issues',[i.detail[:80] for i in p.check().unit_issues])
for f in (layered,custom_takacs): T(f)
