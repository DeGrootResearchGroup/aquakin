import warnings, traceback, time, numpy as np, jax.numpy as jnp, aquakin
from aquakin.plant.cstr import CSTRUnit, Aeration
from aquakin.plant.bsm.bsm1 import build_bsm1_closed_loop, bsm1_do_aeration
from aquakin.plant.takacs import TakacsClarifier
from aquakin.core.phases import particulate_species as ps
from aquakin.plant.interfaces import ASM1toADM1
from aquakin.plant.digester import ADM1DigesterUnit
from aquakin.plant.metrics import derived_TKN
from pathlib import Path
import yaml
def T(f):
    print('=====',f.__name__,flush=True); t=time.time()
    try: f()
    except Exception: traceback.print_exc(limit=3)
    print('  [%.0fs]'%(time.time()-t),flush=True)
def takacs():
    for n in('wats_sewer','adm1','asmn_n2o','asm1'):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always'); m=aquakin.load_model(n)
            c=TakacsClarifier('c',m,area=300.,height=4.,underflow_Q=100.,particulate_species=list(ps(m)))
        print(n,dict(zip(c.particulate_species,c._part_tss_factors)),[str(q.message)[:200] for q in w])
def loop():
    m=aquakin.load_model('asmn_n2o')
    feed={'SI':30.,'SS':69.5,'XI':51.2,'XS':202.32,'XB_H':28.17,'SNH':31.56,'SND':6.95,'XND':10.59,'SALK':7.}
    seed={'XB_H':2300.,'XB_AOB':110.,'XB_NOB':50.,'XI':1100.,'XP':450.,'XS':60.,'SI':30.,'SS':2.,'SO':1.,'SNO3':8.,'SNO2':.3,'SNH':2.,'SND':.7,'XND':4.,'SALK':4.}
    for lab,strip in(('no strip',None),('strip',{'SN2O':1.,'SNO':1.})):
      for kw in({},{'nitrate_species':'NOx'},{'nitrate_species':'SNO3'}):
        if strip and kw.get('nitrate_species')=='SNO3': continue
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            opt={} if strip is None else {'aeration':{'tank3':Aeration(kla=240.,stripped=strip),'tank4':Aeration(kla=240.,stripped=strip),'tank5':bsm1_do_aeration(stripped=strip)}}
            p=build_bsm1_closed_loop(m,**opt,**kw); p.add_influent('f',m.influent(feed,Q=18446.,T=293.15)); rep=p.check()
            y0=p.initial_state(overrides={f'tank{i}':m.concentrations(seed) for i in range(1,6)})
            s=p.solve((0.,100.),t_eval=np.array([80.,100.]),y0=y0)
        e=p.stream(s,p.effluent_endpoint); g=lambda k:round(float(e.C_named(k)[-1]),4)
        print(lab,kw,'ok' ,rep.ok if hasattr(rep,'ok') else str(rep)[:80],'Qa',[round(float(p.signals_at(t,y)['bsm1_Qa'])) for t,y in zip((80.,100.),s.state)],'tank2',{k:round(float(s.C_named('tank2',k)[-1]),4) for k in('SNO','SNO2','SNO3','SN2O')},'eff',{k:g(k) for k in('SNH','SNO3','SNO2','SNO','SN2O')},'warn',[str(q.message)[:100] for q in w],flush=True)
def dokg():
    t=yaml.safe_load((Path(aquakin.__file__).parent/'models/asm1.yaml').read_text()); t['model']['name']='asm1kg'
    U=lambda u:u.replace('g_','kg_',1) if u.startswith('g_') else u.replace('mol/','kmol/')
    for s in t['species']: s['units']=U(s['units']); s['default_concentration']/=1000
    for k,v in t['parameters'].items():
        if v['units'] in('g_COD/m3','g_O2/m3','g_N/m3'): v['units']=U(v['units']); v['value']/=1000
        if k=='ka': v['value']*=1000; v['units']='m3/(kg_COD*d)'
        for z in('bounds','prior','transform'): v.pop(z,None)
    Path('kg.yaml').write_text(yaml.safe_dump(t,sort_keys=False)); K=aquakin.load_model_from_file('kg.yaml')
    p=aquakin.Plant('p',time_unit='d'); p.add_unit(CSTRUnit('u',K,3000.,['in'],conditions={'T':293.15},aeration=Aeration(do_setpoint=.002,do_sat=.008)))
    p.add_influent('f',K.influent({k:v/1000 for k,v in dict(SI=30.,SS=69.5,XI=51.2,XS=202.32,XB_H=28.17,XB_A=1.,SNH=31.56,SND=6.95,XND=10.59,SALK=7.).items()},Q=2000.,T=293.15),to='u.in')
    te=np.array([0.,2.,5.,10.,20.,50.]); s=p.solve((0.,50.),t_eval=te); print('t',te,'DO mg/L',np.round(np.asarray(s.C_named('u','SO'))*1e3,2))
def dig():
    x=aquakin.load_model_from_file('ext.yaml'); adm=aquakin.load_model('adm1')
    for lab,b in(('XB_H',dict(XB_H=30000.)),('third XN2',dict(XB_H=20000.,XN2=10000.))):
        p=aquakin.Plant('d',time_unit='d'); p.add_unit(ADM1DigesterUnit('dig',adm,2000.))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            p.add_influent('f',x.influent(dict(XS=5000.,XI=10000.,XND=300.,SNH=50.,SALK=20.,**b),Q=100.,T=308.15),to='dig.inlet',translator=ASM1toADM1(x,adm))
            rep=p.check(); s=p.solve((0.,100.),t_eval=np.linspace(0,100,21)); mb=p.mass_balance(s)
        print(lab,'issues',[i.detail[:100] for i in rep.unit_issues],'warn',[str(q.message)[:120] for q in w]); print(str(mb)[:900])
for f in(takacs,dokg,dig,loop): T(f)
