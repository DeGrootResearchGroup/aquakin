import warnings, aquakin, numpy as np, cust, traceback
import jax.numpy as jnp
from aquakin.plant import *
from aquakin.plant.cstr import CSTRUnit, Aeration
warnings.simplefilter('always')
def T(f):
    print('=====',f.__name__,flush=True)
    try: f()
    except Exception: traceback.print_exc(limit=4)
def tkn():
    from aquakin.plant.metrics import derived_TKN,derived_BOD,derived_TSS
    from aquakin.plant.measures import measure_map
    for n in ('asm1','asm1x'):
        m=aquakin.load_model(n) if n=='asm1' else aquakin.load_model_from_file(str(cust.D/'asm1x.yaml')); C=m.default_concentrations()
        print(n,'TKN metrics',float(derived_TKN(C,m)),'TKN channel',float(np.asarray(C)@np.asarray(measure_map(m,['TKN']).W)[:,0]))
def iface():
    from aquakin.plant.interfaces import ASM1toADM1
    from aquakin.plant.digester import ADM1DigesterUnit
    x=aquakin.load_model_from_file(str(cust.D/'asm1x.yaml')); adm=aquakin.load_model('adm1')
    p=aquakin.Plant('d',time_unit='d') if hasattr(aquakin,'Plant') else Plant('d',time_unit='d')
    p.add_unit(CSTRUnit(name='hold',input_port_names=['in'],model=x,volume=10.,conditions={'T':293.15})); p.add_unit(ADM1DigesterUnit(name='dig',model=adm,volume=2000.))
    p.connect('hold','dig',translator=ASM1toADM1(x,adm))
    p.add_influent('hold' if False else 'feed',x.influent({'XS':20000.,'XI':10000.,'XB_H':20000.,'XB_X':20000.,'XND':500.,'SNH':50.,'SALK':20.},Q=100.,T=293.15),to='hold.in') 
    r=p.check(); print(r)
    s=p.solve((0.,100.),t_eval=np.linspace(0,100,11)); print(p.mass_balance(s).summary())
def do_kg():
    m=aquakin.load_model_from_file(str(cust.D/'kg.yaml'))
    for lab,kw in (('defaults for the gains',{}),('gain x1000',{'Kp':25000.})):
        p=aquakin.Plant('k',time_unit='d'); p.add_unit(CSTRUnit(name='t',input_port_names=['in'],model=m,volume=500.,conditions={'T':293.15},aeration=Aeration(do_setpoint=0.002,do_sat=0.008,**kw)))
        inf=m.influent({'SS':0.5,'XB':2.0},Q=2000.,T=293.15); p.add_influent('feed',inf,to='t.in')
        if not kw: print(p.check())
        s=p.solve((0.,1.),t_eval=np.linspace(0,1,9)); print(lab,'DO g/m3',np.round(1e3*np.asarray(s.C_named('t','SO')),3))
for f in (tkn,iface,do_kg): T(f)
def eqi():
    from aquakin.plant.bsm import build_bsm1, evaluate_bsm1
    from aquakin.plant.metrics import derived_TKN
    from aquakin.plant.measures import measure_map
    from aquakin.plant.performance import evaluate_plant
    m=aquakin.load_model_from_file(str(cust.D/'asm1x.yaml')); p=build_bsm1(m)
    p.add_influent('feed',m.influent({'SI':30.,'SS':69.5,'XI':51.2,'XS':202.32,'XB_H':28.17,'SNH':31.56,'SND':6.95,'XND':10.59,'SALK':7.,'XB_X':28.},Q=18446.,T=293.15))
    s=p.solve((0.,60.),t_eval=np.linspace(50,60,5)); e=p.stream(s,p.effluent_endpoint)
    print({k:round(float(s.C_named('tank5',k)[-1]),1) for k in('XB_H','XB_A','XB_X')})
    c=np.asarray(measure_map(m,['TKN']).W)[:,0]; a=float(derived_TKN(e.C,m)[-1]); b=float(np.asarray(e.C[-1])@c)
    ev=evaluate_bsm1(p,s); print('effluent TKN: evaluate_bsm1',ev.effluent.get('TKN'),'metric',a,'channel',b); print('EQI',ev.effluent_quality,'should be about',ev.effluent_quality+30*(b-a)*18446/1000)
    print([v for v in evaluate_plant(p,s).notes])
T(eqi)
