"""ASM1 written in kg/m3 (and kmol/m3): same physics as asm1, so every plant result must be asm1's /1000. The user scales every concentration they type; every default is left alone."""
import aquakin, yaml, numpy as np, warnings, traceback, cust
from pathlib import Path
import jax.numpy as jnp
from aquakin.plant.cstr import CSTRUnit, Aeration
from aquakin.plant.mbr import MBRUnit
from aquakin.plant.ifas import IFASUnit
from aquakin.plant.sbr import SBRUnit, SBRPhase
from aquakin.plant.settling import InterfaceSettling
from aquakin.plant.takacs import TakacsClarifier
from aquakin.plant.primary_clarifier import PrimaryClarifier
from aquakin.plant.clarifier import IdealClarifier
from aquakin.plant.separators import IdealThickener
from aquakin.plant.dosing import DosingUnit, Reagent
from aquakin.plant.performance import EvaluationSettings, evaluate_plant
t=yaml.safe_load((Path(aquakin.__file__).parent/'models/asm1.yaml').read_text()); t['model']['name']='asm1kg'
def U(u): return u.replace('g_','kg_',1) if u.startswith('g_') else u.replace('mol/','kmol/')
for s in t['species']: s['units']=U(s['units']); s['default_concentration']/=1000
for k,v in t['parameters'].items():
    if v['units'] in ('g_COD/m3','g_O2/m3','g_N/m3'): v['units']=U(v['units']); v['value']/=1000
    if k=='ka': v['value']*=1000; v['units']='m3/(kg_COD*d)'
    for z in ('bounds','prior','transform'): v.pop(z,None)
f=cust.D/'kgall.yaml'; f.write_text(yaml.safe_dump(t,sort_keys=False))
G=aquakin.load_model('asm1')
FEED={'SI':30.,'SS':69.5,'XI':51.2,'XS':202.32,'XB_H':28.17,'XB_A':1.,'SNH':31.56,'SND':6.95,'XND':10.59,'SALK':7.}
def run(kind,m,k):
    p=aquakin.Plant('p',time_unit='d'); C={'T':293.15}; dead='u'; out='u'
    if kind.startswith('cstr'):
        a={'cstr kla':Aeration(kla=100.,do_sat=8*k),'cstr kla default do_sat':Aeration(kla=100.),'cstr do_setpoint':Aeration(do_setpoint=2*k,do_sat=8*k)}[kind]
        p.add_unit(CSTRUnit('u',m,3000.,['in'],conditions=C,aeration=a)); port='u.in'
    elif kind=='mbr': p.add_unit(MBRUnit('u',m,3000.,waste_flow=100.,conditions=C,aeration=Aeration(kla=100.,do_sat=8*k))); port='u.feed'; out='u.permeate'
    elif kind=='ifas': p.add_unit(IFASUnit('u',m,3000.,['in'],specific_surface_area=500.,fill_fraction=.4,biofilm_thickness=5e-4,conditions=C,aeration=Aeration(kla=100.,do_sat=8*k))); port='u.in'
    elif kind=='ifas growing': p.add_unit(IFASUnit('u',m,3000.,['in'],specific_surface_area=500.,fill_fraction=.4,biofilm_thickness=5e-4,conditions=C,aeration=Aeration(kla=100.,do_sat=8*k),dynamic_thickness=True,biofilm_density=1e4*k,detachment_rate=1e2)); port='u.in'
    elif kind=='sbr': 
        ph=[SBRPhase('r',.1,kla=100.),SBRPhase('s',.1,settle=True),SBRPhase('d',.05,decant=True)]
        p.add_unit(SBRUnit('u',m,phases=ph,full_volume=3000.,feed_flow=None,decant_flow=5*2000.,settling=InterfaceSettling(400.,200.),conditions=C,feed='continuous',do_sat=8*k)); port='u.feed'; out='u.effluent'
    elif kind=='takacs': p.add_unit(TakacsClarifier('u',m,area=300.,height=4.,underflow_Q=700.,init_underflow_Q=700.)); port='u.inlet'; out='u.overflow'
    elif kind=='takacs one parameter changed':
        from aquakin.plant.takacs import _BSM1_TAKACS_DEFAULTS as D
        p.add_unit(TakacsClarifier('u',m,area=300.,height=4.,underflow_Q=700.,settling_params={**D,'v0':450.})); port='u.inlet'; out='u.overflow'
    elif kind=='primary': p.add_unit(PrimaryClarifier('u',m,900.)); port='u.inlet'; out='u.effluent'
    elif kind=='ideal': p.add_unit(IdealClarifier('u',m,underflow_Q=500.)); port='u.inlet'; out='u.overflow'
    elif kind=='thickener': p.add_unit(IdealThickener('u',m,5.)); port='u.inlet'; out='u.underflow'
    elif kind=='dosing setpoint':
        p.add_unit(DosingUnit('dose',Reagent.from_species(m,{'SS':4e5*k}),setpoint=1.*k,measured_species='SNO',sensor='u')); p.add_unit(CSTRUnit('u',m,3000.,['in'],conditions=C)); p.connect('dose','u'); port='dose.in'
    feed={s:v*k*(10 if kind in('takacs','takacs one parameter changed','thickener') and s[0]=='X' else 1) for s,v in FEED.items()}
    if kind=='dosing setpoint': feed.update(SNO=20*k,XB_H=1000*k)
    p.add_influent('feed',m.influent(feed,Q=2000.,T=293.15),to=port)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always'); s=p.solve((0.,2.),t_eval=np.linspace(0,2,9)); iss=[i.detail[:100] for i in p.check().unit_issues]
        e=p.stream(s,out)
        try: ev=evaluate_plant(p,s); ev={'eff':ev.effluent,'energy':ev.energy,'sludge':ev.sludge,'dosing':ev.dosing} 
        except Exception as x: ev=str(x)[:150]
    return np.asarray(e.C)/k,np.asarray(e.Q),iss+[str(x.message)[:120] for x in w],ev
if __name__=='__main__':
  K=aquakin.load_model_from_file(str(f)); print(K.species_units,flush=True)
  for kind in ('cstr kla','cstr kla default do_sat','cstr do_setpoint','mbr','ifas','ifas growing','sbr','takacs','takacs one parameter changed','primary','ideal','thickener','dosing setpoint'):
    try:
        a,b=run(kind,G,1.),run(kind,K,1e-3); d=np.abs(a[0]-b[0]).max(0); i=int(np.argmax(d/(1e-2+np.abs(a[0]).max(0))))
        print(f'{kind}: worst {G.species[i]} asm1 {a[0][-1,i]:.4g} kg-model {b[0][-1,i]:.4g} (x1000), Q {a[1][-1]:.5g}/{b[1][-1]:.5g}; messages on kg:',sorted(set(b[2])),'on g:',len(a[2]),flush=True)
        if str(a[3])!=str(b[3]): print('   eval g ',a[3],'\n   eval kg',b[3],flush=True)
    except Exception: print(kind); traceback.print_exc(limit=3)
