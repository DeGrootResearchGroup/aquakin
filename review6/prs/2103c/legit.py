"""Plants that ran before: does any get refused at check, outputs_at, derivative? Templates, builders, every catalogue kind; two loads of one model, copies with other values/order of parameters/spelled units."""
import warnings; warnings.simplefilter('ignore')
import aquakin,sys,os,time,glob,yaml,dataclasses,jax.numpy as jnp,numpy as np
R=os.path.dirname(os.path.dirname(aquakin.__file__)); sys.path.insert(0,R); print(R)
from aquakin.plant import *; from aquakin.plant.wiring import wiring_errors
try: from aquakin.plant.wiring import connection_model_errors as cme
except ImportError: cme=lambda p:[]
from tests.one_unit_plants import catalogue_kinds,one_unit_plant
from aquakin.plant import IdentityTranslator
ID=dict(translator=IdentityTranslator(aquakin.load_model('asm1')))
def tr(n,p):
    try: e=wiring_errors(p)+cme(p); y=p.initial_state(); p.outputs_at(0.,y); p.solve((0.,.01),t_eval=jnp.array([.01])); print(n,'ok' if not e else ('ERR',e[:2]),flush=True)
    except Exception as x: print(n,type(x).__name__,str(x)[:260],flush=True)
for k in catalogue_kinds():
    for ck in ('d','h'):
        try: o=one_unit_plant(k,clock=ck).plant
        except Exception as x: print(k,'build',type(x).__name__,str(x)[:120]); continue
        try:
            e=wiring_errors(o)+cme(o); o.outputs_at(0.,o.initial_state()); 
            if e: print(k,ck,e)
        except Exception as x: print(k,ck,type(x).__name__,str(x)[:300],flush=True)
print('kinds done')
from aquakin.plant.bsm import *
import aquakin.plant.bsm as B
m=aquakin.load_model('asm1'); f=lambda mm,**k:mm.influent(dict(SI=30.,SS=69.5,XI=51.2,XS=202.32,XB_H=28.17,SNH=31.56,SND=6.95,XND=10.59,SALK=7.),Q=18446.,**k)
p=build_bsm1(m); p.add_influent('feed',f(m)); tr('bsm1',p)
m3=aquakin.load_model('asm1_ammonia_limitation'); p=build_bsm1(m); 
try: p.add_influent('feed',f(m3)); tr('feed of asm1_ammonia_limitation',p)
except Exception as x: print('feed asm1_ammonia',type(x).__name__,str(x)[:200])
su={k:v.replace('g_COD','gCOD').replace('g_N','gN') for k,v in m.species_units.items()}; ms=dataclasses.replace(m,species_units=su); p=build_bsm1(m); p.add_influent('feed',f(ms),**ID); tr('feed with units spelled another way',p)
p=build_bsm1(m); p.add_influent('feed',f(m)); 
for u in p.units.values():
    if hasattr(u,'model'): u.model=ms
tr('all units changed to a copy with units spelled another way',p)
from aquakin.plant.bsm.bsm2 import build_bsm2,bsm2_asm1_model
a=bsm2_asm1_model(); d=aquakin.load_model('adm1'); p=build_bsm2(asm1_model=a,adm1_model=d); p.add_influent('feed',f(a,T=288.15)); tr('bsm2',p)
t0=time.time(); n=200
try:
    from aquakin.plant.wiring import refuse_miswired
    for _ in range(n): refuse_miswired(p)
    print('refuse_miswired bsm2',(time.time()-t0)/n*1e3,'ms')
    p.influents
    q=build_bsm2(asm1_model=a,adm1_model=d); q.add_influent('feed',f(dataclasses.replace(a),T=288.15),**ID); t0=time.time(); [refuse_miswired(q) for _ in range(n)]; print('with another model object',(time.time()-t0)/n*1e3,'ms')
except ImportError: pass
for g in glob.glob(R+'/aquakin/projects/*/flowsheet.yaml')+glob.glob(R+'/tests/fixtures/**/flowsheet*.yaml',recursive=True):
    try: q=Plant.from_spec(g); tr(g.split('/aquakin/')[-1][-60:],q)
    except Exception as x: print(g[-50:],'open',type(x).__name__,str(x)[:150])
