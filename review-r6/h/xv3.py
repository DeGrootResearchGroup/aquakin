import sys,os,warnings,json
import numpy as np, jax.numpy as jnp, aquakin
from aquakin.plant import *
from aquakin.plant.bsm import build_bsm1
from aquakin.plant.dosing import *
OLD='pkg060' in aquakin.__file__
A=aquakin.load_model('asm1')
FEED=dict(SS=60.0,SNH=30.0,XS=200.0,XI=50.,SALK=7.0)
def cs(n,**k): 
    k.setdefault('volume',1000.);return CSTRUnit(n,A,input_port_names=['in'],conditions={'T':293.15},**k)
def feed(p,to,Q=1000.,m=A,**k): p.add_influent('feed',InfluentSeries.constant(m,Q=Q,**(FEED|k)),to=to)
def P(n,tu='d'): return Plant(n,time_unit=tu)
def mbr(): p=P('mbr');p.add_unit(MBRUnit('mbr',A,volume=1000.,membrane_area=500.,waste_flow=50.,conditions={'T':293.15},aeration=Aeration(kla=240.)));feed(p,'mbr.feed');return p,['mbr.permeate'],1.
def mbrp(): p=P('mbrp');p.add_unit(MBRUnit('mbr',A,volume=1000.,membrane_area=500.,waste_flow=50.,conditions={'T':293.15},particulate_species=['XI','XS','XB_H','XB_A','XP','XND'],aeration=Aeration(kla=240.)));feed(p,'mbr.feed');return p,['mbr.permeate'],1.
def hourly(): p=P('hourly','h');p.add_unit(cs('t',aeration=Aeration(do_setpoint=2.)));feed(p,'t.in',Q=80.,XB_H=200.);return p,['t.out'],24.
def ifas(): p=P('ifas');p.add_unit(IFASUnit('t',A,input_port_names=['in'],biofilm_thickness=5e-4,volume=1000.,specific_surface_area=500.,fill_fraction=.4,conditions={'T':293.15},aeration=Aeration(kla=240.)));feed(p,'t.in');return p,['t.out'],1.
def fan(): p=P('fan');[p.add_unit(cs(n)) for n in 'abc'];p.connect('a.out','b.in');p.connect('a.out','c.in');feed(p,'a.in');return p,['b.out','c.out'],1.
def twofeed(): p=P('twofeed');p.add_unit(cs('a'));feed(p,'a.in');p.add_influent('f2',InfluentSeries.constant(A,Q=500.,**FEED),to='a.in');return p,['a.out'],1.
def ideal(): p=P('ideal');p.add_unit(cs('a',aeration=Aeration(kla=240.)));p.add_unit(IdealClarifier('s',A,underflow_Q=300.) );p.connect('a.out','s.inlet');feed(p,'a.in');return p,['s.overflow','s.underflow'],1.
def bsm1(): 
    p=build_bsm1(A);return p,['effluent'],1.
def expr(): p=P('expr');p.add_unit(cs('a',aeration=Aeration(kla=240.)));p.add_influent('feed',InfluentExpression(A,'1000 + 200*sin(2*pi*t)',{k:str(v) for k,v in FEED.items()}),to='a.in');return p,['a.out'],1.
def adm(): 
    m=aquakin.load_model('adm1');p=P('adm');p.add_unit(ADM1DigesterUnit('digester',m,volume=3400.));p.add_influent('feed',InfluentSeries.constant(m,Q=170.),to='digester.inlet');return p,['digester.effluent'],1.
def dose(): p=P('dose');p.add_unit(cs('a',extra=None) if 0 else CSTRUnit('a',A,volume=1000.,input_port_names=['in','d'],conditions={'T':293.15}));p.add_unit(DosingUnit('dose',Reagent(A,A.concentrations({'SS':4e5},base='zeros') if 0 else jnp.zeros(A.n_species).at[A.species_index['SS']].set(4e5)),flow=2.));feed(p,'a.in');p.connect('dose.out','a.d');return p,['a.out'],1.
def run(p,ports,T):
    s=p.solve(t_span=(0.,T),rtol=1e-8);o={}
    for q in ports:
        x=p.stream(s,q);m=x.model;o[q]={'Q':float(x.Q[-1]),**{k:float(x.C_named(k)[-1]) for k in m.species}}
    return o
R={}
for f in (ideal,bsm1,adm,dose):
    n=f.__name__
    try:
        p,ports,T=f()
        if OLD: p.to_spec(f'specs/{n}.yaml'); json.dump([ports,T],open(f'specs/{n}.json','w'))
        R[n+'/script']=run(p,ports,T)
    except Exception as e: R[n+'/script']=f'{type(e).__name__}: {str(e)[:260]}'
    if os.path.exists(f'specs/{n}.json'):
        ports,T=json.load(open(f'specs/{n}.json'))
        try:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter('always');p=Plant.from_spec(f'specs/{n}.yaml')
            if w: print(n,'WARN',{str(x.message)[:200] for x in w})
            R[n+'/spec']=run(p,ports,T)
        except Exception as e: R[n+'/spec']=f'{type(e).__name__}: {str(e)[:260]}'
json.dump(R,open('xv3_%s.json'%('old' if OLD else 'new'),'w'))
