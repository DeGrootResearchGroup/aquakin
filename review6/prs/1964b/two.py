"""Two silent stale numbers after compile(): 1. a plain class with a private value worked out in __init__; 2. a set changed in place. RIGHT: gain 0.8 after the edit."""
import warnings, sys
import aquakin, jax.numpy as jnp, numpy as np
from aquakin.plant import *
from aquakin.plant.units import StatelessUnit
A=aquakin.load_model('asm1'); print(aquakin.__file__)
class Priv(StatelessUnit):
    input_ports=property(lambda s:['in']); output_ports=property(lambda s:['out'])
    def __init__(s,k): s.name='u'; s.model=A; s.k=k; s._p=k
    def gain(s): return s._p
    def compute_outputs(s,t,state,inputs,params,signals=None): i=inputs['in']; return {'out':i.with_C(i.C*s.gain())}
    def flow_outputs(s,q,params,ctx=None): return {'out':q['in']}
class Set(Priv):
    def __init__(s,k): s.name='u'; s.model=A; s.k=k
    def gain(s): return sum(s.k)
def plant(u):
    p=Plant('w',time_unit='d'); p.add_unit(CSTRUnit('a',A,volume=600.,input_port_names=['in'],conditions={'T':293.15})); p.add_unit(u); p.add_unit(CSTRUnit('b',A,volume=600.,input_port_names=['in'],conditions={'T':293.15}))
    p.connect('a','u'); p.connect('u','b'); p.add_influent('feed',A.influent(dict(SI=30.),Q=1000.),to='a.in'); return p
iSI=A.species_index['SI']
def ratio(c):
    s=c.solve((0.,30.),t_eval=jnp.array([0.,30.])).state[-1]; n=A.n_species; return float(s[n+iSI]/s[iSI])
for nm,u,edit in (('private value',Priv(.5),lambda u:setattr(u,'k',.8)),('set in place',Set({.5}),lambda u:u.k.add(.3))):
    p=plant(u); print(nm,'before',round(ratio(p.compile()) if hasattr(p,'compile') else ratio(p),6)); edit(u)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always'); c=p.compile() if hasattr(p,'compile') else p; print('  after edit',round(ratio(c),6),'RIGHT 0.8; warnings:',[str(x.message)[:120] for x in w])
