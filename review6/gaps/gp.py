"""Small plants on A->B (first order k=2/d) with closed forms."""
import pathlib, aquakin, jax, jax.numpy as jnp, numpy as np
from aquakin.plant import *
Y="""model: {name: decay2, version: "1.0", description: t, references: []}
species:
  - {name: A, description: a, units: g_COD/m3, default_concentration: 0.0, composition: {COD: 1.0}}
  - {name: B, description: b, units: g_COD/m3, default_concentration: 0.0, composition: {COD: 1.0}}
conditions:
  - {name: T, description: t, units: K, default: 293.15}
reactions:
  - name: r1
    description: d
    rate: "k * [A]"
    parameters: {k: {value: 2.0, units: "d-1", bounds: [1.0e-3, 100.0]}}
    stoichiometry: {A: -1, B: 1}
"""
f=pathlib.Path(__file__).parent/'decay2.yaml'
if not f.exists(): f.write_text(Y)
m=aquakin.load_model_from_file(str(f))
VAR=InfluentExpression(m,Q="100+30*sin(2*pi*t)",composition={"A":"50+20*sin(2*pi*t)","B":1.0})
def tanks(inf=VAR):
    p=aquakin.Plant('tanks',time_unit='d')
    p.add_unit(aquakin.CSTRUnit('t1',m,40.,['feed','rec'],conditions={'T':293.15})); p.add_unit(aquakin.CSTRUnit('t2',m,60.,['in'],conditions={'T':293.15}))
    p.add_unit(SetpointSplitter('sp',m,{'rec':150.},remainder_port='out'))
    p.add_influent('feed',inf,to='t1.feed'); p.connect('t1','t2'); p.connect('t2','sp'); p.connect('sp.rec','t1.rec')
    p.register_stream('effluent','sp.out'); return p
def store(inf=VAR):
    p=aquakin.Plant('store',time_unit='d')
    p.add_unit(StorageTank('st',m,200.,output_flow=100.)); p.add_unit(aquakin.CSTRUnit('t1',m,40.,['in','by'],conditions={'T':293.15}))
    p.add_influent('feed',inf,to='st.in'); p.connect('st.out','t1.in'); p.connect('st.bypass','t1.by'); p.register_stream('effluent','t1'); return p
def sbr(inf=VAR):
    p=aquakin.Plant('sbrp',time_unit='d')
    PH=[SBRPhase('fill',.1,feed=True),SBRPhase('react',.2),SBRPhase('decant',.1,decant=True),SBRPhase('idle',.1)]
    p.add_unit(SBRUnit('sbr',m,PH,full_volume=200.,feed_flow=None,decant_flow=500.,settling=InterfaceSettling(400.,200.),initial_fraction=.5,feed='continuous',conditions={'T':293.15})); 
    p.add_influent('feed',inf,to='sbr.feed'); p.register_stream('effluent','sbr.effluent'); return p
def ctl(inf=VAR):
    p=aquakin.Plant('ctl',time_unit='d')
    p.add_unit(aquakin.CSTRUnit('t1',m,40.,['feed','rec'],conditions={'T':293.15})); p.add_unit(aquakin.CSTRUnit('t2',m,60.,['in'],conditions={'T':293.15}))
    p.add_unit(PIController('pi',m,'A',10.,20.,.1,.05,150.,0.,600.,'recQ'))
    p.add_unit(SetpointSplitter('sp',m,{},remainder_port='out',flow_signals={'rec':'recQ'}))
    p.add_influent('feed',inf,to='t1.feed'); p.connect('t1','t2'); p.connect('t2','sp'); p.connect('sp.rec','t1.rec'); p.connect('t2','pi.measured')
    p.register_stream('effluent','sp.out'); return p
ALL=dict(tanks=tanks,store=store,sbr=sbr,ctl=ctl)
