"""Symmetric trains: each equals ONE train fed half the flow, whose SRT is unambiguous (single-train sludge_age).
Also total-inert check, and several naming variants."""
import sys; sys.path.insert(0,'../evaluation')
import warnings; warnings.simplefilter('default')
import jax.numpy as jnp, numpy as np, aquakin
from srt_two_trains import build, m
from aquakin.plant import *
p=aquakin.Plant('one',time_unit='d')
p.add_unit(aquakin.CSTRUnit('aer',m,volume=1000.,input_port_names=['feed','ras'],conditions={'T':288.15},aeration=aquakin.Aeration(kla=200.)))
p.add_unit(IdealClarifier('clarifier',m,underflow_Q=1400.)); p.add_unit(SetpointSplitter('underflow_split',m,{'ras':1350.},remainder_port='waste'))
p.add_influent('feed',InfluentSeries.constant(m,Q=1500.,SI=30.,SS=70.,XI=50.,XS=200.,XB_H=30.,SNH=30.,SND=7.,XND=10.,SALK=7.),to='aer.feed')
p.connect('aer','clarifier');p.connect('clarifier.underflow','underflow_split');p.connect('underflow_split.ras','aer.ras')
p.effluent_endpoint='clarifier.overflow'
st=p.steady_state(); s=p.solve(t_span=(0,1),t_eval=jnp.linspace(0,1,5),y0=st.state)
print('RIGHT: one train at half flow SRT',p.sludge_age(s).SRT)
for tag,names,reg in (('clarifier/clarifier_2 unreg',[('a','clarifier','underflow_split'),('b','clarifier_2','underflow_split_2')],False),
  ('clarifier_1/clarifier_2 unreg',[('a','clarifier_1','split_1'),('b','clarifier_2','split_2')],False),
  ('clarifier_1/clarifier_2 reg',[('a','clarifier_1','split_1'),('b','clarifier_2','split_2')],True),
  ('clarifier/clarifier_2 reg',[('a','clarifier','underflow_split'),('b','clarifier_2','underflow_split_2')],True)):
    p=build(names,reg)
    try:
        st=p.steady_state(); s=p.solve(t_span=(0,1),t_eval=jnp.linspace(0,1,5),y0=st.state)
        r=p.sludge_age(s); print(tag,'GOT',r.SRT,'inv',r.solids_inventory,'waste',r.solids_wasted,'eff',r.solids_effluent, r.reactor_units)
        print('   evaluate', p.evaluate(s).sludge)
    except Exception as e: print(tag,type(e).__name__,str(e)[:300])
