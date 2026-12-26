"""One asm1 tank + ideal clarifier; 20 % of the feed bypasses the works and rejoins the effluent (effluent = the mixer's outlet).
RIGHT: activated-sludge SRT = solids in the tank / (clarifier overflow + wastage solids), by hand. The bypassed raw solids
never entered the sludge (the rule design._srt_ports states and plant.sludge_age applies)."""
import aquakin, jax.numpy as jnp, numpy as np
from aquakin.plant import *
m=aquakin.load_model('asm1')
p=aquakin.Plant('byp',time_unit='d')
p.add_unit(RatioSplitter('split',m,{'as':0.8,'by':0.2}))
p.add_unit(aquakin.CSTRUnit('aer',m,volume=2000.,input_port_names=['feed','ras'],conditions={'T':288.15},aeration=aquakin.Aeration(kla=200.)))
p.add_unit(IdealClarifier('clarifier',m,underflow_Q=2500.))
p.add_unit(SetpointSplitter('sp',m,{'ras':2450.},remainder_port='waste'))
p.add_unit(MixerUnit('effluent_mix',['t','by'],m))
p.add_influent('feed',InfluentSeries.constant(m,Q=3000.,SI=30.,SS=70.,XI=50.,XS=200.,XB_H=30.,SNH=30.,SND=7.,XND=10.,SALK=7.),to='split')
for a,b in (('split.as','aer.feed'),('aer','clarifier'),('clarifier.underflow','sp'),('sp.ras','aer.ras'),('clarifier.overflow','effluent_mix.t'),('split.by','effluent_mix.by')): p.connect(a,b)
p.effluent_endpoint='effluent_mix.out'; p.register_stream('effluent','effluent_mix.out'); p.register_stream('wastage','sp.waste'); p.register_stream('ras','sp.ras')
st=p.steady_state(); sol=p.solve(t_span=(0,1),t_eval=jnp.linspace(0,1,5),y0=st.state)
w=np.array([0.75 if s in('XI','XS','XB_H','XB_A','XP') else 0 for s in m.species])
f=lambda s:float(p.stream(sol,s).Q[-1])*(np.asarray(p.stream(sol,s).C)[-1]@w)
inv=np.asarray(sol.unit_state('aer'))[-1]@w*2000
print('GOT evaluate SRT',p.evaluate(sol).sludge['SRT'],'RIGHT',inv/(f('clarifier.overflow')+f('sp.waste')),'plant.sludge_age',p.sludge_age(sol).SRT, 'HRT',p.evaluate(sol).sludge['HRT'],'F:M',p.evaluate(sol).sludge['FM_COD'])
print('notes',p.evaluate(sol).notes)
