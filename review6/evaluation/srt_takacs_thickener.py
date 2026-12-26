"""asm1 tank, ideal secondary clarifier, wastage thickened in a TakacsClarifier. One saved time (no solve).
RIGHT: SRT = tank solids / (effluent + wastage solids), by hand: the thickener is downstream of the wastage, so its
blanket is not activated-sludge inventory (the figure is documented as reactors + secondary clarifier)."""
import aquakin, jax.numpy as jnp, numpy as np
from aquakin.plant import *
m=aquakin.load_model('asm1'); w=np.array([0.75 if q in('XI','XS','XB_H','XB_A','XP') else 0 for q in m.species])
for thick in (False,True):
    p=aquakin.Plant('byp',time_unit='d')
    p.add_unit(aquakin.CSTRUnit('aer',m,volume=2000.,input_port_names=['feed','ras'],conditions={'T':288.15},aeration=aquakin.Aeration(kla=200.)))
    p.add_unit(IdealClarifier('clarifier',m,underflow_Q=2500.)); p.add_unit(SetpointSplitter('sp',m,{'ras':2440.},remainder_port='waste'))
    p.add_influent('feed',InfluentSeries.constant(m,Q=3000.,SI=30.,SS=70.,XI=50.,XS=200.,XB_H=30.,SNH=30.,SND=7.,XND=10.,SALK=7.),to='aer.feed')
    for a,b in (('aer','clarifier'),('clarifier.underflow','sp'),('sp.ras','aer.ras')): p.connect(a,b)
    if thick:
        p.add_unit(TakacsClarifier('thickener',m,area=100.,height=4.,underflow_Q=20.)); p.connect('sp.waste','thickener')
    p.effluent_endpoint='clarifier.overflow'; p.register_stream('wastage','sp.waste')
    st=p.steady_state(); s=aquakin.PlantSolution(t=jnp.zeros(1),state=st.state[None],plant=p,params=p.default_parameters())
    f=lambda n:float(p.stream(s,n).Q[-1])*(np.asarray(p.stream(s,n).C)[-1]@w)
    inv=np.asarray(s.unit_state('aer'))[-1]@w*2000
    r=p.sludge_age(s); print('thickener' if thick else 'none','GOT',r.SRT,'evaluate',p.evaluate(s).sludge['SRT'],'inventory',r.solids_inventory,'RIGHT',inv/(f('clarifier.overflow')+f('sp.waste')))
