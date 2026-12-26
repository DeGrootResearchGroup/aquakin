"""feed='storage' SBR: fill 1 h of every 6 h at 9600 m3/d demand from a 200 m3 holding volume fed 1200 m3/d (inert asm1 SI only).
RIGHT by volume conservation, from the levels: drawn = inflow - overflow - rise of the holding volume;
shortfall = demand (9600 m3/d x fill time) - drawn; overflow = the 'overflow' outlet integrated by the solve itself (balance=True)."""
import aquakin, jax.numpy as jnp, numpy as np
from aquakin.plant import *
from aquakin.plant import storage_report
import aquakin.plant as P
m=aquakin.load_model('asm1'); h=1/24
ph=[SBRPhase('fill',1*h,feed=True),SBRPhase('react',3*h,kla=100.),SBRPhase('settle',1*h,settle=True),SBRPhase('decant',1*h,decant=True)]
p=aquakin.Plant('s',time_unit='d')
from aquakin.plant.settling import *
from aquakin.plant import InterfaceSettling
p.add_unit(SBRUnit('sbr',m,ph,full_volume=1000.,feed_flow=9600.,decant_flow=7000.,settling=InterfaceSettling(v_settle=400.,area=200.),particulate_species=['XI','XS','XB_H','XB_A','XP','XND'],initial_fraction=0.5,conditions={'T':293.15},feed='storage',storage_volume=200.))
p.add_influent('feed',InfluentSeries.constant(m,Q=1200.,SI=30.,SNH=30.,SALK=7.),to='sbr.feed')
for name,te in (('hourly',jnp.linspace(0,2,49)),('30 min',jnp.linspace(0,2,97)),('15 min',jnp.linspace(0,2,193)),('1 min',jnp.linspace(0,2,2881))):
    sol=p.solve(t_span=(0,2),t_eval=te,balance=True)
    r=storage_report(p,sol,'sbr')
    # integrated overflow: SI is not constant at start so use the fine run for volume
    ov=float(sol.boundary_flux.over_window('outlet',('sbr','overflow'))[m.species_index['SI']])
    print(name,'GOT overflow',r.overflow_volume,'shortfall',r.shortfall_volume,'| integral of overflow SI/30:',ov/30.,'level0,1',r.level[0],r.level[-1])
    if name=='1 min':
        O=r.overflow_volume; drawn=1200*2-O-(r.level[-1]-r.level[0]); print('RIGHT shortfall', 9600*8*h-drawn,'given overflow',O)
    if name=='hourly':
        pass
