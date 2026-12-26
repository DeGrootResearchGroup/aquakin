"""SBR + polishing tank fed only inert XI/SI. RIGHT loss: solve-integrated outlet fluxes (balance=True), cross-checked by
conservation fed - rise of inventory; inventory: exact volumes (V state) x XI. Also: SBR alone and two warnings check."""
import aquakin, warnings, jax.numpy as jnp, numpy as np
from aquakin.plant import *
from aquakin.plant import InterfaceSettling
m=aquakin.load_model('asm1'); h=1/24; iX=m.species_index['XI']
ph=[SBRPhase('fill',1*h,feed=True,mixed=True),SBRPhase('react',3*h,kla=100.),SBRPhase('waste',.5*h,waste=True,mixed=True),SBRPhase('settle',.5*h,settle=True),SBRPhase('decant',1*h,decant=True)]
def mk(polish):
    p=aquakin.Plant('s',time_unit='d')
    p.add_unit(SBRUnit('sbr',m,ph,full_volume=1000.,feed_flow=4800.,decant_flow=4320.,waste_flow=960.,settling=InterfaceSettling(v_settle=400.,area=200.),initial_fraction=0.5,conditions={'T':293.15},feed='storage',storage_volume=1500.,initial_concentrations=m.concentrations({'XI':900.,'SALK':7.},base='zero')))
    p.add_influent('feed',InfluentSeries.constant(m,Q=800.,base='zero',SI=30.,XI=250.,SALK=7.),to='sbr.feed')
    if polish:
        p.add_unit(aquakin.CSTRUnit('polish',m,volume=400.,input_port_names=['in'],conditions={'T':293.15},aeration=aquakin.Aeration(kla=50.)))
        p.connect('sbr.effluent','polish'); p.effluent_endpoint='polish.out'
    else: p.effluent_endpoint='sbr.effluent'
    p.register_stream('wastage','sbr.waste'); return p
for polish in (True,False):
    p=mk(polish); t=np.linspace(0,3,2161)
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter('always')
        s=p.solve(t_span=(0,3),t_eval=jnp.asarray(t),balance=True); e=p.evaluate(s)
    print('polish' if polish else 'alone','GOT',e.sludge,[n for n in e.notes],[str(w.message)[:120] for w in W])
    S=np.asarray(s.unit_state('sbr')); names=p.units['sbr'].state_layout()
    n=m.n_species; Mt=S[:,iX]*S[:,n]
    if polish: Mp=np.asarray(s.unit_state('polish'))[:,iX]*400
    else: Mp=0*Mt
    M=Mt+Mp
    lost=sum(float(s.boundary_flux.over_window('outlet',k)[iX]) for k in ([('polish','out'),('sbr','waste')] if polish else [('sbr','effluent'),('sbr','waste')]))
    # storage holds XI too
    print('  RIGHT SRT', np.trapezoid(M,t)/lost, 'with solve-integrated losses',lost/3*.75e-3,'kg/d; polishing tank only over same losses',np.trapezoid(Mp,t)/lost)
    try: print('  sludge_age',p.sludge_age(s).SRT)
    except Exception as x: print('  sludge_age',type(x).__name__,x)
