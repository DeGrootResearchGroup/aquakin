"""to_dataframe(unit) of every kind of unit against C_named / the outlet / state_names()."""
import sys; sys.path.insert(0,'/tmp/claude-0/s/258095737608/scratchpad/r6/gaps')
from gp import *
from aquakin.plant import *; import aquakin.plant as ap, warnings; warnings.simplefilter('ignore')
print(aquakin.__file__); a=aquakin.load_model('asm1'); F={'SI':30.,'SS':5.,'XI':1000.,'XB_H':2000.,'SNH':20.,'SALK':7.}
def one(u,mod=m,inf=None,port=None,sp=('A','B')):
    try:
        p=aquakin.Plant('d',time_unit='d'); p.add_unit(u); p.add_influent('feed',inf or m.influent({'A':50.,'B':1.},Q=1000.),to=u.name+'.'+(port or u.input_ports[0]))
        s=p.solve((0.,1.),jnp.array([0.,1.])); names=p.state_names()[u.name]
    except Exception as e: print(type(u).__name__,'SETUP',type(e).__name__,str(e)[:300]); return
    head=list(names[:len(mod.species)])==list(mod.species)
    try: d=s.to_dataframe(u.name); g=dict(d.iloc[-1].round(3)); g={k:float(g[k]) for k in sp}
    except Exception as e: g=type(e).__name__+' '+str(e)[:80]
    try: c={k:round(float(s.C_named(u.name,k)[-1]),3) for k in sp}
    except KeyError as e: c='refused'
    print(f'{type(u).__name__:22s} columns are the state\'s names: {head}; to_dataframe {g}; C_named {c}; states {len(names)}; first names {list(names[:3])}')
T={'T':293.15}
one(aquakin.CSTRUnit('u',m,40.,['in'],conditions=T)); one(StorageTank('u',m,200.,output_flow=100.)); one(HydraulicDelayUnit('u',m,.05,initial_flow=1000.))
one(ChlorineContactUnit('u',m,volume=30.,dose=3.,ct_per_log=.003,decay_rate=5.,inlet_density=1e6))
one(SBRUnit('u',m,[SBRPhase('fill',.1,feed=True),SBRPhase('decant',.1,decant=True)],full_volume=200.,feed_flow=None,decant_flow=2000.,settling=InterfaceSettling(400.,200.),initial_fraction=.5,feed='continuous',conditions=T))
ai=a.influent(F,Q=1000.); k=dict(mod=a,inf=ai,sp=('SI','XI','SNH'))
one(TakacsClarifier('u',a,1000.,4.,underflow_Q=300.),**k)
from aquakin.plant.primary_clarifier import PrimaryClarifier
import inspect

one(PrimaryClarifier('u',a,volume=900.,t_m=.1,initial_flow=1000.),**k)
from aquakin.plant import *


one(MBRUnit('u',a,volume=300.,waste_flow=10.,conditions=T,particulate_species=['XI','XS','XB_H','XB_A','XP','XND']),**k)
one(IdealClarifier('u',a,underflow_Q=300.),**k)
one(IFASUnit('u',a,300.,['in'],specific_surface_area=500.,fill_fraction=.3,biofilm_thickness=2e-4,n_layers=3,conditions=T),**k)
from aquakin.plant.digester import ADM1DigesterUnit; from aquakin.plant.headspace import HeadspaceDigesterUnit
for U,n in ((ADM1DigesterUnit,'adm1'),(HeadspaceDigesterUnit,'adm1')):
    try: d=aquakin.load_model(n); one(U('u',d,3400.),mod=d,inf=d.influent({},Q=170.),sp=(d.species[0],d.species[-1]))
    except Exception as e: print(U.__name__,type(e).__name__,str(e)[:200])
# candidate fix: a unit whose state is not concentrations is tabulated by its own layout
from aquakin.plant.results import PlantSolution
import pandas as pd
def fix(s,unit):
    l=s.plant.units[unit].state_layout(); return pd.DataFrame({f'{e.name} [{e.unit}]':np.asarray(s.unit_state(unit))[:,j] for j,e in enumerate(l.entries)},index=np.asarray(s.t))
for u in (HydraulicDelayUnit('u',m,.05,initial_flow=1000.),ChlorineContactUnit('u',m,volume=30.,dose=3.,ct_per_log=.003,decay_rate=5.,inlet_density=1e6)):
    p=aquakin.Plant('d',time_unit='d'); p.add_unit(u); p.add_influent('feed',m.influent({'A':50.,'B':1.},Q=1000.),to='u.in'); s=p.solve((0.,1.),jnp.array([0.,1.])); print('by the layout:',fix(s,'u').iloc[-1].to_dict()); print('units= converts too:',dict(s.to_dataframe('u',units='kg_COD/m3').iloc[-1]))
