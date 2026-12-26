"""balance=True closure of a delay and a growing film (RIGHT: 0), and the film's negative entries."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from plants import *
m=mod('asm1'); C={'T':288.15}
p=aquakin.Plant('p',time_unit='d'); p.add_unit(HydraulicDelayUnit('d', m, tau=.05, initial_flow=1000., initial_concentrations=m.concentrations(FEED))); p.add_unit(aquakin.CSTRUnit('t', m, 400., ['a'], conditions=C)); p.add_influent('f', InfluentExpression(m,**VAR), to='d'); p.connect('d', 't'); s=p.solve((0., 2.), jnp.linspace(0,2,97),balance=True); print(p.mass_balance(s).summary())
for d in (0,):
    p=aquakin.Plant('p',time_unit='d'); p.add_unit(IFASUnit('t', m, 700., ['in'], specific_surface_area=500., fill_fraction=.4, biofilm_thickness=2e-4, n_layers=4, conditions=C, aeration=aquakin.Aeration(kla=240.), dynamic_thickness=True, biofilm_density=1e4, detachment_rate=200.)); p.add_influent('f', InfluentExpression(m,**VAR), to='t'); s=p.solve((0., 3.), jnp.linspace(0,3,49),balance=True); print(p.mass_balance(s).summary()); st=np.asarray(s.state); nm=[u+'.'+n for u,e in p.state_names().items() for n in e]
    for j in np.where(st.min(0)<-1e-6)[0]: print(nm[j],st[:,j].min(),st[:,j].argmin(),st[:4,j])
    print({n:st[-1,j] for j,n in enumerate(nm) if 'L_f' in n or 'thick' in n})
