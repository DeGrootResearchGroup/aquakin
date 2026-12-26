"""plant.evaluate(grid_factor=...) on a plant whose tank strips N2O (Aeration(stripped={"SN2O": 1})).
The footprint prints "Direct N2O 0.000 kg N/d", with no note, and CostFactors(ghg_price=) charges on that total.
RIGHT: the stripped N2O-N by hand, mean of kLa*alpha*ratio*C*V over the run (also plant.mass_balance's stripped_N
and direct_n2o_emission), times 44/28 * 273 kg CO2e/kg N2O (the library's own GWP), added to the energy's CO2e."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from plants import *
print(aquakin.__file__); m=mod('asm3_2step_n2o_nhx'); x=m.species_index; C={'T':293.15,'pH':7.5}
cl=IdealClarifier('clar',m,underflow_Q=1030.,particulate_species=[s for s in m.species if s[0]=='X'])
p=line(m,m.influent(dict(SS=60.,SI=30.,SNH4=30.,XI=50.,XS=150.,XH=30.,SALK=6.),Q=1000.),T=293.15,cond={'pH':7.5},clar=cl,aer=aquakin.Aeration(kla=120.,species='SO2',stripped={'SN2O':1.}))
y=p.initial_state(overrides={u:m.concentrations(dict(XH=1500.,XAOB=60.,XNOB=30.,XI=800.,XS=50.,SALK=5.,SO2=1.,SNO2=1.,SNH4=10.)) for u in('anoxic','aerobic')})
s=p.solve((0.,20.),jnp.linspace(0,20,401),y0=y); W=aquakin.EvaluationSettings(window=(10.,20.),grid_factor=.1,cost_factors=aquakin.CostFactors(ghg_price=.05)); ev=p.evaluate(s,settings=W)
t=np.asarray(s.t); i=t>=10-1e-9; c=np.asarray(s.unit_state('aerobic'))[:,x['SN2O']]; n=np.trapezoid((120*c*700)[i],t[i])/10/1e3; full=np.trapezoid(120*c*700,t)/20/1e3
print('GOT   direct N2O',ev.carbon.direct_n2o,'kg N/d; total',ev.carbon.total_co2e,'kg CO2e/d; ghg cost',ev.cost.ghg_cost,'notes',ev.notes)
r=n*44/28*273; print('RIGHT direct N2O',n,'kg N/d; total',ev.energy['total']*.1+r,'kg CO2e/d; ghg cost',.05*(ev.energy['total']*.1+r),'| direct_n2o_emission over the whole run',direct_n2o_emission(p,s),'by hand',full)
