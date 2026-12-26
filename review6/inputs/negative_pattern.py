"""A patterned feed whose expression goes below zero (a diurnal amplitude above the mean). A record with a negative flow is refused
(InfluentSeries: 'Q must be finite and non-negative'), and a unit's flow expression is clipped at zero (docs/influents.md). RIGHT: refused,
clipped or warned; never a tank fed a negative flow. Tracer (k=0) with feed A=10, start 10: A must stay 10 and flows be >= 0."""
from tiny import *
from aquakin.plant import *
import warnings as W
with W.catch_warnings(record=True) as w:
    W.simplefilter('always')
    p=Plant('x',time_unit='d'); p.add_unit(CSTRUnit('tank',model,volume=50.,input_port_names=['a','b'],conditions={'T':293.15}))
    p.add_influent('f',InfluentExpression(model,Q='100+150*sin(2*pi*t)',composition={'A':'10+15*sin(2*pi*t)'}),to='tank.a'); p.add_influent('g',model.influent({'A':10.},Q=20.),to='tank.b')
    print('check ok',p.check().ok); s=p.solve((0.,1.),t_eval=jnp.linspace(0.,1.,9),params=p.parameter_values({'decay2.r1.k':0.}))
    z=s.stream('tank.out'); print('GOT outlet Q',np.round(np.asarray(z.Q),1),'A',np.round(np.asarray(z.C[:,0]),2)); print('balance',p.mass_balance(s,components=('COD',)).components['COD'].inflow); print('warnings',[str(x.message)[:100] for x in w])
