"""Under HeatBalanceTemperature a completely mixed tank's temperature obeys the same equation as an inert dissolved tracer
(dT/dt = Q_in/V (T_in - T), V the liquid actually in the tank). Each unit gets a feed whose tracer A equals its temperature in
kelvin, from the same start. RIGHT: outlet T = outlet A at every time. The storage tank is also checked by its closed form."""
from tiny import *
from aquakin.plant import *
from aquakin.plant.temperature import HeatBalanceTemperature
warnings.simplefilter('ignore')
t=jnp.asarray([0.,.2,.2,3.]); T=jnp.asarray([283.,283,293,293])
feed=lambda Q:InfluentSeries(t=t,Q=jnp.asarray(Q),C=jnp.stack([T,T*0],1),model=model,T=T)
def run(u,Q=(100.,100,100,100),port=None,outs=None):
    p=Plant('x',time_unit='d'); p.add_unit(u); p.add_influent('f',feed(Q),to=f'{u.name}.{u.input_ports[0]}'); p.set_temperature_model(HeatBalanceTemperature())
    pr=p.parameter_values({'decay2.r1.k':0.0}); names=p.named_state(p.initial_state())['u']; print(type(u).__name__,'tracked',p._temperature_units)
    y=dict(p.named_state(p.initial_state())); y['u']={**names}
    for k in y['u']:
        if k=='A' or k.endswith('.A'): y['u'][k]=283.
        if k=='T': y['u'][k]=283.
        if k.startswith('A') and type(u).__name__=='HydraulicDelayUnit': y['u'][k]=283.*100
    s=p.solve((0.,2.),t_eval=jnp.asarray([.2,.3,.5,1.,2.]),y0=p.state_from_named(y),params=pr,rtol=1e-8)
    for o in u.output_ports:
        z=s.stream(f'u.{o}'); print('  ',o,'Q',np.round(np.asarray(z.Q),1),'\n      T   GOT  ',None if z.T is None else np.round(np.asarray(z.T),3),'\n      RIGHT (A)',np.round(np.asarray(z.C[:,0]),3))
    return s
run(CSTRUnit('u',model,volume=50.,input_port_names=['i'],conditions={'T':293.15}))
s=run(StorageTank('u',model,volume=1000.,output_flow=100.,initial_fraction=.15))
print('   storage closed form (150 m3 held, 100 m3/d through): T =',np.round(293-10*np.exp(-100/150*(np.array([.2,.3,.5,1.,2.])-.2)),3))
run(StorageTank('u',model,volume=200.,output_flow=0.,initial_fraction=.15))
run(HydraulicDelayUnit('u',model,tau=.1,initial_flow=100.))
run(PrimaryClarifier('u',model,volume=50.,settling_species=['B'],f_PS=.01))
