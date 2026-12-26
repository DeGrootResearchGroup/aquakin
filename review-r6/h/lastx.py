import aquakin,numpy as np,jax.numpy as jnp,warnings
from aquakin.plant import *
A=aquakin.load_model('asm1');F=dict(SS=60.0,SNH=30.0,XS=200.0,XI=50.,SALK=7.0)
def mk():
    p=Plant('p',time_unit='d');p.add_unit(CSTRUnit('t',A,volume=1000.,input_port_names=['in'],conditions={'T':293.15},aeration=Aeration(kla=240.)));p.add_influent('feed',InfluentSeries.constant(A,Q=500.,**F),to='t.in');return p
def c(n,f):
    try:print(n,str(f())[:200])
    except Exception as e:print(n,type(e).__name__,str(e)[:260])
a,b=mk(),mk();s=a.solve(t_span=(0.,1.))
c('other plant',lambda:float(b.stream(s,'t.out').C_named('SNH')[-1]))
def attr(): a.units['t'].volume=500.;a.stream(s,'t.out');return 'ok'
c('edited plant reads old sol',attr)
r=aquakin.BatchReactor(A,A.default_conditions());C0=A.default_concentrations();t=jnp.linspace(.1,1,5);y=r.solve(C0,t_span=(0,1.),t_eval=t).C_named('SNH')[:,None]
c('prior unknown',lambda:aquakin.calibrate(r,C0,y,t,free_params=['muH'],observed_species=['SNH'],priors=aquakin.PriorConfig(extra={'muHH':(6.,1.)})).params_named)
def sm():
    p=mk();q=p.solve(t_span=(0.,2.),t_eval=jnp.linspace(0,2,9));from aquakin.plant.metrics import derived_BOD;return float(derived_BOD(p.stream(q,'t.out').C[-1],A))
c('derived_BOD',sm)
