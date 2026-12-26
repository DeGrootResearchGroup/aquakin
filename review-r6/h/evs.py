import aquakin,diffrax,jax.numpy as jnp,numpy as np
from aquakin.plant import *
from aquakin.integrate.events import Event
A=aquakin.load_model('asm1')
def P():
    p=Plant('p',time_unit='d');p.add_unit(CSTRUnit('t',A,volume=1000.,input_port_names=['in'],conditions={'T':293.15},aeration=Aeration(kla=240.)));p.add_influent('feed',InfluentSeries.constant(A,Q=500.,SS=60.,SNH=30.,XS=200.,SALK=7.),to='t.in');return p
calls=[0]
class K(diffrax.Kvaerno5):
    def init(self,*a,**k): calls[0]+=1; print('custom solver used');return super().init(*a,**k)
for n,i in(('default',aquakin.IntegratorConfig()),('coloured',aquakin.IntegratorConfig(colored_jacobian=True)),('solver',aquakin.IntegratorConfig(solver=diffrax.Kvaerno5())),('subclass',aquakin.IntegratorConfig(solver=K()))):
    p=P()
    try:
        s=p.solve((0.,2.),jnp.array([2.]),events=[Event(at_times=[1.])],integrator=i,rtol=1e-7);print(n,s.events_log,np.asarray(s.state[-1])[[1,9,8]])
    except Exception as e:print(n,type(e).__name__,str(e)[:200])
