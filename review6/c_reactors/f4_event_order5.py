"""order=5 with a state event: the event state is read from the cubic dense output and the solve restarts from it.
Right: closed form. order=3 and an order=5 run without events meet rtol."""
from common import *
m=fx("simple_model"); k=.1; tr=np.log(2)/k
for o in (3,5):
  for rt in (1e-6,1e-8,1e-10):
    r=BatchReactor(m,m.default_conditions(),settings=SolverSettings(rtol=rt,integrator=IntegratorConfig(order=o)))
    s=r.solve(jnp.array([1.,0.]),(0.,60.),jnp.array([0.,60.]),events=[Event(cond_fn=lambda t,y,p:y[0]-.5,direction=-1,apply=lambda t,y,p:y.at[0].add(1.))])
    ex=1.5*np.exp(-k*((60-tr)%(np.log(3)/k))); pl=r.solve(jnp.array([1.,0.]),(0.,60.)).C[-1,0]
    print(f"order {o} rtol {rt:g}: A(60) got {float(s.C[-1,0]):.9f} right {ex:.9f} -> error {abs(float(s.C[-1,0])/ex-1)/rt:.0f} x rtol; first event {s.events_log[0][0]-tr:.1e} off; plain solve {abs(float(pl)-np.exp(-6))/rt:.2f} x rtol")
