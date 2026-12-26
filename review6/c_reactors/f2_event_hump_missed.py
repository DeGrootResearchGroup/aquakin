"""A state event whose condition crosses and crosses back within one solver step is not seen, silently (nothing says so in the
docs, which promise one firing per crossing). A repeating timer condition stops the solve with a misleading error.
Right answer: arithmetic, the conditions are functions of t alone."""
from common import *
m=fx("simple_model"); r=BatchReactor(m,m.default_conditions())     # k = 0.1 1/s: quiet after ~150 s
for lo,hi in ((495.,505.),(480.,520.),(400.,600.)):
    s=r.solve(jnp.array([1.,0.]),(0.,3000.),jnp.linspace(0,3000,601),events=[Event(cond_fn=lambda t,y,p:jnp.minimum(t-lo,hi-t),direction=1,apply=lambda t,y,p:y.at[1].add(5.),name="open")])
    print(f"valve opens at {lo:g}, shuts at {hi:g} s: got",s.events_log,"B at end",round(float(s.C[-1,1]),4),f" right [({lo}, 'open')], B 6.0")
s=tryit(lambda:r.solve(jnp.array([1.,0.]),(0.,400.),events=[Event(cond_fn=lambda t,y,p:jnp.sin(2*jnp.pi*(t-3.)/48.),direction=1,apply=lambda t,y,p:y.at[1].add(1.),name="timer")]))
print("dose every 48 s: got",s if isinstance(s,str) else s.events_log,"right 9 doses")
