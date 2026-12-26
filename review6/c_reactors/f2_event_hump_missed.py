"""A state event whose condition crosses back within one solver step is not seen, and with more than one crossing in a step
the root find may return a later one (even one in the other direction). Both are silent.
Right answer: arithmetic (the condition is a function of t alone: a daily timer) -- first upward crossing at t = a."""
from common import *
import collections
m=fx("simple_model"); r=BatchReactor(m,m.default_conditions())     # k = 0.1 1/s: quiet after ~150 s
cond=lambda t,y,p:jnp.sin(2*jnp.pi*(t-200.)/p[0]*0.1/50.)          # period 50 s with k=0.1
c=collections.Counter(); ex=[]
f=[lambda t,y,p,P=P:jnp.sin(2*jnp.pi*(t-3.)/P) for P in (12.,24.,48.)]
for P,cf in zip((12.,24.,48.),f):
  for rt in (1e-3,1e-4,1e-6):
    r.rtol=rt
    s=tryit(lambda:r.solve(jnp.array([1.,0.]),(0.,400.),events=[Event(cond_fn=cf,direction=1,terminal=True,name="timer")]))
    print(f"terminal timer, period {P:g}, rtol {rt:g}: got",s if isinstance(s,str) else s.events_log,"right [(3.0, 'timer')]")
    s=tryit(lambda:r.solve(jnp.array([1.,0.]),(0.,400.),events=[Event(cond_fn=cf,direction=1,apply=lambda t,y,p:y.at[1].add(1.),name="timer")]))
    right=np.arange(3.,400.,P)
    print("   repeating dose of B: got",s if isinstance(s,str) else (len(s.events_log),"doses, first at",[round(t,2) for t,_ in s.events_log][:5]),"right",len(right),"at",right[:5])
print("single window, open 10 s of 1000:")
s=r.solve(jnp.array([1.,0.]),(0.,1000.),events=[Event(cond_fn=lambda t,y,p:25-(t-500.)**2,direction=1,name="open")]); print("   got",s.events_log,"right [(495.0,'open')]")
