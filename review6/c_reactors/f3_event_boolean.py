"""A cond_fn that returns a boolean is accepted and fires at the END of the step in which it becomes true, not at the crossing.
Right: closed form; the same condition written as a difference."""
from common import *
m=fx("simple_model"); r=BatchReactor(m,m.default_conditions())
for lab,b,f,right in (("A < 0.5",lambda t,y,p:y[0]<.5,lambda t,y,p:.5-y[0],np.log(2)/.1),("A < 0.01",lambda t,y,p:y[0]<.01,lambda t,y,p:.01-y[0],np.log(100)/.1),("t > 300",lambda t,y,p:t>300.,lambda t,y,p:t-300.,300.)):
    g=[r.solve(jnp.array([1.,0.]),(0.,10000.),events=[Event(cond_fn=c,direction=1 if c is f else 0,terminal=True)]) for c in (b,f)]
    print(lab,"got (boolean) t=%.4f A=%.6g"%(g[0].events_log[0][0],g[0].C[-1,0]),"| difference form t=%.4f"%g[1].events_log[0][0],"| right t=%.4f A=%.6g"%(right,np.exp(-.1*right)))
