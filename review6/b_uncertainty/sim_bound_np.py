# numpy only: coverage of the one-sided profile interval for a slope on its lower bound, 4 points, threshold as used (2.036) vs t-based (2.952)
import numpy as np
rng=np.random.default_rng(0); t=np.array([1.,2,3,4]); X=(t@t); sd=1/np.sqrt(X)
for c in (0,1,2,3):
    a0=c*sd; y=a0*t+rng.standard_normal((400000,4)); ah=y@t/X; b=ah<0; y=y[b]
    s=lambda a:((y-a*t)**2).sum(1); lr=2*np.log(s(a0)/s(0.))
    print("true a",c,"sd above the bound: P(on bound)=%.3f"%b.mean(),"coverage given on bound: 2.036 -> %.3f, 2.952 -> %.3f"%((lr<2.036).mean(),(lr<2.952).mean()))
    y=a0*t+rng.standard_normal((400000,4)); ah=np.maximum(y@t/X,0); lr=2*np.log(((y-a0*t)**2).sum(1)/((y-ah[:,None]*t)**2).sum(1)); print("    overall 2.036 -> %.3f 2.952 -> %.3f"%((lr<2.036).mean(),(lr<2.952).mean()))
