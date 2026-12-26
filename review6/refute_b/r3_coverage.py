"""Finding 3: coverage of what the code really does (2.95-type threshold when the best value is inside, the pooled one only when it is on the bound), numpy only.
Y1 = a t, n points, bound a >= 0; the other output's 40 points only enter the pooled count N - p. c = distance of the true a from the bound in std."""
import numpy as np
from scipy.stats import t as T
rng=np.random.default_rng(1)
def rise(nu,r): return nu*r/2*np.log1p(T.ppf(.975,nu)**2/nu)
for n in (3,4,6,10):
    x=np.arange(1.,n+1); X=x@x; own=rise(n-1,n/(n-1)); N=n+40; pooled=rise(N-1,N/(N-1))   # b known: one counted
    pooled=rise(N-2,N/(N-2)); print(f"{n} points: own {own:.3f} pooled {pooled:.3f}")
    for c in (0.,.5,1.,1.5,2.,3.):
        a0=c/np.sqrt(X); y=a0*x+rng.standard_normal((400000,n)); ah=y@x/X; on=ah<=0; ah=np.maximum(ah,0)
        lr=n/2*np.log(((y-a0*x)**2).sum(1)/((y-ah[:,None]*x)**2).sum(1)); now=np.where(on,lr<pooled,lr<own); fix=lr<own
        print(f"   c {c}: P(on bound) {on.mean():.3f}  coverage now {now.mean():.3f}  with own threshold {fix.mean():.3f}   given on bound: {now[on].mean():.3f} / {fix[on].mean():.3f}")
