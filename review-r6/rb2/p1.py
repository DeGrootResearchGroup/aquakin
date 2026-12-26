import numpy as np, warnings, aquakin
from aquakin.integrate.profile import _interp_ci
from scipy.optimize import brentq, minimize_scalar
def mk(sig,n=10,seed=1):
    t=np.linspace(1,20,n); y=2*np.exp(-.1*t)+sig*np.random.default_rng(seed).standard_normal(n)
    def L(k):
        e=np.exp(-k*t); a=y@e/(e@e); return ((y-a*e)**2).sum()/2/sig**2
    o=minimize_scalar(L,bounds=(.05,.2),method="bounded",options=dict(xatol=1e-12)); g=lambda k:L(k)-o.fun-1.9207
    lo=.05
    return t,y,L,o.x,(brentq(g,1e-4,o.x),brentq(g,o.x,1.5))
print("analytic scan: factor-10-each-side log grids")
for sig in (.2,.1,.05,.02,.01):
    t,y,L,k,ci=mk(sig)
    for n in (5,9,15,21,41):
      for f in (10,2):
        g=np.geomspace(k/f*1.0,k*f,n)*1.03; l=np.array([L(x) for x in g]); c=_interp_ci(g,l-l.min(),1.92)
        print(sig,"opt %.5f true (%.5f,%.5f)"%(k,*ci),"factor",f,"n",n,"got",tuple(None if x is None else round(x,5) for x in c),"EXCL" if None not in c and not c[0]<=k<=c[1] else "", "width/true %.2f"%((c[1]-c[0])/(ci[1]-ci[0])) if None not in c else "", "grid step/sd %.1f"%((g[n//2]-g[n//2-1])/((ci[1]-ci[0])/3.92)))
print("coverage of the optimum over random grid offsets")
rng=np.random.default_rng(0)
t,y,L,k,ci=mk(.05); sd=(ci[1]-ci[0])/3.92
for r in (.5,1,2,3,4,5,6,8,12,20):
    ex=0;w=[]
    for _ in range(300):
        g=k+sd*r*(np.arange(-4,5)+rng.uniform(-.5,.5)); g=g[g>1e-3]; l=np.array([L(x) for x in g]); c=_interp_ci(g,l-l.min(),1.92)
        if None in c: continue
        ex+=not c[0]<=k<=c[1]; w.append((c[1]-c[0])/(ci[1]-ci[0]))
    print("spacing/sd",r,"excludes optimum %.0f%%"%(ex/3),"width/true min %.2f max %.2f"%(min(w),max(w)))
m=aquakin.load_model_from_file("/home/user/aquakin/tests/fixtures/simple_model.yaml"); R=aquakin.BatchReactor(m,m.default_conditions())
t,y,L,k,ci=mk(.02)
C0=m.concentrations({"A":2.0})
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    for g in (np.geomspace(.01,1,9),np.geomspace(.012,1.2,9),np.linspace(k-4*(ci[1]-ci[0])/3.92,k+4*(ci[1]-ci[0])/3.92,9)):
        p=aquakin.profile_likelihood(R,C0,y,t,["A_to_B.k"],grid=g,profile_param="A_to_B.k",observed_species=["A"],sigma=.02,free_ic=aquakin.FreeICConfig(["A"]),optimizer=aquakin.OptimizerConfig(n_starts=1))
        print("aquakin",len(g),g[0],"ci",p.ci,"mle",p.mle,"closed form opt",k,ci,"min delta_loss next",np.sort(p.delta_loss)[:3])
print([str(x.message)[:120] for x in w])
