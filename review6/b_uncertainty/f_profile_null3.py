"""sigma='estimate': the profile's threshold counts a nuisance direction the data cannot see; the fit's own degrees_of_freedom do not."""
from common import *
m=load(CHAIN); r=reactor(m); C0=np.array([1.,0.]); t=np.array([1.,2,4]); Y=np.exp(-.5*t)+.02*np.random.default_rng(2).standard_normal(3)
kw=dict(observed_species=["A"],loss="nll",sigma="estimate",transforms={n:"positive_log" for n in("k1","k2","f")},optimizer=OPT)
def rise(nu,N): return N/2*np.log1p(stats.t.ppf(.975,nu)**2/nu)
f,w=quiet(aquakin.calibrate,r,C0,Y,t,["k1","k2","f"],laplace=aquakin.LaplaceConfig(method="gauss_newton"),**kw); print(w,f.degrees_of_freedom)
g=np.linspace(.15,1.6,40)
p,w=quiet(aquakin.profile_likelihood,r,C0,Y,t,["k1","k2","f"],grid=g,profile_param="k1",**kw)
print("delta got",p.delta,"right (3 data, 1 fitted quantity the data see)",rise(2,3)," ci",p.ci,"laplace interval",f.intervals()["k1"])
