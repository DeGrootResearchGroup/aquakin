"""profile_ic with estimated noise, two outputs, NaN, times in hours, observations in g/L*1e-3 units, a prior on a nuisance rate."""
from common import *
m=load(CHAIN); r=reactor(m,1e-10,1e-13); t=np.array([.5,1,2,3,5,8.]); rng=np.random.default_rng(11); C0=np.array([1.,0.])
Y=chain(.5,.2,.6,1.,0.,t)+np.array([.03,.02])*rng.standard_normal((6,2)); Y[3,1]=np.nan
N=np.array([6,5])
def obj(th,a,pr):
    M=chain(np.exp(th[0]),np.exp(th[1]),.6,a,0.,t); return sum(n/2*np.log(np.nansum((M[:,j]-Y[:,j])**2)) for j,n in enumerate(N))+(.5*((np.exp(th[1])-.25)/.02)**2 if pr else 0)
for pr in (0,1):
    kw=dict(loss="nll",sigma="estimate",time_unit="h",observation_units={"A":"g/L","B":"mg/L"},transforms={n:"positive_log" for n in("k1","k2")},priors=aquakin.PriorConfig(extra={"k2":(.25,.02)}) if pr else None,optimizer=aquakin.OptimizerConfig(method="gauss_newton",tol=1e-8))
    YY=Y*np.array([1e-3,1]); g=np.linspace(.85,1.15,11)
    import time; T0=time.time()
    p,w=quiet(aquakin.profile_likelihood,r,C0,YY,t*24,["k1","k2"],grid=g,profile_ic="A",**kw)
    print("profile",round(time.time()-T0),p.delta,p.ci,flush=True)
    pl=lambda a:optimize.minimize(obj,np.log([.5,.2]),args=(a,pr),method="Nelder-Mead",options=dict(xatol=1e-8,fatol=1e-11)).fun
    o=optimize.minimize_scalar(pl,bounds=(.9,1.1),method="bounded",options=dict(xatol=1e-7)); q=lambda a:pl(a)-o.fun-p.delta
    f,_=quiet(aquakin.calibrate,r,C0,YY,t*24,["k1","k2"],free_ic=aquakin.FreeICConfig(["A"]),laplace=aquakin.LaplaceConfig(method="gauss_newton",include_ic=True),**kw)
    nu=f.degrees_of_freedom["ic[0].A"]
    R=[]
    for lo,hi in((.6,o.x),(o.x,1.6)): R.append(optimize.brentq(q,lo,hi))
    print("prior",pr,"delta",p.delta,"nu",nu,"got",p.ci,"right",R,"laplace",f.intervals()["ic[0].A"],w)
