from common import *
import warnings
from scipy import stats
# reference first/total by tensor Gauss quadrature
def quad(spec,n=60):
    x,w=np.polynomial.legendre.leggauss(n); 
    if isinstance(spec,tuple): a,b=spec; return a+(b-a)*(x+1)/2,w/2
    z,wz=np.polynomial.hermite_e.hermegauss(n); wz=wz/wz.sum(); m,s=spec["mean"],spec["std"]
    if spec["dist"]=="normal": return m+s*z,wz
    sg=np.sqrt(np.log1p((s/m)**2)); return np.exp(np.log(m)-sg**2/2+sg*z),wz
def truth(f,specs,n=60):
    q=[quad(s,n) for s in specs]; X=np.meshgrid(*[a for a,_ in q],indexing="ij"); Y=np.asarray(f(jnp.asarray(np.stack(X)))); W=[w for _,w in q]; d=len(specs)
    def E(A,axes):
        for ax in sorted(axes,reverse=True): A=np.tensordot(A,W[ax],(ax,0)) 
        return A
    mu=float(E(Y,range(d))); V=float(E((Y-mu)**2,range(d))); S=[];T=[]
    for j in range(d):
        c=E(Y,[k for k in range(d) if k!=j]); S.append(float(((c-mu)**2)@W[j])/V)
        c=E(Y,[j]); cw=c; 
        ws=[W[k] for k in range(d) if k!=j]; A=(c-mu)**2
        for w in reversed(ws): A=A@w
        T.append(1-float(A)/V)
    return mu,V,np.array(S),np.array(T)
pi=np.pi
ish=lambda x: jnp.sin(x[0])+7*jnp.sin(x[1])**2+.1*x[2]**4*jnp.sin(x[0])
dec=lambda x: x[0]*jnp.exp(-x[1]*5.)
mm=lambda x: x[0]*x[1]/(x[2]+x[1])
cases={"ishigami":(ish,[(-pi,pi)]*3),"decay normal/logn":(dec,[dict(dist="normal",mean=2.,std=.3),dict(dist="lognormal",mean=.2,std=.1)]),
"monod mixed":(mm,[dict(dist="lognormal",mean=4,std=2.),(0.1,5.),dict(dist="lognormal",mean=1,std=1.5)]),"offset decay":(lambda x:1e3+dec(x),[(1.,3.),(.05,.5)]),"tiny units":(lambda x:1e-9*dec(x),[(1.,3.),(.05,.5)])}
for k,(f,sp) in cases.items():
    mu,V,S,T=truth(f,sp); r=aquakin.sobol_indices(f,sp,n_samples=4096)
    print(f"{k}: S got {np.round(r.first_order,3)} right {np.round(S,3)} | T got {np.round(r.total_order,3)} right {np.round(T,3)} | V {r.output_variance:.4g} {V:.4g}")
    cov=[0,0];n=0
    for sd in range(40):
        r=aquakin.sobol_indices(f,sp,n_samples=256,seed=sd,bootstrap=aquakin.BootstrapConfig(n_resamples=300))
        cov[0]+=((r.first_order_ci[:,0]<=S)&(S<=r.first_order_ci[:,1])).mean();cov[1]+=((r.total_order_ci[:,0]<=T)&(T<=r.total_order_ci[:,1])).mean()
    print("   95% CI coverage, N=256:",np.array(cov)/40)
    mc=aquakin.monte_carlo(f,sp,n_samples=2**14); 
    ref=np.asarray(f(jnp.asarray(np.stack([ (lambda q: q[0])( (s[0]+(s[1]-s[0])*u,) ) if isinstance(s,tuple) else (stats.norm(s["mean"],s["std"]).ppf(u) if s["dist"]=="normal" else stats.lognorm(np.sqrt(np.log1p((s["std"]/s["mean"])**2)),scale=s["mean"]/np.sqrt(1+(s["std"]/s["mean"])**2)).ppf(u)) for s,u in zip(sp,np.random.default_rng(5).random((len(sp),400000)))]))))
    print("   MC mean/std/pct",mc.mean(),np.sqrt(V),mc.std(),mc.percentiles().ravel(),"right",mu,np.percentile(ref,[2.5,50,97.5]))
    for smp in("lhs","random"):
        q=aquakin.monte_carlo(f,sp,n_samples=20000,sampler=smp); print("    ",smp,q.mean()/mu-1,q.std()/np.sqrt(V)-1)
# vector output with NaNs in one, scalar vs vector equality
f=lambda x: jnp.stack([ish(x),jnp.where(x[0]>3.0,jnp.nan,x[1]+0*x[0]),0*x[0]+3.])
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always"); R=aquakin.sobol_indices(f,[(-pi,pi)]*3,n_samples=2048)
print([(q.output_name,np.round(q.first_order,3),np.round(q.total_order,3),q.n_valid,q.n_samples) for q in R],[str(x.message)[:80] for x in w])
# DGSM
print("DGSM")
nu_ish=[.5+.1*pi**4/5*1+.01*pi**8/18*1, 49/2, 0]  # E f1^2: cos^2*(1+.1x3^4)^2
nu_ish[0]=.5*(1+.2*pi**4/5+.01*pi**8/9); nu_ish[2]=.5*.16*pi**6/7
for md in("reverse","forward"):
    d=aquakin.dgsm(ish,[(-pi,pi)]*3,n_samples=8192,diff=aquakin.DifferentiationConfig(mode=md)); V=49/8+.1*pi**4/5+.01*pi**8/18+.5
    print(md,"nu",d.dgsm,"right",nu_ish,"bound",d.sobol_total_bound,"right",np.array(nu_ish)*4/V)
# Gaussian: f=log-linear in transform => bound equals total exactly
g=lambda x: 2*jnp.log(x[0])+3*jnp.log(x[1]/(1-x[1]))+x[2]
rg=[(1.,4.),(.2,.6),(-2.,6.)]
d=aquakin.dgsm(g,rg,n_samples=1024,inputs=aquakin.InputDistribution("normal",transforms=["positive_log","logit","none"]))
sz=np.array([np.log(4)/4,(np.log(.6/.4)-np.log(.2/.8))/4,2.]); v=(np.array([2,3,1])*sz)**2
print("gauss bound",d.sobol_total_bound,"right",v/v.sum(),"var",d.output_variance,v.sum())
# std_error vs spread
B=np.array([np.asarray(aquakin.dgsm(ish,[(-pi,pi)]*3,n_samples=64,seed=s).sobol_total_bound) for s in range(200)])
print("DGSM std_error reported",aquakin.dgsm(ish,[(-pi,pi)]*3,n_samples=64).std_error,"actual spread",B.std(0))
