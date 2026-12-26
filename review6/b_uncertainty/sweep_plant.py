"""Plant fit, intervals, profile and draws against the reactor's on the same equations (a CSTR written as a batch model with the flow as reactions)."""
from common import *
from aquakin.plant import CSTRUnit, Plant, PlantObservable, plant_profile_likelihood
from aquakin.plant.influent import InfluentSeries
BASE="""
model: {name: %s, version: "1", description: "chain", references: []}
species:
  - {name: A, description: a, units: mg/L, default_concentration: 1.0}
  - {name: B, description: b, units: mg/L, default_concentration: 0.1}
conditions:
  - {name: T, description: T, units: K, default: 293.15}
parameters:
  k1: {value: 0.2, units: "1/d"}
  k2: {value: 0.3, units: "1/d"}
reactions:
  - {name: r1, description: r1, rate: "k1*[A]", stoichiometry: {A: -1, B: 1}}
  - {name: r2, description: r2, rate: "k2*[B]", stoichiometry: {B: -1}}
"""
FLOW="""  - {name: q1, description: q, rate: "0.1*(1.0-[A])", stoichiometry: {A: 1}}
  - {name: q2, description: q, rate: "0.1*[B]", stoichiometry: {B: -1}}
"""
net=load(BASE%"chain"); br=reactor(load(BASE%"chainq"+FLOW),1e-9,1e-12)
pl=Plant("p",time_unit="d"); pl.add_unit(CSTRUnit(name="tank",model=net,volume=100.,input_port_names=["inlet"],conditions={"T":293.15}))
C=jnp.array([[1.,0.]]*2); pl.add_influent("feed",InfluentSeries(t=jnp.array([0.,100.]),Q=jnp.array([10.,10.]),C=C,model=net),to="tank.inlet")
t=np.array([.5,1,2,4,7,12.]); rng=np.random.default_rng(6); sg=np.array([.03,.02]); C0=np.array([1.,.1])
from scipy.integrate import solve_ivp
S=solve_ivp(lambda s,y:[.1*(1-y[0])-.2*y[0],.2*y[0]-.4*y[1]],(0,12),C0,t_eval=t,rtol=1e-10,atol=1e-12).y.T
Y=S+sg*rng.standard_normal(S.shape); Y[2,1]=np.nan
integ=aquakin.IntegratorConfig(rtol=1e-9,atol=1e-12)
N=["chain.k1","chain.k2"]
print(list(pl.parameter_index)[:4])
for sig,pri,ic,tr in (("known",{},None,"positive_log"),("estimate",{},None,"none"),("estimate",{"k2":(.35,.03)},.1,"positive_log"),("known",{"k2":(.35,.03)},.1,"none")):
    opt=aquakin.OptimizerConfig(method="gauss_newton",tol=1e-11)
    P=lambda pre:aquakin.PriorConfig(extra={pre+k:v for k,v in pri.items()}) if pri else None
    lap=aquakin.LaplaceConfig(method="gauss_newton",include_ic=bool(ic)); s=sg if sig=="known" else "estimate"
    kr=dict(loss="nll",sigma=s,priors=P(""),transforms={n:tr for n in("k1","k2")},optimizer=opt)
    kp=dict(loss="nll",sigma=s,priors=P("chain."),transforms={n:tr for n in N},optimizer=opt,target="tank",observed_channels=["A","B"],integrator=integ)
    if ic: kr["free_ic"]=aquakin.FreeICConfig(["A"],prior_log_std=ic); kp["free_ic"]=aquakin.FreeICConfig(["tank.A"],prior_log_std=ic)
    fr,_=quiet(aquakin.calibrate,br,C0,Y,t,["k1","k2"],laplace=lap,**kr)
    fp,w=quiet(pl.calibrate,Y,t,N,laplace=lap,**kp); print(sig,pri,ic,tr,w)
    print(" fit   ",list(fr.params_named.values()),list(fp.params_named.values()),fr.loss-fp.loss)
    print(" intvl ",list(fr.intervals().values()),"\n        ",list(fp.intervals().values()))
    g=np.linspace(.08,.45,15)
    a,_=quiet(aquakin.profile_likelihood,br,C0,Y,t,["k1","k2"],grid=g,profile_param="k1",**kr)
    b,w=quiet(plant_profile_likelihood,pl,Y,t,N,grid=g,profile_param=N[0],**kp); print(" profile",a.delta,a.ci,"\n        ",b.delta,b.ci,w)
    cfg=aquakin.SamplerConfig(n_chains=2,n_draws=150,n_warmup=50,seed=3)
    a,_=quiet(aquakin.sample_posterior,fr,br,config=cfg,prior_space="physical"); b,_=quiet(pl.sample_posterior,fp,config=cfg,prior_space="physical")
    print(" chains max diff",np.abs(a.chains-b.chains).max(),"sd",a.chains.std((0,1)))
