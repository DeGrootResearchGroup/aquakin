"""Many designs on real ODE solves, the same starts on both trees; one JSON line each."""
import warnings; warnings.simplefilter("ignore")
import os,sys,json,time,tempfile,numpy as np,jax.numpy as jnp,aquakin
from dataclasses import replace
from aquakin import *; from aquakin.integrate import experiment_design as ED
TREE=os.environ["TREE"]; TAG=sys.argv[1]; N=int(sys.argv[2]); R=os.path.dirname(os.path.dirname(aquakin.__file__)); out=open(f"{TAG}_{TREE}.jsonl","w")
LOG=[]; _m=ED.minimize
def mm(*a,**k): r=_m(*a,**k); LOG.append((int(r.status),int(r.nfev),int(r.nit),float(r.fun))); return r
ED.minimize=mm
y="""model: {name: chain, version: '1.0', description: x, references: []}
species:
  - {name: A, description: A, units: g/m3, default_concentration: 1.0}
  - {name: B, description: B, units: g/m3, default_concentration: 0.0}
conditions: [{name: T, description: T, units: K, default: 293.15}]
reactions:
  - {name: r1, description: r1, rate: "k1*[A]/(0.3+[A])", parameters: {k1: {value: 0.5, units: s-1}}, stoichiometry: {A: -1, B: 1}}
  - {name: r2, description: r2, rate: "k2*[B]", parameters: {k2: {value: 0.12, units: s-1}}, stoichiometry: {B: -1}}
"""
p=tempfile.mktemp(suffix=".yaml"); open(p,"w").write(y); ch=aquakin.load_model_from_file(p); SC=SpatialConditions.uniform(1,T=293.15); F=["r1.k1","r2.k2"]
rng=np.random.default_rng(3)
def rec(lab,f):
    LOG.clear(); t=time.time()
    try: r=f(); d=dict(value=r.value,init=r.initial_value,success=bool(r.success),message=r.message,n_iter=r.n_iter,times=[np.round(np.asarray(e.t_obs),5).tolist() for e in r.experiments],C0=[np.asarray(e.C0).tolist() for e in r.experiments])
    except Exception as e: d=dict(error=f"{type(e).__name__}: {str(e)[:150]}")
    out.write(json.dumps(dict(lab=lab,**d,searches=len(LOG),nfev=sum(l[1] for l in LOG),status=[l[0] for l in LOG],dt=round(time.time()-t,2)))+"\n"); out.flush()
def exp(t,a=1.,**k): return Experiment(jnp.array([a,0.]),jnp.asarray(t,float),sigma=.02,**k)
def starts(T,n,k): 
    if k%3==0: return np.sort(rng.uniform(0,T,n))
    if k%3==1: return np.sort(T-10**rng.uniform(-2,np.log10(T)-.1,n))
    return np.sort(np.minimum(10**rng.uniform(-2,np.log10(T),n),T))
br={rt:BatchReactor(ch,SC,settings=SolverSettings(rtol=rt)) for rt in (1e-6,1e-4)}
if "chain" in TAG:
    for crit in ("D","A","E","modified_E"):
        for k in range(N):
            T=float(rng.choice([15.,50.,300.,3000.])); t=starts(T,3,k); g=float(rng.choice([0.,.01,.5])) if T>10 else 0.
            t=np.maximum.accumulate(t+np.arange(3)*(g+1e-6)); t=t*min(1,T/t[-1]); t=np.minimum(t,T)
            rec(f"{crit} times T{T:g} g{g:g}",lambda:optimize_experiment(br[1e-6],exp(t),F,criterion=crit,time_bounds=(0.,T),min_spacing=0. if np.diff(t).min()<g else g))
            if k%3==0: rec(f"{crit} times+C0",lambda:optimize_experiment(br[1e-6],exp(t),F,criterion=crit,time_bounds=(0.,T),initial_bounds={"A":(.1,5.)}))
            if k%3==1: rec(f"{crit} loose rtol",lambda:optimize_experiment(br[1e-4],exp(t),F,criterion=crit,time_bounds=(0.,T)))
            if k%4==0: rec(f"{crit} C0 only",lambda:optimize_experiment(br[1e-6],exp(t),F,criterion=crit,optimize_times=False,time_bounds=None,initial_bounds={"A":(.1,5.),"B":(0.,3.)}))
            if k%4==1: rec(f"{crit} C0 only, two exp",lambda:optimize_experiment(br[1e-6],[exp(t),exp(t[::1],2.)],F,criterion=crit,optimize_times=False,initial_bounds={"A":(.1,5.)}))
            if k%4==2: rec(f"{crit} robust + base",lambda:optimize_experiment(br[1e-6],exp(t),F,criterion=crit,base=[exp([1.,2.,3.])],param_draws=jnp.array([[.5,.12],[.4,.2],[.7,.08]]),time_bounds=(0.,T)))
            if k%5==0: rec(f"{crit} max_iter 1",lambda:optimize_experiment(br[1e-6],exp(t),F,criterion=crit,time_bounds=(0.,T),max_iter=1))
            if k%5==1: rec(f"{crit} max_iter 5",lambda:optimize_experiment(br[1e-6],exp(t),F,criterion=crit,time_bounds=(0.,T),max_iter=5))
if "disc" in TAG:
    FX=R+"/tests/fixtures/"; A0=1.; TF=np.linspace(.2,2.,8); OBS=np.exp(-.3*TF)+.005*np.array([1,-1,.5,-.5,1,-1,.3,-.3]); C0=jnp.array([1.,0.])
    rs=[BatchReactor(aquakin.load_model_from_file(FX+n),SC,settings=SolverSettings(rtol=1e-6)) for n in ("simple_model.yaml","second_order_decay.yaml")]
    ms=[(r,replace(calibrate(r,C0,OBS,TF,["A_to_B.k"],laplace=False,observed_species=["A"],loss="nll",sigma=.01),posterior_cov=jnp.asarray([[c]]))) for r,c in zip(rs,(2e-5,4.6e-5))]
    e=lambda t,a=1.:Experiment(jnp.array([a,0.]),jnp.asarray(t,float),sigma=1.)
    for crit in ("buzzi_ferraris","hunter_reiner"):
        for k in range(N):
            T=float(10**rng.uniform(1.7,4)); t=starts(T,2,k); g=.01; t[1]=min(max(t[1],t[0]+.02),T); t[0]=min(t[0],t[1]-.02)
            rec(f"{crit} times",lambda:optimize_discrimination(*ms,e(t),criterion=crit,design=DesignConfig(time_bounds=(0.,T),min_spacing=g)))
            if k%4==0: rec(f"{crit} times+C0",lambda:optimize_discrimination(*ms,e(t),criterion=crit,design=DesignConfig(time_bounds=(0.,T),initial_bounds={"A":(.1,3.)})))
            if k%4==1: rec(f"{crit} C0 only",lambda:optimize_discrimination(*ms,e(t),criterion=crit,design=DesignConfig(optimize_times=False,initial_bounds={"A":(.1,3.)})))
            if k%6==0: rec(f"{crit} max_iter 5",lambda:optimize_discrimination(*ms,e(t),criterion=crit,design=DesignConfig(time_bounds=(0.,T),max_iter=5)))
