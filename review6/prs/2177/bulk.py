"""Many designs on real ODE solves, the same starts on both trees; one JSON line each."""
import warnings; warnings.simplefilter("ignore")
import os,sys,json,time,tempfile,numpy as np,jax.numpy as jnp,aquakin
from dataclasses import replace
from aquakin import *; from aquakin.integrate import experiment_design as ED
TREE=os.environ["TREE"]; TAG=sys.argv[1]; N=int(sys.argv[2]); R=os.path.dirname(os.path.dirname(aquakin.__file__))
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

import inspect,subprocess
bs=open(f"/tmp/claude-0/s/258095737608/scratchpad/pr/dsbase/aquakin/integrate/experiment_design.py").read(); a_=bs.index("def _slsqp_design("); b_=bs.index("\ndef _designed_experiments"); ns=ED.__dict__; loc={}; exec(bs[a_:b_],ns,loc); BASE=loc["_slsqp_design"]; NEW=ED._slsqp_design
CAP=[]
def cap(*a): CAP.append(a); return NEW(*a)
ED._slsqp_design=cap; import aquakin.integrate.discrimination as DD; DD._slsqp_design=cap
def bulk(lab,f,n):
    """The program of one call of the public function, searched from n random starts by both versions."""
    CAP.clear()
    try: f()
    except Exception as e: print(lab,"setup",type(e).__name__,str(e)[:120],flush=True); return
    program,x0,logd,sign,layout,window,mi,tol=CAP[0]; m=len(x0); done=0
    for k in range(n):
        u=rng.uniform(0,1,m); q=k%4
        for a,b in layout.time_slices or ():
            z=b-a; w=rng.dirichlet(np.ones(z+1))
            if q==1: w=w*10.**rng.uniform(-5,0,z+1); w/=w.sum()
            if q==2: w=np.r_[10.**rng.uniform(-6,-1,z),0.]; w[0]=max(0,1-10.**rng.uniform(-4,-.5)-w[1:].sum()); 
            u[a:b]=w[:z]*.999
        v,g=program(u)
        if not np.isfinite(float(v)) or (abs(float(v))<1e-300 and not logd): continue
        done+=1; D=[]
        for fn in (BASE,NEW):
            LOG.clear(); t=time.time()
            try: x,r=fn(program,u,logd,sign,layout,window,mi,tol); d=dict(value=float(program(x)[0]),success=bool(r.success),message=r.message,n_iter=int(r.nit))
            except Exception as e: d=dict(error=f"{type(e).__name__}: {str(e)[:150]}")
            D.append(dict(lab=lab,**d,x=np.asarray(x).tolist(),searches=len(LOG),nfev=sum(l[1] for l in LOG),status=[l[0] for l in LOG],dt=time.time()-t))
        outs[0].write(json.dumps(D[0])+"\n"); outs[1].write(json.dumps(D[1])+"\n")
    [o.flush() for o in outs]; print(lab,"starts",done,flush=True); jax.clear_caches()
import jax
outs=[open(f"{TAG}_{t}.jsonl","w") for t in ("dsbase","ds")]
def exp(t,a=1.,**k): return Experiment(jnp.array([a,0.]),jnp.asarray(t,float),sigma=.02,**k)
def starts(T,n,k): 
    if k%3==0: return np.sort(rng.uniform(0,T,n))
    if k%3==1: return np.sort(T-10**rng.uniform(-2,np.log10(T)-.1,n))
    return np.sort(np.minimum(10**rng.uniform(-2,np.log10(T),n),T))
br={rt:BatchReactor(ch,SC,settings=SolverSettings(rtol=rt)) for rt in (1e-6,1e-4)}
if "disc" in TAG:
    FX=R+"/tests/fixtures/"; A0=1.; TF=np.linspace(.2,2.,8); OBS=np.exp(-.3*TF)+.005*np.array([1,-1,.5,-.5,1,-1,.3,-.3]); C0=jnp.array([1.,0.])
    rs=[BatchReactor(aquakin.load_model_from_file(FX+n),SC,settings=SolverSettings(rtol=1e-6)) for n in ("simple_model.yaml","second_order_decay.yaml")]
    ms=[(r,replace(calibrate(r,C0,OBS,TF,["A_to_B.k"],laplace=False,observed_species=["A"],loss="nll",sigma=.01),posterior_cov=jnp.asarray([[c]]))) for r,c in zip(rs,(2e-5,4.6e-5))]
    e=lambda t,a=1.:Experiment(jnp.array([a,0.]),jnp.asarray(t,float),sigma=1.)
    for crit in ("buzzi_ferraris","hunter_reiner"):
        for T in (50.,1000.,10000.):
            o=lambda **k:DesignConfig(time_bounds=(0.,T),min_spacing=.01,**k)
            bulk(f"{crit} times T{T:g}",lambda:optimize_discrimination(*ms,e([2.,5.]),criterion=crit,design=o()),N)
        bulk(f"{crit} times+C0",lambda:optimize_discrimination(*ms,e([2.,5.]),criterion=crit,design=DesignConfig(time_bounds=(0.,1000.),initial_bounds={"A":(.1,3.)})),N)
        bulk(f"{crit} C0 only",lambda:optimize_discrimination(*ms,e([2.,5.]),criterion=crit,design=DesignConfig(optimize_times=False,initial_bounds={"A":(.1,3.)})),N//3)
        bulk(f"{crit} max_iter 5",lambda:optimize_discrimination(*ms,e([2.,5.]),criterion=crit,design=DesignConfig(time_bounds=(0.,1000.),max_iter=5)),N//2)
if "chain" in TAG:
    for crit in TAG.split("-")[1].split(","):
        for T in (15.,300.,3000.): bulk(f"{crit} times T{T:g}",lambda:optimize_experiment(br[1e-6],exp([1.,3.,8.]),F,criterion=crit,time_bounds=(0.,T),min_spacing=.01),N)
        bulk(f"{crit} times+C0",lambda:optimize_experiment(br[1e-6],exp([1.,3.,8.]),F,criterion=crit,time_bounds=(0.,300.),initial_bounds={"A":(.1,5.)}),N)
        bulk(f"{crit} loose rtol",lambda:optimize_experiment(br[1e-4],exp([1.,3.,8.]),F,criterion=crit,time_bounds=(0.,300.)),N)
        bulk(f"{crit} C0 only",lambda:optimize_experiment(br[1e-6],exp([1.,3.,8.]),F,criterion=crit,optimize_times=False,initial_bounds={"A":(.1,5.),"B":(0.,3.)}),N)
        bulk(f"{crit} C0 only two exp",lambda:optimize_experiment(br[1e-6],[exp([1.,3.,8.]),exp([2.,4.,6.],2.)],F,criterion=crit,optimize_times=False,initial_bounds={"A":(.1,5.)}),N//2)
        bulk(f"{crit} robust base",lambda:optimize_experiment(br[1e-6],exp([1.,3.,8.]),F,criterion=crit,base=[exp([1.,2.,3.])],param_draws=jnp.array([[.5,.12],[.4,.2],[.7,.08]]),time_bounds=(0.,300.)),N)
        for mi in (1,5): bulk(f"{crit} max_iter {mi}",lambda:optimize_experiment(br[1e-6],exp([1.,3.,8.]),F,criterion=crit,time_bounds=(0.,300.),max_iter=mi),N//2)
