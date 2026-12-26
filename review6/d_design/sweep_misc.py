from common import *
import warnings
from aquakin.plant import *
def chk(nm,g,r,tol=1e-4):
    g=np.asarray(g,float);r=np.asarray(r,float); s=np.nanmax(np.abs(r)); e=np.abs(g-r).max()/s; print(f"{nm:80s} {e:.1e}", "BAD" if not e<=tol else "",flush=True)
m=load(CHAIN); order=[m.param_index[n] for n in NAMES]; R=tight(m); C0=np.array([1.,.2,.1]); p0=np.array([.3,.12,.2]); pj=np.zeros(3); pj[order]=p0
rng=np.random.default_rng(2)
# (i) rank_experiments vs each own Fisher, one draw set incl free_ic and priors
R2=tight(m,300.)
f1=lambda C,p: C[0]*C[1]; f2=lambda C,p: jnp.array([C[0]+C[2]])
cand=[]
for i in range(10):
    n=rng.integers(3,5); t=np.sort(rng.uniform(.5,25,n)); u=rng.choice([None,"min"]); k=rng.integers(3)
    kw=[dict(observed_species=["A","B"]),dict(observation_fn=f1),dict(observation_fn=f2)][k]
    mask=np.ones((n,[2,1,1][k]),bool); mask[i%n]=rng.random()<.5; 
    cand.append(aquakin.Experiment(jnp.asarray(rng.uniform(.2,2,3)),jnp.asarray(t/60 if u else t),[.01,.03][i%2],time_unit=u,reactor=[None,R2][i%3==0],mask=mask if i%2 else None,**kw))
base=[aquakin.Experiment(jnp.asarray(C0),jnp.array([1.,5.,9.]),.05,observed_species=["C"])]
dr=np.stack([pj,pj*1.2]); ic=aquakin.FreeICConfig(["A"],prior_log_std=.5); free=["r1.k1","r3.s"]
for c in("D","A","E","modified_E"):
    kw=dict(free_ic=ic,priors=aquakin.PriorConfig())
    rk=aquakin.rank_experiments(R,cand,free,base=base,criterion=c,subset=free,param_draws=jnp.asarray(dr),**kw); g={x.index:x.value for x in rk}; im={x.index:x.improvement for x in rk}
    cr=lambda ex:np.mean([aquakin.design_criterion(aquakin.fisher_information(R,ex,free,params=jnp.asarray(d),**kw),c,subset=free) for d in dr])
    ref=[cr(base+[x]) for x in cand]; b=cr(base); sg=1 if c in "DE" else -1
    chk("rank_experiments "+c,[g[i] for i in range(10)],ref); chk("   improvement",[im[i] for i in range(10)],[sg*(v-b) for v in ref])
# (a) CRB vs Laplace noise-free
t=np.linspace(1,20,8); Y=chain_ref(*p0,C0,293.15,t).real[:,:2]
Yn=Y.copy(); Yn[2,1]=np.nan
for lab,kw in (("scalar",.02),("per ch",jnp.array([.02,.03])),("full",jnp.asarray(rng.uniform(.01,.05,Y.shape)))):
    fit=aquakin.calibrate(R,jnp.asarray(C0),jnp.asarray(Yn),jnp.asarray(t),NAMES,observed_species=["A","B"],loss="nll",sigma=kw,params=jnp.asarray(pj),free_ic=aquakin.FreeICConfig(["A"]),laplace=aquakin.LaplaceConfig(include_ic=True),optimizer=aquakin.OptimizerConfig(n_starts=1))
    F=aquakin.fisher_information(R,aquakin.Experiment(jnp.asarray(C0),jnp.asarray(t),kw,observed_species=["A","B"],mask=~np.isnan(Yn)),NAMES,params=jnp.asarray(pj),free_ic=aquakin.FreeICConfig(["A"]))
    chk("CRB vs Laplace joint cov "+lab,fit.joint_cov,F.covariance(),1e-3)
    chk("   std",[fit.params_named_std[n] for n in NAMES],[F.std()[n] for n in NAMES],1e-3)
    a=aquakin.identifiability(fit).std; chk("   identifiability(fit)",list(a.values()),list(F.std().values()),1e-3)
# (f) local sensitivity
q=lambda k1,k2,s,T: (chain_ref(k1,k2,s,C0,T,[7.])[0]@np.array([0,1,.5]))
for md in("reverse","forward"):
    s=aquakin.sensitivity(R,jnp.asarray(C0),params=jnp.asarray(pj),output_fn=lambda so: so.C[-1,1]+.5*so.C[-1,2],t_span=(0.,7.),diff=aquakin.DifferentiationConfig(mode=md))
    r=np.zeros(3)
    for i in range(3): z=p0.astype(complex); z[i]+=1e-20j; r[order[i]]=q(*z,293.15).imag/1e-20
    chk("sensitivity params "+md,s.doutput_dparams,r); chk("  T",s.doutput_dconditions["T"],[q(*p0,293.15+1e-20j).imag/1e-20]); chk("  elast",s.elasticities(),r*pj/q(*p0,293.15).real)
# (j) from_fn
T=np.array([1.,2.,5.]); fn=lambda th: th[1]*jnp.exp(-th[0]*jnp.asarray(T))[:,None]*jnp.array([1.,2.])
th=np.array([.3,.4]); base_=np.exp(-.3*T)[:,None]*np.array([1,2.]); 
dl=np.stack([np.broadcast_to(-T[:,None]*.3,(3,2)),np.full((3,2),1-.4)],-1); 
sg=np.array([.1,np.inf]); 
for md in("forward","reverse","auto"):
    F,g=aquakin.fisher_information_from_fn(fn,th,names=["k","a"],sigma=sg,noise="lognormal",transforms={"k":"positive_log","a":"logit"},groups=["x","y","x"],mode=md)
    J=(dl/sg[:,None]).reshape(-1,2); chk("from_fn lognormal "+md,F.matrix,J.T@J,1e-9); Jx=(dl/sg[:,None])[[0,2]].reshape(-1,2); chk("  group",g["x"].matrix,Jx.T@Jx,1e-9)
# (d) identifiability full vs truth at ill conditioning (mpmath)
import mpmath as mp; mp.mp.dps=60
for eps in(1e-3,1e-5,1e-6,1e-7):
    A=rng.normal(size=(12,3)); A[:,2]=A[:,1]*2+eps*A[:,2]; A=A*[1,1e-4,1e5]
    M=mp.matrix(A.tolist()); cov=(M.T*M)**-1; ref=[float(mp.sqrt(cov[i,i])) for i in range(3)]
    F=aquakin.FisherInformation(matrix=A.T@A,names=list("abc"),transforms=["none"]*3,values=dict(a=1.,b=1.,c=1.),jacobian=A)
    fu=aquakin.identifiability(F,bound="full"); co=aquakin.identifiability(F)
    print(eps,"full/true",np.array(list(fu.std.values()))/ref,"cond/true",np.array(list(co.std.values()))/ref,"load",{k:round(v,3) for k,v in co.directions[0].loadings.items()},"corr bc",fu.correlation[1,2], co.correlation[1,2],"gamma",co.collinearity_index(["b","c"]))
