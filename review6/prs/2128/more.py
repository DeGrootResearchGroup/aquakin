"""k of A->B on its bound: sigma estimated, a free pool, a prior, a plant, the refusal; against a 2-D grid of the exact density."""
import sys,warnings,aquakin,numpy as np,jax.numpy as jnp
from aquakin import OptimizerConfig,SamplerConfig,sample_posterior,FreeICConfig,PriorConfig
from aquakin.plant import Plant,CSTRUnit
warnings.simplefilter("ignore"); print(aquakin.__file__)
F='/tmp/claude-0/s/258095737608/scratchpad/pr/main/tests/fixtures/'
m=aquakin.load_model_from_file(F+'simple_model.yaml'); r=aquakin.BatchReactor(m,m.default_conditions()); T=np.linspace(1,12,12); K="A_to_B.k"
D=np.exp(-.1*T)+.05*np.random.default_rng(1).normal(size=12); B=(.12,1.)
def grid(sig,pool,tr):
    x=np.linspace(np.log(.12),np.log(.4),3001) if tr=="positive_log" else np.linspace(.12,.4,3001); k=np.exp(x) if tr=="positive_log" else x
    a=np.linspace(np.log(.6),np.log(1.8),801) if pool else np.zeros(1)
    A=np.exp(a)[None,:,None]; S=((A*np.exp(-k[:,None,None]*T)-D)**2).sum(-1)
    lp=-.5*S/sig**2 if sig!="estimate" else -6*np.log(S)
    p=np.exp(lp-lp.max()); q=lambda pp,xx:np.interp([.05,.5,.95],np.cumsum(pp)/pp.sum(),xx); return q(p.sum(1),k), (q(p.sum(0),np.exp(a)) if pool else None)
def show(l,s,R):
    k=next(iter(s.params_named)); print(f"{l:34s} k GOT {np.round(np.quantile(s.params_named[k],[.05,.5,.95]),4)} RIGHT {np.round(R[0],4)} rhat {[round(v,3) for v in s.r_hat.values()]} ess {[round(v) for v in s.ess_bulk.values()]}",end=" ")
    if s.ic_draws: print("A0 GOT",np.round(np.quantile(list(s.ic_draws[0].values())[0],[.05,.5,.95]),4),"RIGHT",np.round(R[1],4),end="")
    print(flush=True)
for tr in ("none","positive_log"):
  for sig in (.05,"estimate"):
    for pool in (0,1):
      l=f"{tr} sigma {sig} pool {pool}"
      try:
        fit=aquakin.calibrate(r,[1.,0.],D[:,None],T,[K],observed_species=["A"],loss="nll",sigma=sig,transforms={K:tr},laplace=aquakin.LaplaceConfig(include_ic=bool(pool)),optimizer=OptimizerConfig(bounds={K:B}),free_ic=FreeICConfig(["A"],bounds=(.6,1.8)) if pool else None)
        if not fit.at_bound: print(l,"not on bound",fit.params_named)
        show(l,sample_posterior(fit,r),grid(sig,pool,tr))
      except Exception as e: print(l,type(e).__name__,str(e)[:250],flush=True)
p=Plant("b",time_unit="s"); p.add_unit(CSTRUnit(name="t",model=m,volume=1.,input_port_names=["in"],conditions={"T":293.15})); p.add_influent("f",m.influent({"A":0.},Q=0.),to="t.in")
n="simple_decay."+K
try:
    fit=p.calibrate(D[:,None],T,[n],target="t",observed_channels=["A"],loss="nll",sigma=.05,transforms={n:"none"},laplace=True,optimizer=OptimizerConfig(bounds={n:B}),y0=p.initial_state({"t":np.array([1.,0.])}))
    show("plant on bound "+str(fit.at_bound),p.sample_posterior(fit,config=SamplerConfig(n_draws=500,n_warmup=250)),grid(.05,0,"none"))
except Exception as e: print("plant",type(e).__name__,str(e)[:300])
# refusal: k2 not seen
z=aquakin.load_model_from_file(F+'zero_order_pair.yaml'); rz=aquakin.BatchReactor(z,z.default_conditions()); t=np.array([1.,2,3,4])
for l,fp,b in [("k2 unseen, on its lower bound",["r2.k2"],{"r2.k2":(2.,3.)}),("k2 unseen, inside",["r2.k2"],{"r2.k2":(1.,3.)}),("k2 unseen on bound beside k1 seen",["r1.k1","r2.k2"],{"r2.k2":(2.,3.)}),("k2 unseen on bound beside k1 on bound",["r1.k1","r2.k2"],{"r1.k1":(1.2,3.),"r2.k2":(2.,3.)})]:
    try:
        f=aquakin.calibrate(rz,z.default_concentrations(),t[:,None],t,fp,observed_species=["B"],loss="nll",sigma=.5,transforms=dict.fromkeys(fp,"none"),laplace=True,optimizer=OptimizerConfig(bounds=b))
        s=sample_posterior(f,rz); print(l,f.at_bound,"k2 q",np.round(np.quantile(s.params_named["r2.k2"],[.05,.5,.95]),3),"rhat",s.r_hat)
    except Exception as e: print(l,type(e).__name__,str(e)[:260],flush=True)
