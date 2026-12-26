import warnings,aquakin,numpy as np,jax.numpy as jnp,tempfile
from aquakin import *
from aquakin.plant import Plant,CSTRUnit
warnings.simplefilter("ignore"); print(aquakin.__file__)
F='/tmp/claude-0/s/258095737608/scratchpad/pr/main/tests/fixtures/'; t=np.array([1.,2,3,4])
z=aquakin.load_model_from_file(F+'zero_order_pair.yaml'); r=aquakin.BatchReactor(z,z.default_conditions()); FP=["r1.k1","r2.k2"]; C0=z.default_concentrations(); iB,iD=z.species_index["B"],z.species_index["D"]
# outputs: k1+u k2, and k1-u k2 with a much larger noise: correlation close to -1 with units u apart
for u in (1.,1e-7):
  for big in (.2,20.,2e4,None):
    fn=(lambda C,p:jnp.stack([C[iB]+u*C[iD],C[iB]-u*C[iD]])) if big else (lambda C,p:jnp.stack([C[iB]+u*C[iD]]))
    s1=.1; Y=np.column_stack([3*t,-1*t])[:, :2 if big else 1]
    f=aquakin.calibrate(r,C0,Y,t,FP,observation_fn=fn,loss="nll",sigma=np.array([s1,big] if big else [s1])*np.sqrt(t@t),transforms=dict.fromkeys(FP,"none"),laplace=True,initial_params=np.array([1.,2/u]))
    try:
        q=np.asarray(f.posterior_draws(z,20000,seed=2)); a,b=q[:,0],u*q[:,1]
        print(f"u={u:g} second noise {big}: sd(k1+u k2) GOT {(a+b).std():.4g} RIGHT {s1}; sd(k1-u k2) GOT {(a-b).std():.4g} RIGHT {big or 'none (not known)'}; std reported {f.params_named_std}")
        if big in (.2,20.,None):
            s=sample_posterior(f,r); a,b=s.params_named[FP[0]],u*s.params_named[FP[1]]; print(f"     sampler: {(a+b).std():.4g} {(a-b).std():.4g} rhat {[round(v,3) for v in s.r_hat.values()]}",flush=True)
    except Exception as e: print("u",u,big,type(e).__name__,str(e)[:200])
# sigma estimated: draws' spread is Student-like; decay, saved and loaded; plant
m=aquakin.load_model_from_file(F+'simple_model.yaml'); R=aquakin.BatchReactor(m,m.default_conditions()); T=np.linspace(1,12,12); D=(np.exp(-.1*T)+.05*np.random.default_rng(1).normal(size=12))[:,None]
f=aquakin.calibrate(R,[1.,0.],D,T,["A_to_B.k"],observed_species=["A"],loss="nll",sigma="estimate",transforms={"A_to_B.k":"none"},laplace=True); lo,hi=f.intervals()["A_to_B.k"]
q=np.asarray(f.posterior_draws(m,40000,seed=0))[:,0]; print("sigma est: 2.5/97.5 % of draws",np.quantile(q,[.025,.975]),"intervals()",(lo,hi))
d=tempfile.mkdtemp(dir="."); f.save(d,m) if "network" in str(f.save.__doc__) else f.save(d); g=aquakin.load_calibration(d)
print("loaded: same draws",np.array_equal(np.asarray(g.posterior_draws(m,50,seed=4)),np.asarray(f.posterior_draws(m,50,seed=4))))
p=Plant("b",time_unit="s"); p.add_unit(CSTRUnit(name="t",model=m,volume=1.,input_port_names=["in"],conditions={"T":293.15})); p.add_influent("f",m.influent({"A":0.},Q=0.),to="t.in"); n="simple_decay.A_to_B.k"
h=p.calibrate(D,T,[n],target="t",observed_channels=["A"],loss="nll",sigma="estimate",transforms={n:"none"},laplace=True,y0=p.initial_state({"t":np.array([1.,0.])})); print("plant std",h.params_named_std,"reactor",f.params_named_std)
try: q=np.asarray(p.posterior_draws(h,4000,seed=0)) if hasattr(p,"posterior_draws") else np.asarray(h.posterior_draws(p,4000,seed=0)); j=p.parameter_index(n); print("plant draws 2.5/97.5",np.quantile(q[:,j],[.025,.975]))
except Exception as e: print("plant draws",type(e).__name__,str(e)[:200])
