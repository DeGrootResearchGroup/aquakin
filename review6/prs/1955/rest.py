import warnings,aquakin,numpy as np,jax.numpy as jnp,tempfile
from aquakin import *
from aquakin.plant import Plant,CSTRUnit
warnings.simplefilter("ignore"); print(aquakin.__file__)
F='/tmp/claude-0/s/258095737608/scratchpad/pr/main/tests/fixtures/'; t=np.array([1.,2,3,4])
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
