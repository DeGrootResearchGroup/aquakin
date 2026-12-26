from common import *
from aquakin.study import run_study, study_results, read_results, study_charts
from aquakin.mcp.charts import chart
import jax.numpy as jnp
FX=Path("/home/user/aquakin/tests/fixtures")
def reactor_sigma():
    f=B/"work"/"p5"; shutil.rmtree(f,ignore_errors=True); (f/"models").mkdir(parents=True); shutil.copy(FX/"simple_model.yaml",f/"models/simple_decay.yaml")
    m=aquakin.load_model_from_file(f/"models/simple_decay.yaml"); r=aquakin.BatchReactor(m,m.default_conditions())
    t=np.linspace(1,12,8); A0=2e-3; rng=np.random.default_rng(0)
    mM=1e3*A0*np.exp(-.15*t)+rng.normal(0,.05,8)     # mmol/L, noise 0.05 mmol/L
    s={"kind":"calibrate","reactor":{"model":"../../models/simple_decay.yaml"},"experiments":[{"data":"run1.csv","initial":{"A":A0,"B":0.}}],"observed":["A"],"free":["A_to_B.k"],"sigma":0.05,"laplace":True}
    d=study(f,"mM",s); (d/"run1.csv").write_text("t [s],A [mmol/L]\n"+"\n".join(f"{a},{b}" for a,b in zip(t.tolist(),mM.tolist()))); run_study(d); q=study_results(d)["summary"]
    print("study sigma=0.05, data mmol/L:",q["fitted"],q["std"],q["interval_95"])
    x=aquakin.calibrate(r,m.concentrations({"A":A0,"B":0.}),mM[:,None],t,["A_to_B.k"],observed_species=["A"],observation_units={"A":"mmol/L"},loss="nll",sigma=.05,laplace=True)
    print("python observation_units, sigma=0.05:",x.params_named["A_to_B.k"],x.params_named_std)
    k=.15; J=1e3*A0*t*np.exp(-x.params_named["A_to_B.k"]*t); print("hand: std k =",.05/np.sqrt((J**2).sum()))
    # two channels, both headed: weights
    d=study(f,"prof",{**{k:v for k,v in s.items() if k!="laplace"},"kind":"profile","profile":"A_to_B.k","grid":[.05,.1,.12,.14,.15,.16,.18,.2,.3]}); shutil.copy(f/"studies/mM/run1.csv",d/"run1.csv"); run_study(d); print("profile",study_results(d)["summary"],study_results(d)["table"]["delta_loss"])
def sweep_above():
    t=np.arange(0,4.0001,1/24); Q=20000*(1+.4*np.sin(2*np.pi*t)); snh=30*(1+.3*np.cos(2*np.pi*t))
    f=project("p5b",t,Q,snh,V=6000.)
    d=study(f,"sw",{"kind":"scenarios","sweep":{"tank.T":[283.15,293.15]} if False else {"asm1_local.muH":[3.,5.,6.]},"time":{"t_span":[0,3],"t_eval":{"start":0,"stop":3,"num":145}},"streams":["effluent"],"limits":[dict(stream="effluent",channel="SNH",max=30.,basis="time_above",allowed=.1)]})
    run_study(d); c=study_results(d); print({k:(v["limit_1"],v["limit_1.passed"]) for k,v in c["comparison"].items()},c["units"]["limit_1"])
    print(chart(str(d),which=["limit_1"]).summary)
for fn in (reactor_sigma,sweep_above): probe(fn)
