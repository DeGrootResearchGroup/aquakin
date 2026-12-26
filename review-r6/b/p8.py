from common import *
from aquakin.study import *
from aquakin.study import run_study, study_results, read_results, check_study, freeze_study, study_mass_balance
from aquakin import Experiment, fisher_information, optimize_experiment, calibrate, BatchReactor, IntegratorConfig, SolverSettings
from aquakin.utils.result_files import write_trajectory
import jax.numpy as jnp
f=B/"work"/"p7"; shutil.rmtree(f,ignore_errors=True); (f/"models").mkdir(parents=True)
FX=Path("/home/user/aquakin/tests/fixtures"); shutil.copy(FX/"two_rate_decay.yaml",f/"models/m.yaml")
m=aquakin.load_model_from_file(f/"models/m.yaml"); print(m.species,m.parameters,m.time_unit,m.species_units,m.conditions if hasattr(m,"conditions") else "")
SP=m.species; FREE=list(m.parameters)[:1]; obs=[SP[0]]
R={"model":"../../models/m.yaml","integrator":{"rtol":1e-9,"atol":1e-12}}
r=BatchReactor(m,m.default_conditions(),settings=SolverSettings(integrator=IntegratorConfig(),rtol=1e-9,atol=1e-12))
def fish():
    d=study(f,"fi",{"kind":"fisher","reactor":R,"experiments":[{"initial":{SP[0]:2.0}},{"initial":{SP[0]:.5},"t_obs":[.02,.05]}],"observed":list(SP[:2]),"free":FREE,"sigma":[.01,.05],"t_obs":[.01,.05,.1],"time_unit":"min","transforms":{FREE[0]:"none"}}); run_study(d); q=study_results(d); 
    x=fisher_information(r,[Experiment(m.concentrations({SP[0]:2.}),t_obs=jnp.array([.6,3.,6.]),sigma=np.array([.01,.05]),observed_species=list(SP[:2])),Experiment(m.concentrations({SP[0]:.5}),t_obs=jnp.array([1.2,3.]),sigma=np.array([.01,.05]),observed_species=list(SP[:2]))],FREE,transforms={FREE[0]:"none"})
    print(np.array(q["matrix"]["rows"]),np.asarray(x.matrix),q["summary"]["std"],x.std())
def desi():
    s={"kind":"design","reactor":R,"experiments":[{"initial":{SP[0]:1.0},"t_obs":[.02,.05,.1]}],"base_experiments":[{"initial":{SP[0]:1.},"t_obs":[.01,.03]}],"observed":list(SP[:2]),"free":FREE,"sigma":.02,"time_unit":"min","time_bounds":[.005,1.],"min_spacing":.01,"initial_bounds":{SP[0]:[.5,3.]}}
    d=study(f,"de",s); run_study(d); q=study_results(d)["summary"]; print(q)
    E=[Experiment(m.concentrations({SP[0]:e["initial"][SP[0]]}),t_obs=jnp.array(e["t_obs"])*60,sigma=.02,observed_species=list(SP[:2])) for e in q["experiments"]]+[Experiment(m.concentrations({SP[0]:1.}),t_obs=jnp.array([.6,1.8]),sigma=.02,observed_species=list(SP[:2]))]
    x=fisher_information(r,E,FREE); print("check std",x.std(),"logdet",np.linalg.slogdet(np.asarray(x.matrix)))
    d2=study(f,"fi2",{"kind":"fisher","reactor":R,"experiments":q["experiments"]+s["base_experiments"],"observed":s["observed"],"free":FREE,"sigma":.02,"time_unit":"min"}); run_study(d2); print(study_results(d2)["summary"]["std"],study_results(d2)["summary"]["criteria"])
def cal():
    true=m.parameter_values({k:v*1.3 for k,v in zip(FREE,[float(m.default_parameters()[m.param_index[k]]) for k in FREE])})
    rng=np.random.default_rng(2); D=[]
    for A,t in ((1.,np.linspace(0,8,9)),(2.,np.array([1.,2,2,5,9]))):
        c=np.asarray(r.solve(m.concentrations({SP[0]:A}),(0.,float(t[-1])),t_eval=jnp.array(np.unique(t)),params=true).C); c=c[np.searchsorted(np.unique(t),t)][:,:2]+rng.normal(0,.01,(t.size,2)); D.append((A,t,c))
    s={"kind":"calibrate","reactor":R,"experiments":[{"data":"r1.csv","initial":{SP[0]:1.}},{"data":"r2.csv","initial":{SP[0]:2.}}],"observed":list(SP[:2]),"free":FREE,"sigma":[.01,.01],"laplace":True,"time_unit":"min"}
    d=study(f,"cal",s)
    for n,(A,t,c) in zip(("r1.csv","r2.csv"),D): write_trajectory(d/n,t/60,{SP[1]:c[:,1],SP[0]:c[:,0]})
    try: run_study(d)
    except Exception as e: print(type(e),e); D[1]=(D[1][0],np.array([1.,2,3,5,9]),D[1][2]); write_trajectory(d/"r2.csv",D[1][1]/60,{SP[1]:D[1][2][:,1],SP[0]:D[1][2][:,0]}); run_study(d)
    q=study_results(d)["summary"]; print(q["fitted"],q["std"],q["units"])
    x=calibrate(r,[m.concentrations({SP[0]:A}) for A,_,_ in D],[c for *_,c in D],[t for _,t,_ in D],FREE,observed_species=list(SP[:2]),loss="nll",sigma=np.array([.01,.01]),laplace=True); print({k:x.params_named[k] for k in FREE},x.params_named_std)
    ff=read_results(d,"fitted"); dd=read_results(d,"data"); print(ff["t"][:4],{k:v[:4] for k,v in ff["columns"].items()},ff["units"],ff["time_unit"],{k:v[:4] for k,v in dd["columns"].items()})
    p=study(f,"post",{"kind":"posterior","fit":"cal","n_chains":2,"n_draws":300,"n_warmup":200}); run_study(p); print(study_results(p)["summary"]["parameters"])
def hours():
    d=B/"work/p2/studies/sim"
    for w in ((7,14),(14,28)): r_=read_results(d,"streams",columns=["effluent.SNH"],t=w); print(w,r_["t"][0],r_["t"][-1],r_["rows"])
for fn in (fish,desi): probe(fn)
def flow_sigma():
    g=B/"work"/"p3"; s=yaml.safe_load((g/"studies/cal/study.yaml").read_text())["study"]
    d=g/"studies/cal_s"; shutil.rmtree(d,ignore_errors=True); d.mkdir(); (d/"study.yaml").write_text(yaml.safe_dump({"study":{**s,"sigma":[.1,.003]}})); shutil.copy(g/"studies/cal_u/obs.csv",d); print((d/"obs.csv").read_text()[:120])
    run_study(d); q=study_results(d)["summary"]; print("header kg/m3, sigma COD 0.003 kg/m3:",q["fitted"],q["std"],q["interval_95"]); q=study_results(g/"studies/cal")["summary"]; print("same data g/m3, sigma 3 g/m3:",q["fitted"],q["std"],q["interval_95"])
probe(flow_sigma)
