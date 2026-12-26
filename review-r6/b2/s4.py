from common import *
from aquakin.study import *
from aquakin.study import read_results, run_study, study_results, study_mass_balance, check_study
from aquakin.plant import PlantObservable, plant_fisher_information, plant_rank_sensor_sets, SensorSet, calibrate_plant, plant_profile_likelihood
from aquakin import PriorConfig, OptimizerConfig
f=B/"work"/"dk"; shutil.rmtree(f,ignore_errors=True); (f/"models").mkdir(parents=True)
(f/"models/decay.yaml").write_text("""model:
  name: decay
  version: "1.0"
  description: "A to B."
  references: []
species:
  - {name: A, description: a, units: mol/L, default_concentration: 0.0}
  - {name: B, description: b, units: mol/L, default_concentration: 0.0}
conditions:
  - {name: T, description: t, units: K, default: 293.15}
reactions:
  - name: r
    description: d
    rate: "k1 * [A]"
    parameters:
      k1: {value: 1.0e-4, units: s-1, bounds: [1.0e-5, 1.0e-3], prior: {mean: 8.0e-5, std: 1.0e-5}}
    stoichiometry: {A: -1, B: 1}
  - name: r2
    description: d
    rate: "k2 * [B]"
    parameters:
      k2: {value: 3.0e-5, units: s-1, bounds: [1.0e-6, 1.0e-3]}
    stoichiometry: {B: -1}
""")
m=aquakin.load_model_from_file(f/"models/decay.yaml"); print(m.time_unit,m.parameters)
p=Plant("d",time_unit="h"); p.add_unit(CSTRUnit("tank",m,100.,["in"],conditions={"T":293.15}))
p.add_influent("feed",InfluentSeries.constant(m,Q=20.*0+20./3600,A=2e-3),to="tank.in"); p.register_stream("out.a","tank.out") if False else p.register_stream("eff","tank.out"); p.to_spec(f/"flowsheet.yaml")
print((f/"flowsheet.yaml").read_text()[-520:])
q=p; K=["decay.r.k1","decay.r2.k2"]; print(p.parameter_names()[:4])
# closed form: dA/dt = D(Ain-A)-k1 A, D=0.2/h
D=.2; k1=1.3e-4*3600; k2=2e-5*3600
def exact(t,k1=k1,k2=k2):
    a=D*2e-3/(D+k1); A=a*(1-np.exp(-(D+k1)*t)); # B
    from scipy.integrate import solve_ivp
    s=solve_ivp(lambda t,y:[D*(2e-3-y[0])-k1*y[0],k1*y[0]-(D+k2)*y[1]],(0,max(t)),[0,0],t_eval=t,rtol=1e-11,atol=1e-16); return s.y.T
TH=np.array([1.,2,4,6,8,12,18,24]); rng=np.random.default_rng(3)
OBS=[{"stream":"eff","channels":["A","B"]}]; S0={"observables":OBS,"free":K,"sigma":[2e-5,1e-5]}
Y=exact(TH)+rng.normal(0,1,(8,2))*np.array([2e-5,1e-5])
def sim():
    d=study(f,"s",{"kind":"simulate","time":{"t_span":[0,24],"t_eval":TH.tolist()},"streams":["eff"],"parameters":dict(zip(K,(1.3e-4,2e-5))),"integrator":{"rtol":1e-9,"atol":1e-14}}); run_study(d); r=read_results(d,"streams"); print("vs exact",np.abs(np.stack([r["columns"]["eff.A"],r["columns"]["eff.B"]],1)/exact(TH)-1).max(),r["columns"]["eff.Q"][0],r["units"],r["time_unit"])
    print(read_results(d,"streams",columns=["eff.A"],stats=True)["streams"] if "streams" in read_results(d,"streams",columns=["eff.A"],stats=True) else "no load stats")
def fits():
    head="t [d],eff.B [mmol/L],eff.A\n"+"\n".join(f"{t/24!r},{y[1]*1e3!r},{y[0]!r}" for t,y in zip(TH.tolist(),Y.tolist()))
    head2=head.replace(",1.",",1.")
    kw=dict(observables=[PlantObservable("eff",("A","B"))],t_span=(0,24),loss="nll",sigma=np.array([2e-5,1e-5]))
    for name,extra,py in (("plain",{},{}),("prior",{"use_priors":True},{"priors":PriorConfig()}),("logit",{"transforms":{K[0]:"logit"}},{"transforms":{K[0]:"logit"}}),("est",{"estimate_sigma":True,"sigma":None},{"sigma":"estimate"})):
        s={"kind":"calibrate",**S0,"data":"d.csv","laplace":True,**extra}; s={k:v for k,v in s.items() if v is not None}
        d=study(f,"c_"+name,s); (d/"d.csv").write_text(head); run_study(d); q=study_results(d)["summary"]
        x=calibrate_plant(p,Y,TH,K,laplace=True,**{**kw,"priors":PriorConfig(use_model=False),**py})
        print(name,q["fitted"],q["std"],[k for k in q]); print("   py",{k:x.params_named[k] for k in K},x.params_named_std, x.sigma if hasattr(x,"sigma") else "")
        pd=study(f,"p_"+name,{**{k:v for k,v in s.items() if k!="laplace"},"kind":"profile","profile":K[0],"grid":np.linspace(1e-4,1.6e-4,13).tolist()}); (pd/"d.csv").write_text(head); run_study(pd); r=study_results(pd); y=plant_profile_likelihood(p,Y,TH,K,grid=np.linspace(1e-4,1.6e-4,13),profile_param=K[0],**{**kw,"priors":PriorConfig(use_model=False),**py}); print("   prof",r["summary"],y.ci,y.delta)
        po=study(f,"o_"+name,{"kind":"posterior","fit":"c_"+name,"n_chains":2,"n_draws":400,"n_warmup":200,"prior_space":"physical"}); run_study(po); z=study_results(po)["summary"]; print("   post",{k:(v["mean"],v["std"],v["rhat"] if "rhat" in v else "") for k,v in z["parameters"].items()})
def fish():
    for mode in ("forward","reverse"):
        d=study(f,"f_"+mode,{"kind":"fisher",**S0,"t_obs":(TH*60).tolist(),"time_unit":"min","t_span":[0,1440],"relative_sigma":False,"sensitivity":mode,"transforms":{K[0]:"logit",K[1]:"none"},"integrator":{"rtol":1e-9,"atol":1e-13}}); run_study(d); r=study_results(d)["summary"]; print(mode,r)
    # finite difference by hand
    h=1e-4; pk=(1e-4*3600,3e-5*3600); J=[]
    for i in range(2):
        u=list(pk);l=list(pk);u[i]*=1+h;l[i]*=1-h; J.append(((exact(TH,*u)-exact(TH,*l))/(2*h*pk[i]/3600)/np.array([2e-5,1e-5])).ravel())
    J=np.array(J); print("hand std",np.sqrt(np.diag(np.linalg.inv(J@J.T))))
    d=study(f,"rk",{"kind":"rank","free":K,"criterion":"D","t_obs":TH.tolist(),"candidates":[{"name":"1","observables":[{"stream":"eff","channels":["A"]}],"sigma":2e-5},{"name":"2","observables":[{"stream":"eff","channels":["B"]}],"sigma":.05,"relative_sigma":True,"sigma_floor":1e-6}],"base":{"name":"b","observables":[{"stream":"eff","channels":["B"]}],"sigma":1e-5},"integrator":{"dtmax":1.0}}); run_study(d); print(study_results(d)["table"])
    x=plant_rank_sensor_sets(p,[SensorSet([PlantObservable("eff",("A",))],sigma=2e-5),SensorSet([PlantObservable("eff",("B",))],sigma=.05,relative_sigma=True,sigma_floor=1e-6)],TH,K,base=SensorSet([PlantObservable("eff",("B",))],sigma=1e-5),criterion="D",t_span=(0,24)); print([(c.index,c.value,c.improvement) for c in x])
for fn in (sim,fish,fits): probe(fn)
