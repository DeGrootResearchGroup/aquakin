from common import *
from aquakin.study import *
from aquakin.study import run_study, study_results, read_results, check_study
from aquakin.plant import PlantObservable, plant_fisher_information, plant_rank_sensor_sets, SensorSet, calibrate_plant, plant_profile_likelihood
from aquakin import OptimizerConfig, PriorConfig
from aquakin.utils.result_files import write_trajectory
t=np.arange(0,2.0001,1/24); Q=2000*(1+.4*np.sin(2*np.pi*t)); snh=30*(1+.3*np.cos(2*np.pi*t))
f=project("p3",t,Q,snh,V=1000.)
FREE=["asm1_local.muH","asm1_local.bH"]; M="asm1_local"
OBS=[{"stream":"effluent","channels":["SNH","COD"]}]; PO=[PlantObservable("effluent",("SNH","COD"))]
def rel(a,b): a,b=np.asarray(a,float),np.asarray(b,float); return float(np.nanmax(np.abs(a-b)/np.maximum(np.abs(b),1e-30)))
def fresh():
    p=Plant.from_spec(f/"flowsheet.yaml"); return p,p.parameter_values({M+".KS":15.0})
def fisher():
    for mode in ("forward","reverse"):
        s={"kind":"fisher","free":FREE,"observables":OBS,"t_obs":[6,12,24,36],"time_unit":"h","sigma":[0.1,0.05],"relative_sigma":True,"sigma_floor":0.5,"parameters":{M+".KS":15.0},"transforms":{FREE[0]:"none"},"sensitivity":mode}
        d=study(f,"fi_"+mode,s); run_study(d); r=study_results(d)
        p,prm=fresh()
        x=plant_fisher_information(p,PO,np.array([6.,12,24,36]),FREE,sigma=np.array([.1,.05]),relative_sigma=True,sigma_floor=.5,t_span=(0,36),params=prm,time_unit="h",transforms={FREE[0]:"none"},mode=mode)
        print(mode,rel(r["matrix"]["rows"],x.matrix), r["summary"]["std"],x.std(), r["summary"]["transforms"], r["summary"]["values"])
def rank():
    c=[{"name":"a","observables":[{"stream":"effluent","channels":["SNH"]}],"sigma":0.1,"relative_sigma":True,"sigma_floor":.2},{"name":"b","observables":[{"stream":"effluent","channels":["COD"]}],"sigma":5.0},{"name":"c","observables":OBS,"sigma":[1.,20.]}]
    d=study(f,"rk",{"kind":"rank","free":FREE,"candidates":c,"t_obs":[.25,.5,1,1.5],"criterion":"A"}); run_study(d); r=study_results(d); print(r["table"],r["criterion"])
    p,_=fresh()
    x=plant_rank_sensor_sets(p,[SensorSet([PlantObservable("effluent",("SNH",))],sigma=.1,relative_sigma=True,sigma_floor=.2,name="a"),SensorSet([PlantObservable("effluent",("COD",))],sigma=5.,name="b"),SensorSet(PO,sigma=np.array([1.,20.]),name="c")],np.array([.25,.5,1,1.5]),FREE,criterion="A",t_span=(0,1.5))
    print([(c.index,c.value,c.improvement) for c in x])
def calib():
    p,prm=fresh(); true=p.parameter_values({M+".KS":15.0,FREE[0]:7.,FREE[1]:.4})
    to=np.array([3.,6,12,18,24,30,36,42]); sol=p.solve((0,42),t_eval=to,params=true,time_unit="h")
    s=p.stream(sol,"effluent"); m=s.model; rng=np.random.default_rng(1)
    nh=np.asarray(s.C)[:,m.species_index["SNH"]]+rng.normal(0,.1,8); cod=np.asarray(p.stream(sol,"effluent").C)@np.asarray(m.composition_matrix(["COD"]))[:,0] if hasattr(m,"composition_matrix") else None
    r=None
    st=study(f,"mk",{"kind":"simulate","time":{"t_span":[0,42],"t_eval":[float(x) for x in to],"time_unit":"h"},"parameters":{M+".KS":15.0,FREE[0]:7.,FREE[1]:.4},"observables":OBS}); run_study(st); cod=np.array(read_results(st,"measured")["columns"]["effluent.COD"])+rng.normal(0,3,8)
    base={"kind":"calibrate","free":FREE,"observables":OBS,"data":"obs.csv","time_unit":"h","sigma":[0.1,3.0],"parameters":{M+".KS":15.0},"laplace":True}
    d=study(f,"cal",base); write_trajectory(d/"obs.csv",to,{"effluent.COD":cod,"effluent.SNH":nh}); run_study(d); r=study_results(d)["summary"]
    # with units: time in days, SNH in mg/L, COD in kg/m3
    d2=study(f,"cal_u",base); (d2/"obs.csv").write_text("t [d],effluent.COD [kg/m3],effluent.SNH [mg/L]\n"+"\n".join(f"{a/24!r},{b/1000!r},{c!r}" for a,b,c in zip(to.tolist(),cod.tolist(),nh.tolist()))); run_study(d2); r2=study_results(d2)["summary"]
    x=calibrate_plant(p,np.stack([nh,cod],1),to,FREE,observables=PO,t_span=(0,42),params=prm,time_unit="h",loss="nll",sigma=np.array([.1,3.]),priors=PriorConfig(use_model=False),laplace=True)
    print("py ",{k:x.params_named[k] for k in FREE},getattr(x,'posterior_std_named',None), [a for a in dir(x) if a[0]!='_']); 
    for q in (r,r2): print({k:q[k] for k in q if k not in("history",)})
    ff=read_results(d2,"fitted"); dd=read_results(d2,"data"); print(ff["t"],dd["t"],ff["units"],dd["units"]); print(np.array(ff["columns"]["effluent.COD"])-np.array(dd["columns"]["effluent.COD"]))
    pr={**{k:v for k,v in base.items() if k!="laplace"},"kind":"profile","profile":FREE[1],"grid":[.25,.3,.35,.4,.45,.5,.55]}
    d=study(f,"prof",pr); shutil.copy(f/"studies/cal/obs.csv",d/"obs.csv"); run_study(d); r=study_results(d); print(r["summary"],r["table"]["delta_loss"])
    x=plant_profile_likelihood(p,np.stack([nh,cod],1),to,FREE,grid=np.array(pr["grid"]),profile_param=FREE[1],observables=PO,t_span=(0,42),params=prm,time_unit="h",loss="nll",sigma=np.array([.1,3.])); print(x.mle,x.ci,x.delta,x.delta_loss)
    d=study(f,"post",{"kind":"posterior","fit":"cal","n_chains":2,"n_draws":200,"n_warmup":100}); print(run_study(d)); print(study_results(d)["summary"]["parameters"])
for fn in (calib,): probe(fn)
