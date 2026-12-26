from common import *
import csv
from aquakin.study import *
from aquakin.study import read_results, run_study, study_results, study_mass_balance, check_study, estimate_results
def est():
    d=B/"work/bsm2/studies/short"; e=estimate_results(d); n=sum(len(next(csv.reader(open(x))))-1 for x in [*(d/"results").glob("*.csv"),*(d/"results/states").glob("*.csv")]); print(e,"actual cols",n,"bytes",sum(x.stat().st_size for x in (d/"results").rglob("*.csv")))
def rdt():
    f=B/"work"/"cp"; R={"model":"../../models/dec.yaml","integrator":{"dtmax":600.}}
    for k,extra in (("calibrate",{"experiments":[{"data":"d.csv","initial":{"A":500.}}],"sigma":1.}),("profile",{"experiments":[{"data":"d.csv","initial":{"A":500.}}],"sigma":1.,"profile":"r.k1","grid":[5e-4,7e-4,9e-4,1.1e-3]}),("fisher",{"experiments":[{"initial":{"A":500.}}],"sigma":1.,"t_obs":[10,60,120]}),("design",{"experiments":[{"initial":{"A":500.}}],"sigma":1.,"t_obs":[10,60,120],"time_bounds":[1,300]})):
        d=study(f,"rd_"+k,{"kind":k,"reactor":R,"observed":["A"],"free":["r.k1"],"time_unit":"min",**extra}); (d/"d.csv").write_text("t,A\n10,300\n30,100\n60,20\n")
        try: run_study(d); s=study_results(d); print(k,"ok",str(s.get("summary"))[:300])
        except Exception as e: print(k,"ERR",type(e).__name__,str(e)[:300])
def pdt():
    f=B/"work"/"dk"; K=["decay.r.k1","decay.r2.k2"]; OBS=[{"stream":"eff","channels":["A","B"]}]
    for k,extra in (("simulate",{"streams":["eff"],"time":{"t_span":[0,24]}}),("calibrate",{"free":K,"observables":OBS,"sigma":[2e-5,1e-5],"data":"d.csv"})):
        d=study(f,"dt_"+k,{"kind":k,"integrator":{"dtmax":.5},**extra}); shutil.copy(f/"studies/c_plain/d.csv",d)
        try: create_study(f,"dtc_"+k,yaml.safe_load((d/"study.yaml").read_text())["study"]|({"data":str(d/"d.csv")} if k=="calibrate" else {})); print("create_study accepts it")
        except Exception as e: print("create refused",str(e)[:200])
        try: run_study(d); print(k,"ok")
        except Exception as e: print(k,"ERR",type(e).__name__,str(e)[:400])
        shutil.rmtree(f/f"studies/dtc_{k}",ignore_errors=True)
def scen():
    t=np.arange(0,48.01,1); f=B/"work"/"sc"; shutil.rmtree(f,ignore_errors=True); f.mkdir(parents=True); m=aquakin.load_model("asm1")
    from aquakin.plant import Aeration
    p=Plant("z",time_unit="h"); p.add_unit(CSTRUnit("tank",m,1000.,["in"],conditions={"T":288.15},aeration=Aeration(kla=5.,do_sat=9.)))
    c=np.tile(np.asarray(m.concentrations(FEED|{"SALK":7.},base="zero")),(len(t),1)); c[:,m.species_index["SNH"]]=30*(1+.3*np.sin(2*np.pi*t/24))
    from aquakin.plant.influent import write_influent_table
    s=InfluentSeries(t=t/24,Q=np.full(t.shape,480.),C=c,model=m,T=np.full(t.shape,288.15)); p.add_influent("feed",s,to="tank.in"); p.register_stream("effluent","tank.out"); p.to_spec(f/"flowsheet.yaml"); print(list((f/"data").glob("*")) if (f/"data").exists() else "", (f/"flowsheet.yaml").read_text().count("series"))
    S={"streams":["effluent"],"initial_state":"steady","time":{"t_span":[0,2],"t_eval":{"start":0,"stop":2,"num":49},"time_unit":"d"}}
    LIM=[{"stream":"effluent","channel":"SNH","max":20,"basis":"mean","period":1}]
    d=study(f,"sw",{"kind":"scenarios",**S,"sweep":{"feed.T_offset":[-5.,0,5.]},"window":[1,2],"limits":LIM}); run_study(d); c=study_results(d)["comparison"]; print({k:(v["effluent.TKN"],v["limit_1"]) for k,v in c.items()},study_results(d)["units"].get("limit_1"))
    d=study(f,"sw2",{"kind":"scenarios",**S,"sweep":{"tank.kla":[2.,5.]},"window":[1,2],"limits":LIM}); run_study(d); c2=study_results(d)["comparison"]; print({k:(v["effluent.TKN"],v["limit_1"],v.get("energy.aeration")) for k,v in c2.items()})
    q=Plant.from_spec(f/"flowsheet.yaml")
    from aquakin.plant.performance import EvaluationSettings, Limit
    for x in ({"feed.T_offset":5.},{"tank.kla":2.}):
        prm=q.parameter_values(x); y0=q.steady_state(prm).state; sol=q.solve((0,2),t_eval=np.linspace(0,2,49),params=prm,y0=y0,time_unit="d"); e=q.evaluate(sol,prm,EvaluationSettings(window=(1,2),limits=(Limit(**LIM[0]),))); print(x,e.effluent["TKN"] if isinstance(e.effluent,dict) else e.effluent,e.compliance[0].value, e.energy)
    run_study(study(f,"s",{"kind":"simulate",**S})); ev=study(f,"ev",{"kind":"evaluate","simulation":"s","window":[1,2],"limits":LIM}); run_study(ev); a=study_results(ev)["evaluation"]["effluent"]["TKN"]; ez=study(f,"ez",{"kind":"evaluate","simulation":"s","window":[1,2],"limits":LIM}); freeze_study(ez); run_study(ez); print("ev",a,"frozen",study_results(ez)["evaluation"]["effluent"]["TKN"])
for fn in (est,rdt,pdt,scen): probe(fn)
