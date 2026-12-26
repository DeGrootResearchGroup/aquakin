from common import *
from aquakin.study import *
from aquakin.study import read_results, run_study, study_results, study_mass_balance, check_study, freeze_study, copy_study
FEED2=dict(SI=30.0,SS=69.5,XI=51.2,XS=202.32,XB_H=28.17,SNH=31.56,SND=6.95,XND=10.59,SALK=7.)
def pset():
    f=B/"work"/"ps"; shutil.rmtree(f,ignore_errors=True); f.mkdir(parents=True)
    m=aquakin.load_model("asm1",parameter_set="petersen_2002_zele")
    p=Plant("z"); p.add_unit(CSTRUnit("tank",m,1000.,["in"],conditions={"T":288.15}))
    p.add_influent("feed",InfluentSeries.constant(m,Q=300.,T=288.15,**FEED2),to="tank.in"); p.register_stream("eff","tank.out")
    p.to_spec(f/"flowsheet.yaml"); print((f/"flowsheet.yaml").read_text()[:300])
    # override in flowsheet models.parameters
    s=yaml.safe_load((f/"flowsheet.yaml").read_text()); s["models"]["asm1"]["parameters"]={"KS":12.0}; (f/"flowsheet.yaml").write_text(yaml.safe_dump(s,sort_keys=False))
    S={"kind":"simulate","time":{"t_span":[0,3],"t_eval":[0,1,2,3]},"streams":["eff"],"parameters":{"asm1.muH":4.0}}
    d=study(f,"a",S); run_study(d); r=read_results(d,"streams")
    prm=p.parameter_values({"asm1.KS":12.,"asm1.muH":4.0}); sol=p.solve((0,3),t_eval=np.arange(4.),params=prm); st=p.stream(sol,"eff",prm)
    ref=np.asarray(st.C)[:,m.species_index["SS"]]; print("SS",r["columns"]["eff.SS"],ref)
    # hand: muH at 15 from 4.0 at 10 C
    b=study(f,"b",S); freeze_study(b); run_study(b); print("frozen",read_results(b,"streams")["columns"]["eff.SS"], (b/"snapshot/flowsheet.yaml").read_text()[:260])
    freeze_study(d); print("freeze after run",check_study(d))
    c=study(f,"c",S); run_study(c); s["models"]["asm1"].pop("parameter_set"); s["models"]["asm1"].pop("sha256",None); (f/"flowsheet.yaml").write_text(yaml.safe_dump(s,sort_keys=False)); print("after set removed",check_study(c)); run_study(c,replace=True); print(read_results(c,"streams")["columns"]["eff.SS"])
    print(study_results(c).keys())
def reactor_pset():
    f=B/"work"/"ps"
    R={"model":"asm1","parameter_set":"petersen_2002_zele","conditions":{"T":288.15}}
    s={"kind":"fisher","reactor":R,"experiments":[{"initial":{**FEED2,"SO":8.0,"XB_H":500.}}],"observed":["SS","SO"],"free":["muH","KS"],"sigma":[1.,.1],"t_obs":[5,10,20,30],"time_unit":"min","parameters":{"muH":4.0}}
    d=study(f,"rf",s); run_study(d); q=study_results(d)["summary"]
    m=aquakin.load_model("asm1",parameter_set="petersen_2002_zele"); r=aquakin.BatchReactor(m,m.default_conditions().with_(T=288.15))
    x=aquakin.fisher_information(r,[aquakin.Experiment(m.concentrations({**FEED2,"SO":8.,"XB_H":500.}),t_obs=np.array([5,10,20,30.])/1440,sigma=np.array([1.,.1]),observed_species=["SS","SO"])],["muH","KS"],params=m.parameter_values({"muH":4.}))
    print(q,x.std(),x.values)
    d2=study(f,"rf2",s); freeze_study(d2); run_study(d2); print("frozen",study_results(d2)["summary"]["std"])
def integ():
    t=np.arange(0,3.0001,1/24); f=project("ig",t,2000*(1+.4*np.sin(2*np.pi*t)),30*(1+.3*np.cos(2*np.pi*t)))
    base={"kind":"simulate","time":{"t_span":[0,48],"t_eval":[0,12,24,48],"time_unit":"h"},"streams":["effluent"]}
    ref=None
    p=Plant.from_spec(f/"flowsheet.yaml")
    from aquakin import IntegratorConfig
    for i,g in enumerate(({}, {"rtol":1e-2},{"rtol":1e-10,"atol":1e-10},{"dtmax":1.0},{"dtmax":1.0/24},{"order":5},{"max_steps":3})):
        d=study(f,f"i{i}",{**base,**({"integrator":g} if g else {})})
        try: run_study(d); v=read_results(d,"streams",columns=["effluent.SNH"])["columns"]["effluent.SNH"][1:]
        except Exception as e: v=f"{type(e).__name__} {e}"[:200]
        try:
            sol=p.solve((0,48),t_eval=np.array([0,12,24,48.]),time_unit="h",integrator=IntegratorConfig(**g)) if g else p.solve((0,48),t_eval=np.array([0,12,24,48.]),time_unit="h"); w=np.asarray(p.stream(sol,"effluent").C)[1:,p.units["tank"].model.species_index["SNH"]]; n=sol.stats if hasattr(sol,"stats") else None
        except Exception as e: w=f"{type(e).__name__} {e}"[:200]; n=None
        print(g,v,w,n)
    print("doc dtmax units:", IntegratorConfig.__doc__[IntegratorConfig.__doc__.find("dtmax"):][:500])
for fn in (integ,): probe(fn)
