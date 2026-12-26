from common import *
from aquakin.study import *
from aquakin.study import read_results, run_study, study_results, study_mass_balance, check_study, freeze_study, copy_study
from aquakin.plant import InfluentExpression
FEED2=dict(SI=30.0,SS=69.5,XI=51.2,XS=202.32,XB_H=28.17,SNH=31.56,SND=6.95,XND=10.59,SALK=7.)
def mk(name,feed_of,clock="d"):
    f=B/"work"/name; shutil.rmtree(f,ignore_errors=True); f.mkdir(parents=True); m=aquakin.load_model("asm1")
    p=Plant("z",time_unit=clock); p.add_unit(CSTRUnit("tank",m,1000.,["in"],conditions={"T":288.15}))
    p.add_influent("feed",feed_of(m),to="tank.in"); p.register_stream("eff","tank.out"); p.to_spec(f/"flowsheet.yaml"); return f,m,p
def consts():
    f,m,p=mk("ic",lambda m:InfluentExpression(m,Q="Q0*(1+A*sin(2*pi*t))",composition=FEED2,constants={"Q0":2000.,"A":.2}))
    d=study(f,"a",{"kind":"simulate","influents":{"feed":"w.csv"},"time":{"t_span":[0,2],"t_eval":[0,1,2]},"streams":["eff"]}); (d/"w.csv").write_text("t,Q,SS\n0,1000,50\n2,1000,60\n")
    print(run_study(d)); print(read_results(d,"streams",columns=["feed.*"])["columns"])
def hourly():
    f,m,p=mk("hr",lambda m:InfluentSeries.constant(m,Q=2000.,T=288.15,**FEED2),clock="h")
    print((f/"flowsheet.yaml").read_text()[-900:])
    S={"kind":"simulate","influents":{"feed":"w.csv"},"time":{"t_span":[0,1],"t_eval":[0,.25,.5,1],"time_unit":"d"},"streams":["eff"],"observables":[{"stream":"eff","channels":["Q","SNH"]}]}
    d=study(f,"a",S); (d/"w.csv").write_text("t,Q,T,SS,SNH,XB_H\n0,80,288.15,60,30,30\n12,120,293.15,60,40,30\n12,60,293.15,60,40,30\n18,60,288.15,60,30,30\n")
    print(run_study(d)); r=read_results(d,"streams"); print({k:r["columns"][k] for k in ("feed.Q","feed.T","feed.SNH","eff.Q","eff.SNH")},r["units"]["eff.Q"],r["time_unit"],check_study(d).warnings)
    st=read_results(d,"streams",columns=["feed.SNH"],stats=True); print(st["streams"])
    import warnings
    # python : series with units on day clock
    m=aquakin.load_model("asm1"); q=Plant("z",time_unit="d"); q.add_unit(CSTRUnit("tank",m,1000.,["in"],conditions={"T":288.15}))
    t=np.array([0,12,12,18.])/24; C=np.stack([m.concentrations({"SS":60,"SNH":x,"XB_H":30},base="zero") for x in (30,40,40,30)])
    q.add_influent("feed",InfluentSeries(t=t,Q=np.array([80,120,60,60.])*24,C=C,model=m,T=np.array([288.15,293.15,293.15,288.15])),to="tank.in"); q.register_stream("eff","tank.out")
    sol=q.solve((0,1),t_eval=np.array([0,.25,.5,1])); print("py day clock",np.asarray(q.stream(sol,"eff").C)[:,m.species_index["SNH"]])
    # steady with tables
    d=study(f,"b",{k:v for k,v in S.items() if k!="time"}); shutil.copy(f/"studies/a/w.csv",d); print(run_study(d)); r=study_results(d); print(r["streams"]["feed"] if "feed" in r["streams"] else r["streams"].keys(),r["streams"]["eff"]["Q"],r["streams"]["eff"]["T"],r["measured"],r["units"]["eff"]["Q"])
    # mass balance, evaluate
    print({n:(c["inflow"],c["relative_imbalance"]) for n,c in study_mass_balance(f/"studies/a")["components"].items()})
    e=study(f,"e",{"kind":"evaluate","simulation":"a","window":[.25,1],"limits":[{"stream":"eff","channel":"SNH","max":5,"basis":"mean","period":.5},{"stream":"eff","channel":"SNH","max":5,"basis":"load"}]}); 
    try: run_study(e); print(study_results(e)["evaluation"]["effluent"].get("TKN"),study_results(e)["evaluation"]["sludge"],study_results(e)["table"],study_results(e)["evaluation"]["units"]["sludge"])
    except Exception as x: print(x)
def tables():
    f,m,p=mk("tb",lambda m:InfluentSeries.constant(m,Q=2000.,T=288.15,**FEED2))
    for name,txt in {"unsorted":"t,Q,SS\n0,1000,50\n2,1000,60\n1,1000,55\n","celsius":"t,Q,T,SS\n0,1000,15,50\n2,1000,15,60\n","headerunit":"t [h],Q [m3/h],SS [mg/L]\n0,1000,50\n2,1000,60\n","blank":"t,Q,SS\n0,1000,\n2,1000,60\n","excel":"t;Q;SS\n0;1000,5;50,5\n2;1000,5;60\n","neg":"t,Q,SS\n0,1000,-50\n2,1000,60\n","dates":"t,Q,SS\n2024-01-01,1000,50\n2024-01-02,1000,60\n","tabs":"t\tQ\tSS\n0\t1000\t50\n2\t1000\t60\n","late":"t,Q,SS\n1,1000,50\n1.5,2000,60\n","thousands":"t;Q;SS\n0;1.000;50\n2;1.000;60\n","nan":"t,Q,SS\n0,1000,nan\n2,1000,60\n","comment":"# flow in m3/h\nt,Q,SS\n0,1000,50\n2,1000,60\n"}.items():
        d=study(f,name,{"kind":"simulate","influents":{"feed":"w.csv"},"time":{"t_span":[0,2],"t_eval":[0,1,2]},"streams":["eff"]}); (d/"w.csv").write_text(txt)
        try: s=run_study(d); r=read_results(d,"streams",columns=["feed.Q","feed.SS","feed.T","eff.SS"])["columns"]; print(name,r,s.warnings)
        except Exception as e: print(name,"REFUSED",type(e).__name__,str(e)[:300])
        try: pv=preview_table(d/"w.csv",f/"flowsheet.yaml"); print("   preview",pv["influents"],str(pv["table"])[:200])
        except Exception as e: print("   preview err",e)
for fn in (consts,hourly,tables): probe(fn)
