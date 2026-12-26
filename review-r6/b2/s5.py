from common import *
import subprocess,sys,time,os,signal,json
from aquakin.study import *
from aquakin.study import read_results, run_study, study_results, study_mass_balance, check_study
MD="""model:
  name: %s
  version: "1.0"
  description: "A to B."
  references: []
species:
  - {name: %s, description: a, units: g/m3, default_concentration: 0.0}
  - {name: %s, description: b, units: g/m3, default_concentration: 0.0}
conditions:
  - {name: T, description: t, units: K, default: 293.15}
reactions:
  - name: r
    description: d
    rate: "k1 * [%s]"
    parameters:
      k1: {value: 1.0e-4, units: s-1, bounds: [1.0e-5, 1.0e-3]}
    stoichiometry: {%s: -1, %s: 1}
"""
def mk(name,a,b,T=288.15,streams=(("eff","tank.out"),)):
    f=B/"work"/name; shutil.rmtree(f,ignore_errors=True); (f/"models").mkdir(parents=True); (f/"models/dec.yaml").write_text(MD%("dec",a,b,a,a,b))
    m=aquakin.load_model_from_file(f/"models/dec.yaml"); p=Plant("d",time_unit="h"); p.add_unit(CSTRUnit("tank",m,100.,["in"],conditions={"T":293.15}))
    C={a:500.}; p.add_influent("feed",InfluentSeries(t=np.array([0,1.]),Q=np.array([20,20.])/3600,C=np.array([[500.,0],[500.,0]]),model=m,T=np.array([T,T])),to="tank.in")
    for s,e in streams: p.register_stream(s,e)
    p.to_spec(f/"flowsheet.yaml"); return f,m,p
def tracer():
    for a in ("T","Q"):
        try:
            f,m,p=mk("sp"+a,"A",a) if a=="T" else mk("sp"+a,"A",a)
            d=study(f,"s",{"kind":"simulate","time":{"t_span":[0,24],"t_eval":[0,12,24]},"streams":["eff"],"observables":[{"stream":"eff","channels":["A",a]}]}); run_study(d); r=read_results(d,"streams"); print(a,{k:(v,r["units"].get(k)) for k,v in r["columns"].items()}); q=read_results(d,"states/tank"); print(q["columns"],q["units"]); print(read_results(d,"measured")["columns"],read_results(d,"measured")["units"])
            sol=p.solve((0,24),t_eval=np.array([0,12,24.])); s=p.stream(sol,"eff"); print("python",np.asarray(s.C),np.asarray(s.Q),s.T)
        except Exception as e: print(a,"ERR",type(e).__name__,str(e)[:300])
def samename():
    try:
        f,m,p=mk("sn","A","B",streams=(("eff","tank.out"),("feed","tank.out")))
        d=study(f,"s",{"kind":"simulate","time":{"t_span":[0,24],"t_eval":[0,12,24]},"streams":["feed"]}); run_study(d); print("feed stream=tank.out", read_results(d,"streams",columns=["feed.A"])["columns"])
        d=study(f,"t",{"kind":"simulate","streams":["feed"]}); run_study(d); print("steady",study_results(d)["streams"])
    except Exception as e: print("ERR",type(e).__name__,str(e)[:300])
    try:
        f,m,p=mk("sn2","A","B",streams=(("tank","tank.out"),)); print(p.list_streams())
    except Exception as e: print("ERR",type(e).__name__,str(e)[:300])
def copyproj():
    f,m,p=mk("cp","A","B",streams=(("eff","tank.out"),("eff.a","tank.out")) if False else (("eff","tank.out"),))
    d=study(f,"s",{"kind":"simulate","influents":{"feed":"w.csv"},"time":{"t_span":[0,24],"t_eval":{"start":0,"stop":24,"num":25}},"streams":["eff"]}); (d/"w.csv").write_text("t,Q,A\n0,20,500\n10,10,100\n30,20,300\n"); run_study(d)
    d3=study(f,"fz",yaml.safe_load((d/"study.yaml").read_text())["study"]); shutil.copy(d/"w.csv",d3); freeze_study(d3); run_study(d3); print(sorted(str(x.relative_to(d3)) for x in d3.rglob("*") if x.is_file()))
    g=B/"work"/"cp_copy"; shutil.rmtree(g,ignore_errors=True); shutil.copytree(f,g); (f/"models/dec.yaml").write_text(MD.replace("1.0e-4","9.0e-4")%("dec","A","B","A","A","B"))
    print("orig",check_study(d).state,check_study(d).reasons,"copy",check_study(g/"studies/s").state,"frozen",check_study(d3).state)
    a=read_results(g/"studies/s","stream:tank.out",columns=["tank.out.A"])["columns"]["tank.out.A"]; b=read_results(g/"studies/s","streams",columns=["eff.A"])["columns"]["eff.A"]; print("rebuilt = saved",np.abs(np.array(a)-np.array(b)).max())
    e=read_results(d3,"stream:tank.out",columns=["tank.out.A"])["columns"]["tank.out.A"]; print("frozen rebuilt",np.abs(np.array(e)-np.array(b)).max())
    # edit influent table
    (g/"studies/s/w.csv").write_text("t,Q,A\n0,20,500\n10,10,100\n30,20,301\n"); print(check_study(g/"studies/s").reasons)
    (g/"studies/s/w.csv").unlink(); print(check_study(g/"studies/s").state,check_study(g/"studies/s").reasons)
def conc():
    f=B/"work/cp"; s=yaml.safe_load((f/"studies/s/study.yaml").read_text())["study"]; s["time"]={"t_span":[0,2000],"t_eval":{"start":0,"stop":2000,"num":20001}}
    d=study(f,"long",s); shutil.copy(f/"studies/s/w.csv",d)
    env=dict(os.environ); c=[sys.executable,"-m","aquakin","study"]
    a=subprocess.Popen(c+["run",str(d)],env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    for _ in range(200):
        if (d/"running.yaml").exists(): break
        time.sleep(.1)
    b=subprocess.run(c+["run",str(d)],env=env,capture_output=True,text=True); print("second",b.returncode,b.stderr[-200:])
    b=subprocess.run(c+["check",str(d)],env=env,capture_output=True,text=True); print("check",b.returncode,b.stdout)
    o=a.communicate(); print("first",a.returncode,o[0],o[1][-300:])
    a=subprocess.Popen(c+["run","--replace",str(d)],env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    for _ in range(200):
        if (d/"running.yaml").exists() and "message" in (d/"running.yaml").read_text(): break
        time.sleep(.05)
    time.sleep(.5); a.kill(); a.wait(); print(sorted(x.name for x in d.iterdir()),check_study(d))
    for x in (["check",str(d)],["run",str(d)],["copy",str(d),"c1"],["freeze",str(d)],["check",str(d)],["unfreeze",str(d)],["unfreeze",str(d),"--discard-results"],["check",str(d)],["delete",str(d)],["check",str(f/"studies/nope")],["cancel",str(d)],["rename",str(d),"l 2"],["run",str(f/"flowsheet.yaml")],["check",str(f/"studies/c1")]):
        shutil.rmtree(f/"studies/c1",ignore_errors=True) if x[0]=="copy" else None
        b=subprocess.run(c+x,env=env,capture_output=True,text=True); print(x[0],b.returncode,b.stdout.strip()[:300],"|",b.stderr.strip()[-250:])
for fn in (tracer,samename,copyproj,conc): probe(fn)
