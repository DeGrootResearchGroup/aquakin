import sys,warnings; warnings.simplefilter("ignore"); src=open("figs.py").read(); exec(src[:src.index("shutil.rmtree(w")].replace("q_","s_")); import subprocess,os
from aquakin.mcp import charts as MC,projects as MP
shutil.rmtree(w,ignore_errors=True); w.mkdir(); p=plant(); p.to_spec(w/"flowsheet.yaml"); F=(w/"flowsheet.yaml").read_text()
def study(n,s): f=w/"studies"/n; f.mkdir(parents=True,exist_ok=True); (f/"study.yaml").write_text(yaml.safe_dump({"study":s})); return f
SIM={"kind":"simulate","time":{"t_span":[0,1000],"t_eval":{"start":0,"stop":1000,"num":2001}},"streams":["effluent"]}
for n in ("a","b","frozen","dam"): run_study(study(n,SIM))
run_study(study("ss",{"kind":"simulate","streams":["effluent"]})); K=[x for x in p.parameter_names() if x.endswith("k")][0]
print(K); L=[{"stream":"effluent","channel":"A","max":.99955,"basis":"time_above","allowed":.25},{"stream":"effluent","channel":"A","max":2.}]
tr("sweep",lambda:run_study(study("sw",{"kind":"scenarios","time":SIM["time"],"streams":["effluent"],"limits":L,"sweep":{K:[.05,.1,.2]}})).state)
freeze_study(w/"studies/frozen")
def note(r): return r.get("out_of_date") if isinstance(r,dict) else [l for l in str(getattr(r,"summary",r)).split("\n") if "The results of" in l]
def say(l,n,**k): 
    q=str(w/"studies"/n); t=time.time(); a=tr(f"{l}: query",lambda:note(MP.query_results(q,"streams",columns=["effluent.A"],every=500,**k))); tr(f"{l}: chart",lambda:note(MC.chart(q,streams=["effluent"],channels=["A"])))
for n in ("a","frozen","ss"): say("fresh "+n,n) if n!="ss" else tr("steady chart",lambda:MC.chart(str(w/"studies/ss")).summary[:200])
tr("sweep chart",lambda:[ (x.split("\n")[0],[l for l in x.split("\n") if "limit" in l]) for x in MC.chart(str(w/"studies/sw")).summary.split("\n\n")])
from aquakin.study.charts import chart_specs; tr("sweep reference",lambda:[(k,s.references) for k,s in chart_specs(w/"studies/sw") if k.startswith("limit")])
# damage one table
f=w/"studies/dam/results/streams.csv"; f.write_text(f.read_text().replace("0.9995","0.9994",1)); say("damaged","dam")
# running
g=w/"studies"/"a"; 
(w/"flowsheet.yaml").write_text(F.replace("volume: 0.5","volume: 0.6")); print("flowsheet changed",F!=(w/"flowsheet.yaml").read_text())
say("stale","a"); say("frozen after the change","frozen"); tr("sweep stale",lambda:note(MC.chart(str(w/"studies/sw")))); tr("compare stale and frozen",lambda:note(MC.compare([str(w/"studies/a"),str(w/"studies/b"),str(w/"studies/frozen")],"effluent","A")))
(w/"flowsheet.yaml").write_text(F); say("changed back","a"); (w/"flowsheet.yaml").write_text("# a comment\n"+F); say("comment only","a"); (w/"flowsheet.yaml").write_text(F)
# running: a long study started in another process
R=study("run",{**SIM,"time":{"t_span":[0,20000],"t_eval":{"start":0,"stop":20000,"num":20001}},"integrator":{"rtol":1e-9}}); run_study(R); (R/"study.yaml").write_text((R/"study.yaml").read_text().replace("1.0e-09","1.0e-08"))
P=subprocess.Popen([sys.executable,"-c",f"import aquakin;from aquakin.study import run_study;run_study({str(R)!r},replace=True)"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
for _ in range(60):
    time.sleep(.5); s=check_study(R)
    if s.running: break
print("running",bool(s.running),s.state); say("while running","run"); P.wait(); say("after the run","run")
# a big project
for i in range(60): shutil.copytree(w/"studies/a",w/"studies"/f"c{i}")
say("61 studies more","a"); say("again","a")
# previews
C={"units.csv":"t [h],COD [kg/m3],A [mg/L],X\n0,1,2,3\n1,2,3,4\n2,3,,5\n","none.csv":"t,A,B\n0,1,2\n1,2,3\n","odd.csv":"t [d],A [furlong],B []\n0,1,2\n1,2,3\n","mix.csv":"t [d],effluent.A [mol/L],effluent.B [mmol/L]\n0,1,2\n1,2,3\n","excel.csv":"t [s];A [mol/L]\n0;1,5\n1;2,5\n"}
for n,x in C.items():
    (w/n).write_text(x); tr("preview "+n,lambda:json.dumps(MP.preview_table(str(w/n)))[:420]); 
tr("preview against the flowsheet",lambda:json.dumps(MP.preview_table(str(w/"mix.csv"),str(w/"flowsheet.yaml")))[:700])
