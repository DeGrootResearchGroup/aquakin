exec(open("1966/pre.py").read()); import yaml,csv,subprocess,os,json
from aquakin.study import *
B=pathlib.Path("1966/proj").absolute(); shutil.rmtree(B,ignore_errors=True); B.mkdir(); p=b1(plain,288.15,use_takacs=False); p.to_spec(B/"flowsheet.yaml"); K="asm1.muH"
t=np.linspace(0,.4,7)[1:]; s=p.solve((0.,.4),jnp.asarray(t)); Z=np.asarray(s.C_named("tank5","SNH")); obs=dict(observables=[{"stream":"tank5.out","channels":["SNH"]}])
S={"sim":dict(kind="simulate",time={"t_span":[0,.2],"t_eval":{"start":0,"stop":.2,"num":3}},streams=["effluent"]),
"ss":dict(kind="simulate",streams=["effluent"]),
"ev":dict(kind="evaluate",simulation="sim"),
"sc":dict(kind="scenarios",time={"t_span":[0,.1],"t_eval":{"start":0,"stop":.1,"num":3}},streams=["effluent"],scenarios={"a":{K:4.2},"b":{K:3.8},"c":{K:3.5}}),
"fis":dict(kind="fisher",free=[K],t_obs={"start":.1,"stop":.4,"num":4},t_span=[0,.4],sigma=.5,**obs),
"fisr":dict(kind="fisher",free=[K],t_obs={"start":.1,"stop":.4,"num":4},t_span=[0,.4],sigma=.5,sensitivity="reverse",**obs),
"cal":dict(kind="calibrate",free=[K],data="data.csv",sigma=.5,use_priors=False,laplace=True,**obs)}
for n in sys.argv[1:] or S:
    d=S[n]; f=B/"studies"/n; f.mkdir(parents=True); (f/"study.yaml").write_text(yaml.safe_dump({"study":d})); csv.writer(open(f/"data.csv","w")).writerows([["t","tank5.out.SNH"],*zip(t.tolist(),Z.tolist())])
    r=subprocess.run([sys.executable,"-m","aquakin","study","run",str(f)],capture_output=True,text=True,stdin=subprocess.DEVNULL); R=yaml.safe_load(open(f/"run.yaml")) if (f/"run.yaml").exists() else {}
    print("==",n,"exit",r.returncode,"log",r.stderr.count("hold at 15"),r.stdout.strip()[-80:],r.stderr[-250:] if r.returncode else "","| run.yaml",sum("hold at" in x.get("message","") for x in R.get("warnings",[])),"where",[{k:v for k,v in x.items() if k not in("message","class")} for x in R.get("warnings",[]) if "hold at" in x.get("message","")],flush=True)
