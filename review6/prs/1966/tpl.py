exec(open("1966/pre.py").read()); from aquakin.study import *; import yaml
O=pathlib.Path("1966/oldtpl"); shutil.rmtree(O,ignore_errors=True); shutil.copytree(sys.argv[1],O); N=pathlib.Path("1966/newproj")
def fs(p): r,w,o=rec(lambda:Plant.from_spec(p)); print("open",p.parent.name,o); return r
a,b=fs(O/"flowsheet.yaml"),fs(N/"flowsheet.yaml"); y=a.initial_state()*1.1+.1; print("derivative identical",np.array_equal(a.derivative(y),b.derivative(y))); W("old (main) template steady",lambda:ssn(a),0,lambda r:r); W("new",lambda:ssn(b),0,lambda r:r)
pa,pb=a.default_parameters(),b.default_parameters(); print("parameters that differ",[n for i,n in enumerate(a.parameter_names()) if float(pa[i])!=float(pb[i])])
for f in sorted((O/"studies").iterdir()): r,w,o=rec(lambda:run_study(f)); print("old",f.name,"ERR "+str(r)[:200] if isinstance(r,Exception) else check_study(f).state,len(w),o[:1])
for f in sorted((O/"studies").rglob("*.csv")): 
    g=N/f.relative_to(O); 
    if g.exists() and "results" in str(f): print(f.name,"same" if g.read_bytes()==f.read_bytes() else "DIFFERS")
d=yaml.safe_load(open(O/"flowsheet.yaml")); d["units"]["influent"]["T"]=288.15; yaml.safe_dump(d,open(O/"t15.yaml","w")); W("old template with T 15 in the feed",lambda:ssn(Plant.from_spec(O/"t15.yaml")),1,lambda r:r)
d=yaml.safe_load(open(N/"flowsheet.yaml")); d["units"]["influent"]["T"]=288.15; yaml.safe_dump(d,open(N/"t15.yaml","w")); W("new template with T 15 in the feed",lambda:ssn(Plant.from_spec(N/"t15.yaml")),0,lambda r:r)
