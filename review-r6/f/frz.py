import pathlib,shutil,warnings,aquakin,numpy as np; warnings.simplefilter("ignore")
from aquakin.study import run_study,study_results,freeze_study,check_study
P=pathlib.Path("proj/frz").resolve(); shutil.rmtree(P,ignore_errors=True); (P/"studies").mkdir(parents=True); (P/"models").mkdir()
(P/"models/var.yaml").write_text("model: {name: var, extends: asm3}\nparameters: {kH: {value: 4.4}}\n")
def pl(f,ref): (P/f).write_text(f"""format: 2
options: {{time_unit: d}}
models: {ref}
units:
  feed: {{kind: influent, model: M, Q: 100.0, T: 288.15, composition: {{SO2: 0.0, SS: 60.0, SNH4: 25.0, SALK: 0.005, XS: 100.0, XH: 30.0, XA: 1.0, XSS: 100.0}}}}
  tank: {{kind: cstr, model: M, volume: 400.0, conditions: {{T: 288.15}}, aeration: {{kla: 200.0, do_sat: 8.0, species: SO2}}}}
connections: [feed.out -> tank.in]
""".replace("M",ref.split(":")[0].strip("{ ")))
def st(n,s,run=True):
    d=P/"studies"/n; d.mkdir(); (d/"study.yaml").write_text(s); 
    try: run_study(d)
    except Exception as e: print(n,"ERR",type(e).__name__,str(e)[:500]); return None
    return d
for f,ref in (("a.yaml","{asm3: {source: shipped}}"),("b.yaml","{asm3: {source: shipped, parameter_set: koch_2000}}"),("c.yaml","{asm3: {source: shipped, parameter_set: koch_2000, parameters: {KS: 3.0}}}"),("d.yaml","{var: {source: models/var.yaml, parameter_set: koch_2000, parameters: {KS: 3.0}}}"),("e.yaml","{var: {source: models/var.yaml, parameters: {KS: 3.0}}}")):
    pl(f,ref); m="var" if "var" in ref else "asm3"
    d=st("s"+f[0],"study: {kind: simulate, flowsheet: ../../%s, streams: [tank.out], parameters: {%s.kH: 2.5}}\n"%(f,m) if f=="c.yaml" else "study: {kind: simulate, flowsheet: ../../%s, streams: [tank.out]}\n"%f)
    if d is None: continue
    g=lambda:{k:round(v,6) for k,v in (study_results(d).get("streams") or {}).get("tank.out",{}).items() if k in("SS","SNH4","XH","XS")}
    a=g(); freeze_study(d); s1=check_study(d); (P/f).write_text("broken: ["); run_study(d,replace=True); print(f,a,s1.state,"frozen rerun",g(),check_study(d).state)
# reactor
for n,x in (("r0",""),("r1","parameter_set: koch_2000, "),):
    d=st(n,"study: {kind: calibrate, reactor: {model: asm3, %sconditions: {T: 288.15}}, observed: [SNH4], experiments: [{initial: {SS: 60, SNH4: 25, SHCO: 5, XH: 500, XA: 50, XSS: 700, SO: 8}, data: r.csv}], free: [muA], sigma: 0.2}\n"%x) if False else None
r=aquakin.load_model("asm3"); q=aquakin.load_model("asm3",parameter_set="koch_2000"); print({k:(float(r.default_parameters()[r.param_index[k]]),float(q.default_parameters()[q.param_index[k]])) for k in("KS","kH","muA")}, [t for t in q.temperature_corrections][:2],[t for t in r.temperature_corrections][:2])
