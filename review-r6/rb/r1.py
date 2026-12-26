import sys; sys.path.insert(0,"/tmp/claude-0/s/454775769116/scratchpad/b")
import common; from pathlib import Path; common.B=Path(__file__).parent
from common import *
from aquakin.study import run_study, study_results, read_results, check_study
FX=Path("/home/user/aquakin/tests/fixtures")
f=common.B/"work"/"react"; shutil.rmtree(f,ignore_errors=True); (f/"models").mkdir(parents=True); shutil.copy(FX/"simple_model.yaml",f/"models/m.yaml")
m=aquakin.load_model_from_file(f/"models/m.yaml"); print(m.species,m.species_units,m.parameters,m.default_parameters(),m.time_unit)
t=np.linspace(1,12,8); A0=2e-3; k=.15; rng=np.random.default_rng(5)
A=A0*np.exp(-k*t)+rng.normal(0,5e-5,8); Bc=A0*(1-np.exp(-k*t))*1.10+rng.normal(0,5e-5,8)  # B probe reads 10 % high
def mk(name,s,head,cols):
    d=study(f,name,{"kind":"calibrate","reactor":{"model":"../../models/m.yaml"},"free":["A_to_B.k"],"laplace":True,**s})
    (d/"r.csv").write_text("t [s],"+",".join(head)+"\n"+"\n".join(",".join(repr(float(x)) for x in row) for row in zip(t,*cols))+"\n"); return d
E={"experiments":[{"data":"r.csv","initial":{"A":A0,"B":0.}}]}
def hand(J,s): return s/np.sqrt((J**2).sum())
def reactor():
    for nm,s,h,c in [("native",5e-5,["A"],[A]),("mM_sig_mM",.05,["A [mmol/L]"],[A*1e3]),("mM_sig_M",5e-5,["A [mmol/L]"],[A*1e3])]:
        d=mk(nm,{**E,"observed":["A"],"sigma":s},h,c); run_study(d); q=study_results(d)["summary"]; print(nm,q["fitted"],q["std"],q.get("interval_95"),check_study(d).warnings,[x for x in q if x not in("fitted",)][:20])
    print("hand std",hand(A0*t*np.exp(-k*t),5e-5))
    for nm,s,h,c in [("two_native",[5e-5,5e-5],["A","B"],[A,Bc]),("two_mixed",[.05,5e-5],["A [mmol/L]","B"],[A*1e3,Bc])]:
        d=mk(nm,{**E,"observed":["A","B"],"sigma":s},h,c); run_study(d); q=study_results(d)["summary"]; print(nm,q["fitted"],q["std"],q.get("interval_95"))
    d=mk("est",{**E,"observed":["A"],"estimate_sigma":True},["A [mmol/L]"],[A*1e3]); run_study(d); q=study_results(d)["summary"]; print("est",q["fitted"],q["std"],q.get("sigma_estimate"))
    p=study(f,"post",{"kind":"posterior","fit":"mM_sig_mM","n_chains":2,"n_draws":200,"n_warmup":200}); run_study(p); print("post",study_results(p)["summary"]["parameters"])
    p=study(f,"post2",{"kind":"posterior","fit":"native","n_chains":2,"n_draws":200,"n_warmup":200}); run_study(p); print("post native",study_results(p)["summary"]["parameters"])
def prof():
    for nm,s,h,c in [("pn",5e-5,"A",A),("pm",.05,"A [mmol/L]",A*1e3)]:
        d=mk(nm,{**E,"observed":["A"],"sigma":s,"kind":"profile","profile":"A_to_B.k","grid":[.05,.1,.12,.13,.14,.15,.16,.17,.18,.2,.3]},[h],[c]); y=yaml.safe_load((d/"study.yaml").read_text()); y["study"].pop("laplace"); (d/"study.yaml").write_text(yaml.safe_dump(y)); run_study(d); print(nm,study_results(d)["summary"])
def warn2():
    from aquakin_ui.results import analysis_view
    d=f/"studies/mM_sig_mM"; print(analysis_view(study_results(d)))
probe(reactor);probe(prof);probe(warn2)
