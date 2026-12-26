import re,sys; src=open("sbr1.py").read().split("for nm,S in")[0]; exec(src)
import pathlib,shutil
from aquakin.study import *
P=pathlib.Path("sbrproj").absolute(); shutil.rmtree(P,ignore_errors=True); (P/"studies/s").mkdir(parents=True)
p=build(InterfaceSettling(v_settle=400.,area=200.)); 
from aquakin.plant.spec import write_spec
try: p.to_spec(P/"plant.yaml")
except TypeError: write_spec(p.to_spec(),P/"plant.yaml")
if not (P/"plant.yaml").exists(): write_spec(p.to_spec(),P/"plant.yaml")
shutil.copy("docs_v400_A200-end_of_settle.yaml",P/"studies/s/start.yaml")
(P/"studies/s/study.yaml").write_text("study: {kind: simulate, flowsheet: ../../plant.yaml, streams: [sbr.effluent], initial_state: start.yaml, time: {t_span: [1.8, 1.95], t_eval: [1.8,1.82,1.84,1.86,1.88,1.9,1.95]}}\n")
warnings.simplefilter("always")
run_study(P/"studies/s"); import glob
for f in glob.glob(str(P/"studies/s/results/**/*.csv"),recursive=True): t=open(f).read().split("\n"); h=t[0].split(","); print(f[-40:]); [print({a:b[:7] for a,b in zip(h,l.split(",")) if a.startswith(("t","XB_H","XI")) or "XB_H" in a}) for l in t[1:8] if l]
print([str(x) for x in study_results(P/"studies/s")][:20])
print("WARNINGS",study_results(P/"studies/s").get("warnings"),study_results(P/"studies/s").get("notes"))
