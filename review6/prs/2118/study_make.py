import sys,warnings; warnings.simplefilter("ignore"); sys.path.insert(0,"2118")
from settler_edit import plant,LayeredSettling
import aquakin,yaml,pathlib,shutil,os
from aquakin.study import run_study,freeze_study,check_study
print(aquakin.__file__); root=pathlib.Path(sys.argv[1]).absolute(); shutil.rmtree(root,ignore_errors=True)
for c,h in (("d",1/24),("h",1.)):
  for lack in (0,1):
    pr=root/f"{c}{'_unset' if lack else ''}"; f=pr/"studies"/"s"; f.mkdir(parents=True); p=plant(LayeredSettling(area=250.),c); p.register_stream("effluent","sbr.effluent"); p.to_spec(pr/"flowsheet.yaml")
    if lack:
        t=(pr/"flowsheet.yaml").read_text(); import re; t2=re.sub(r"v_settle: [0-9.]+,? ?","",t); t2=re.sub(r"\n\s*(?=\n)","",t2); assert t!=t2; (pr/"flowsheet.yaml").write_text(t2)
    (f/"study.yaml").write_text(yaml.safe_dump({"study":{"kind":"simulate","time":{"t_span":[0,2.5*h],"t_eval":{"start":0,"stop":2.5*h,"num":26}},"streams":["effluent"]}}))
    run_study(f)
    if sys.argv[2]=="freeze": freeze_study(f)
    print(c,lack,check_study(f))
