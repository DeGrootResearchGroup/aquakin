import warnings; warnings.simplefilter("ignore")
import aquakin.study as s, aquakin.study.form as F, inspect, pathlib, shutil
print([n for n in dir(F) if "study" in n]); 
P=pathlib.Path("proj/cpy"); shutil.rmtree(P,ignore_errors=True); shutil.copytree("proj/old",P)
for n in ("copy_study","duplicate_study"):
    f=getattr(F,n,None) or getattr(s,n,None)
    if f: print(n,inspect.signature(f)); 
try:
    r=s.copy_study(P/"studies/rcal","rcal2"); print(r); print((P/"studies/rcal2/study.yaml").read_text(), s.load_study(P/"studies/rcal2").use_priors if hasattr(s,"load_study") else "")
except Exception as e: print(repr(e)[:300])
# rename the fit, edit through the form
r=F.read_study(P/"studies/cal") if hasattr(F,"read_study") else None; print(r if r is None else {k:v for k,v in r.items()})
from aquakin.study.study import load_study
for n in ("rcal","cal","prof"):
    s.copy_study(P/"studies"/n,n+"C"); d=P/"studies"/(n+"C"); print(n,[x.name for x in d.iterdir()],"orig",load_study(P/"studies"/n).use_priors,"copy",load_study(d).use_priors, (d/"study.yaml").read_text()[-120:])
