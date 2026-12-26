import warnings; warnings.simplefilter("ignore")
import aquakin,shutil,pathlib,sys,yaml
from aquakin.study import *
from aquakin.study import study_results
print(aquakin.__file__); tag=sys.argv[1]; S=pathlib.Path("/tmp/claude-0/s/258095737608/scratchpad")
w=S/f"r6/prs/2112/st_{tag}"; shutil.rmtree(w,ignore_errors=True); shutil.copytree(S/"pr/main/tests/fixtures/studies_0_6_0",w/"old")
def rd(x,n=3000): return repr(x)[:n]
for f in sorted((w/"old/studies").iterdir()):
    try: s=check_study(f); r=study_results(f); print("OLD",f.name,s.state,s.reasons,hash_:=len(rd(r,10**7)),rd(r)[:300].replace(str(w),"W"))
    except Exception as e: print("OLD",f.name,type(e).__name__,str(e)[:200].replace(str(w),"W"))
for n in ("simulate_dynamic","evaluate"):
    f=w/"old/studies"/n
    try: run_study(f,replace=True); print("RERUN",n,check_study(f).state,rd(study_results(f),2500).replace(str(w),"W"))
    except Exception as e: print("RERUN",n,type(e).__name__,str(e)[:300].replace(str(w),"W"))
