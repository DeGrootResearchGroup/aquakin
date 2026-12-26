import sys,os,pathlib,shutil,warnings,locale,stat; warnings.simplefilter("ignore")
import aquakin
from aquakin.study import *
from aquakin.study.form import update_study,read_study
print("#",aquakin.__file__,locale.getpreferredencoding(False)); os.umask(0o022)
mode=sys.argv[1]; P=pathlib.Path("proj/oth_"+mode).absolute(); 
if mode!="readold": shutil.rmtree(P,ignore_errors=True); shutil.copytree("proj/old",P); os.system(f"chmod -R u=rwX,go=rX {P}")
F=P/"studies/fish"
if mode=="readold": F=pathlib.Path("proj/oth_w").absolute()/"studies/fish"
else:
    d=read_study(F); d["description"]="Étude d'été"; update_study(F,d); print((F/"study.yaml").read_bytes()[:60])
try: print("check",check_study(F).state)
except Exception as e: print("check",type(e).__name__,str(e)[:200])
print({f.name:oct(stat.S_IMODE(f.stat().st_mode)) for f in F.rglob("*") if f.is_file()})
try:
    run_study(F,replace=True); print({f.name:oct(stat.S_IMODE(f.stat().st_mode)) for f in F.rglob("*") if f.is_file()})
except Exception as e: print("run",type(e).__name__,str(e)[:200])
if mode!="readold":
  for where,cwd in (("parent of project",P.parent),("project",P),("study folder",F)):
    os.chdir(cwd); r=os.path.relpath(F,cwd)
    try: freeze_study(r); print("freeze",where,r,"ok", check_study(F).state); shutil.rmtree(F/"snapshot"); (F/"frozen.yaml").unlink()
    except Exception as e: print("freeze",where,r,type(e).__name__,str(e)[:300])
