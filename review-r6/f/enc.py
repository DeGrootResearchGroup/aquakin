import sys,pathlib,shutil,warnings,locale; warnings.simplefilter("ignore")
import aquakin; from aquakin.study import *; 
P=pathlib.Path("proj/enc")
print(aquakin.__file__[-28:],locale.getpreferredencoding(False))
if sys.argv[1]=="w":
    shutil.rmtree(P,ignore_errors=True); shutil.copytree("proj/old",P)
    from aquakin.study.form import create_study,update_study,read_study
    d=read_study(P/"studies/fish"); d["description"]="Étude d'été, débit élevé"; update_study(P/"studies/fish",d); print((P/"studies/fish/study.yaml").read_bytes()[:140])
for f in (lambda:check_study(P/"studies/fish").state,lambda:[(s["name"],s["state"],str(s["reasons"])[:150]) for s in list_studies(P) if s["name"]=="fish"]):
    try: print(f())
    except Exception as e: print(type(e).__name__,str(e)[:200])
