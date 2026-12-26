import sys,pathlib,traceback,warnings,aquakin
from aquakin.study import run_study,check_study,load_study
print(aquakin.__file__)
P=pathlib.Path(sys.argv[1])
for n in ("sim","cal","caln","prof","profs","fish","rank","post","postn","rcal","rpost","rprof","rfish","eval"):
    if len(sys.argv)>2 and n not in sys.argv[2:]: continue
    try: s=run_study(P/"studies"/n,replace=True); print(n,s.state,s.reasons,s.notes)
    except Exception as e: print(n,"FAILED",type(e).__name__,str(e)[:500])
