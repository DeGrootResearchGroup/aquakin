import sys,json,tempfile,os
P=sys.argv[1]; W=sys.argv[2]; sys.path.insert(0,P)
from aquakin_ui.worker import AquakinWorker
w=AquakinWorker()
for m in("asm1","asm3_2step_n2o"):
  for n in("ev","sc"):
    g=f"{W}/{m}/studies/{n}"
    for c,k in (("study_results",{}),("study_charts",{}),("read_results",dict(table="comparison"))):
        try: a=json.dumps(w.request(c,path=g,**k),default=str); import re; print(m,n,c,len(a),re.findall(r'[^{}\[\]]{0,60}n2o[^{}\[\]]{0,80}',a)[:4])
        except Exception as e: print(m,n,c,type(e).__name__,str(e)[:200])
w.stop()
