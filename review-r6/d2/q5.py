import aquakin,json,numpy as np
from aquakin.plant import stream_chart
sv=aquakin.load_results("runs/week")
for c in ("effluent.SNH","effluent.S*",["effluent.SNH","effluent.Q"]):
    try: r=sv.read("streams",columns=c,stats=True); print(c,r['stats'].get('effluent.SNH'))
    except Exception as e: print(type(e).__name__,e)
print(sv.read("streams",stats=True)['stats']['effluent.SNH'])
for n in ('influent','feed'):
    try: print(stream_chart(sv,[n,'effluent'],'SNH').description)
    except Exception as e: print(type(e).__name__,e)
