import sys,json,warnings,inspect; warnings.simplefilter("ignore")
import aquakin,aquakin.plant as ap,numpy as np
out={}
for n in dir(ap):
    if n.startswith("build_"):
        try:
            p=getattr(ap,n)(); p=p[0] if isinstance(p,tuple) else p
            s=p.named_state(p.initial_state()); out[n]={u:{k:float(v) for k,v in e.items()} for u,e in s.items()}
        except Exception as e: out[n]=repr(e)[:200]
import aquakin.plant.bsm as B
for n in dir(B):
    if n.startswith("build_"):
        try:
            p=getattr(B,n)(); p=p[0] if isinstance(p,tuple) else p
            s=p.named_state(p.initial_state()); out[n]={u:{k:float(v) for k,v in e.items()} for u,e in s.items()}
        except Exception as e: out[n]=repr(e)[:200]

m=aquakin.load_model("asm1"); a=aquakin.load_model("adm1")
from aquakin.plant import *
import aquakin.plant as ap
c={"T":293.15}
def add(n,f):
    try:
        p=ap.Plant("p",time_unit="d"); u=f(); p.add_unit(u); s=p.named_state(p.initial_state()); out[n]={"u":{k:float(v) for k,v in s["u"].items()}}
    except Exception as e: out[n]=repr(e)[:300]
for cls in ("IFASUnit","MBRUnit","DigesterUnit","ADM1DigesterUnit","DelayUnit","StorageTank","TakacsClarifier","CSTRUnit","PIController"):
    C=getattr(ap,cls,None)
    if C is None: out[cls]="absent"; continue
    kw={}
    for q in inspect.signature(C).parameters.values():
        if q.default is q.empty: kw[q.name]={"name":"u","model":m if "igest" not in cls else a,"volume":100.,"conditions":c,"V_liq":100.,"V_gas":10.,"delay":1/24,"tau":1/24}.get(q.name,1.0)
    if "conditions" in inspect.signature(C).parameters: kw["conditions"]={"T":293.15 if "igest" not in cls else 308.15}
    add(cls,lambda: C(**kw))
json.dump(out,open(sys.argv[1],"w"))
print({k:(len(v) if isinstance(v,dict) else v) for k,v in out.items()})
