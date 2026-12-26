import warnings; warnings.simplefilter("ignore")
import numpy as np, aquakin
from aquakin.plant._constants import lumped_tss_settler_factors as f
from aquakin_ui.forms import suggest_species
from aquakin.schema import *
for n in ("asm2d","asm3","asm3_2step","asm3_biop","asm1"):
    m=aquakin.load_model(n); C=dict(zip(m.species,np.asarray(m.default_concentrations())))
    try: right=f(m)
    except Exception as e: right=repr(e)
    recs=[{"name":s,"phase":m.phase(s) if hasattr(m,"phase") and callable(m.phase) else None} for s in m.species]
    if isinstance(right,dict):
        r=sum(w*C[s] for s,w in right.items()); one=sum(C[s] for s in right)
        print(n,"right factors",{k:round(float(v),3) for k,v in right.items()},"right TSS",round(r,1),"all counted 1:",round(one,1),"state",{s:C[s] for s in C if s in("XTSS","XSS","X_TSS")})
    else: print(n,right)
