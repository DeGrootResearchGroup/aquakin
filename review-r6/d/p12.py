import aquakin,warnings,numpy as np
from aquakin.plant import bsm
m=bsm.bsm2_asm1_model()
for p in ('dry','rain','storm'):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always'); s=bsm.load_bsm2_influent(p,m)
    print(p,'span',float(s.t[0]),float(s.t[-1]),'mean Q',round(float(np.trapezoid(s.Q,s.t)/(s.t[-1]-s.t[0])),1),'warnings',[str(x.message)[:80] for x in w])
