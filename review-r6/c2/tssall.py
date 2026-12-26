"""Settler TSS of an editor-placed clarifier against the TSS aquakin itself measures, for every model with particulates."""
from h import *
import aquakin, numpy as np
from aquakin.plant.takacs import TakacsClarifier
from aquakin_ui import forms
wk=InProcessWorker(); s=[x for x in wk.request('catalog') ] if False else None
cat=ed().catalog
sett=next(x for x in cat.settings('clarifier') if x['name']=='particulate_species')
from aquakin.plant._constants import lumped_tss_state
for m in [x['name'] if isinstance(x,dict) else x for x in cat.shipped_models]:
    try:
        info=wk.request('model',name=m); sug=forms.suggest_species(sett,None,info['species']); net=aquakin.load_model(m)
        if not sug and sug is not None: print(m,'no particulates'); continue
        kw={} if sug is None else {'particulate_species':sug}
        u=TakacsClarifier('c',net,area=1500.,height=4.,underflow_Q=100.,**kw)
        C=np.asarray(net.default_concentrations()); seen=float(np.dot(np.asarray(u._factors_arr),C[np.asarray(u._part_idx_arr)]))
        from aquakin.utils import composition
        meas=float(np.asarray(net.measure('TSS',C[None,:]))[0]) if hasattr(net,'measure') else None
        print(m,'settler',round(seen,1),'measured',meas,'suggested',sug)
    except Exception as x: print(m,'ERR',type(x).__name__,str(x)[:160])
