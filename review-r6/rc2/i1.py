import warnings, numpy as np, aquakin, traceback
from aquakin.plant import *
from aquakin.plant import TakacsClarifier
from aquakin.plant.separators import IdealThickener
from aquakin.plant._constants import lumped_tss_settler_factors, lumped_tss_state, tss_weights, with_lumped_tss
from aquakin.core.phases import particulate_species
def seen(u,C): return float(np.asarray(u._factors_arr)@C[np.asarray(u._part_idx_arr)])
print('== settler TSS for a consistent mixed liquor')
for n in ['asm1','asm2d','asm2d_tud','asm2d_chemp','asm3','asm3_2step','asm3_biop','asm3_2step_comammox']:
    try:
        m=aquakin.load_model(n); ps=list(particulate_species(m)); st=lumped_tss_state(m)
        comp={s:float(v) for s,v in zip(m.species,m.default_concentrations())}
        raw=None
        if st:
            raw=comp.pop(st); comp=with_lumped_tss(m,comp)
        C=np.array([comp[s] for s in m.species])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            u=TakacsClarifier('c',m,area=1500.,height=4.,underflow_Q=100.,particulate_species=ps)
            t=IdealThickener('t',m,target_tss_percent=5.,settling_species=tuple(ps),tss_species=tuple(ps))
        s=seen(u,C); true=float(np.asarray(m.measure('TSS',C[None,:]))[0]) if hasattr(m,'measure') else None
        lt=sum((lumped_tss_settler_factors(m) if st else {}).get(k,0)*comp[k] for k in ps)
        print(n,'state',st,'default state',raw,'consistent',comp.get(st) if st else None,'| seen',round(s,1),'weights',round(lt,1),'ratio',round(s/lt,3) if lt else None,'| thickener',round(float(t._tss_vec@C),1),[str(x.message)[:80] for x in w])
        try:
            TakacsClarifier('c',m,area=1500.,height=4.,underflow_Q=100.); print('   default list: built')
        except Exception as x: print('   default list:',str(x)[:300])
    except Exception: traceback.print_exc(limit=2)
