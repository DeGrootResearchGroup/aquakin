"""Editor: drop a clarifier on an ASM3 / ASM2d plant, wire it as BSM1's, and compare with the TSS state read once."""
from h import *
import aquakin, numpy as np
from aquakin.plant._constants import lumped_tss_settler_factors
from aquakin.plant.bsm.bsm1 import build_bsm1
import sys
for mname in sys.argv[1:]:
    m=aquakin.load_model(mname); d=W/f'clar_{mname}'; shutil.rmtree(d,ignore_errors=True); d.mkdir()
    # a plain plant drawn in the editor: feed -> tank -> clarifier, no recycle, sludge fed directly
    e=ed(); e.state.spec_path=str(d/'flowsheet.yaml')
    def drop(k): e.on_dropped({'kind':k,'position':{'x':0,'y':0}}); return e.state.selected
    f=drop('influent'); ap(e,f,Q='36892'); r=rows(e); i=[j for j,x in enumerate(r) if x['key']=='model'][0]; e.reshape_form(r,i,mname)
    # mixed liquor: the model's own default composition
    comp={s:float(v) for s,v in zip(m.species,m.default_concentrations())}
    setsp(e,**{k:repr(v) for k,v in comp.items()}); ap(e,f,T='293.15')
    c=drop('clarifier'); print(mname,'placed settings',e.doc.units[c].settings)
    ap(e,c,area='1500',height='4',underflow_Q='18831',stream__overflow='effluent',stream__underflow='sludge')
    e.on_connect({'source':f,'sourceHandle':'out','target':c,'targetHandle':'inlet'})
    print('unit check',e._check_unit(c)); print('plant check',chk(e)); print('form tss_factors shown',[ (x['value'],x['placeholder']) for x in rows(e) if x['key'].startswith('tss')])
    e.save(); print(e.state.message)
    good=yaml.safe_load((d/'flowsheet.yaml').read_text()); u=good['units'][c]; fac=lumped_tss_settler_factors(m); print('factors aquakin gives for the model',{k:round(v,3) for k,v in fac.items()})
    u['tss_factors']={k:float(v) for k,v in fac.items()}; u['tss_factors_per_model_unit']=True; u['particulate_species']=list(fac) + [s for s in u['particulate_species'] if s not in fac]
    (d/'right.yaml').write_text(yaml.safe_dump(good,sort_keys=False))
    for file in ('flowsheet.yaml','right.yaml'):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always'); p=aquakin.Plant.from_spec(d/file); s=p.solve((0.,30.),t_eval=np.array([30.]))
        t=p.units[c]; feed=float(np.dot(t._factors_arr,np.asarray(m.default_concentrations())[np.asarray(t._part_idx_arr)]))
        ef,sl=p.stream(s,'effluent'),p.stream(s,'sludge'); vec=m.tss_weights() if hasattr(m,'tss_weights') else None
        tssname=[x for x in m.species if x in('XSS','XTSS')][0]
        print(' ',file,'feed TSS the settler sees %.0f'%feed,'| lumped state %.0f'%comp[tssname],'| effluent %s %.2f, underflow %.0f'%(tssname,float(ef.C_named(tssname)[-1]),float(sl.C_named(tssname)[-1])),'warnings',[str(x.message)[:200] for x in w])
