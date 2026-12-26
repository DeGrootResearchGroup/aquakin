from ui import ed,put,proj; import yaml,numpy as np,aquakin
for n in ('asm2d','asm3','asm3_2step','asm3_biop','asm2d_tud','asmn_n2o'):
    m=aquakin.load_model(n); d=proj('i1d'); f=d/'flowsheet.yaml'; s=yaml.safe_load(f.read_text()); s['models']={n:{'source':'shipped'}}; s['units']={'feed':{'kind':'influent','model':n,'Q':1000.,'composition':{}}}; s['connections']=[]; s['streams']={}; f.write_text(yaml.safe_dump(s))
    e=ed(f); e.on_dropped({'kind':'clarifier','position':{'x':0,'y':0}}); u=e.state.selected; put(e,u,area='1500',height='4',underflow_Q='100'); e.on_connect({'source':'feed','sourceHandle':'out','target':u,'targetHandle':'inlet'}); e.save()
    c=aquakin.Plant.from_spec(f).units[u]; C=np.asarray(m.default_concentrations()); ix=np.asarray(c._part_idx_arr); fa=np.asarray(c._factors_arr)
    from aquakin.plant._constants import model_tss
    print(n,'settler counts',round(float(fa@C[ix]),2),'plain sum',round(float(C[ix].sum()),2),'model tss',round(float(model_tss(C,m)),2),{m.species[i]:float(a) for i,a in zip(ix,fa)},'checks',e._check_plant().get('error'),e._check_plant().get('unit_issues'))
