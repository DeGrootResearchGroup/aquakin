from h import *
import sys, aquakin
MODELS=['asm1_ammonia_limitation','asmn_n2o','asm2d','asm2d_chemp','asm2d_tud','asm3','asm3_2step','asm3_2step_n2o','asm3_biop','wats_sewer','adm1']
def switch(e,uid,old,new):
    sel(e,uid); r=rows(e); i=[k for k,x in enumerate(r) if x['key']=='model'][0]
    e.reshape_form(r,i,new); e.use_model(old,new)
def dump(e):
    out={}
    for u,x in e.doc.units.items():
        s=x.settings; out[u]={k:s.get(k) for k in ('composition','conditions','particulate_species','tss_factors') if s.get(k)}
        if s.get('aeration'): out[u]['aer']={k:s['aeration'][k] for k in('species','do_sat','kla')}
    return out
if __name__=='__main__':
  for m in MODELS:
    e=ed(project('bsm1','sw_'+m)/'flowsheet.yaml'); print('\n#####',m)
    try:
        switch(e,'tank3','asm1',m); left={u:x.settings.get('model') for u,x in e.doc.units.items() if x.settings.get('model')!=m}
        print('not moved',left)
        for u,v in dump(e).items(): print('  ',u,v) if u in('influent','tank1','tank3','clarifier') else None
        for u in e.doc.units:
            c=e._check_unit(u)
            if c: print('  CHECK',u,str(c)[:400])
        print('  PLANT',str(e._check_plant())[:600])
        switch(e,'tank3',m,'asm1'); print('  BACK diffs')
        o=yaml.safe_load(open('/home/user/aquakin/aquakin/projects/bsm1/flowsheet.yaml'))
        for u,x in e.doc.units.items():
            for k,v in x.settings.items():
                if o['units'][u].get(k)!=v and not (k not in o['units'][u]): print('   ',u,k,o['units'][u].get(k),'->',v)
    except Exception: traceback.print_exc(limit=4)
