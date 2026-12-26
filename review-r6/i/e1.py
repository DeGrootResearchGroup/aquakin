import shutil,yaml,time,traceback,json,sys
from pathlib import Path
import numpy as np, aquakin
from aquakin.plant import Plant
from aquakin.plant.model_edit import *
from aquakin.plant import model_edit as me
W=Path('/tmp/claude-0/s/454775769116/scratchpad/i/work')
def T(f):
    print('=====',f.__name__,flush=True); t=time.time()
    try: f()
    except Exception: traceback.print_exc(limit=4)
    print('   [%.1fs]'%(time.time()-t),flush=True)
def proj(src,n):
    d=W/n; shutil.rmtree(d,ignore_errors=True); shutil.copytree(f'/home/user/aquakin/aquakin/projects/{src}',d); return d,yaml.safe_load((d/'flowsheet.yaml').read_text())
def bsm2():
    d,s=proj('bsm2','e_bsm2'); print(s['models'])
    r=save_model_edits(s,d/'flowsheet.yaml',model='asm1_bsm2',edits={'parameters':{'muH':{'value':'7.5'}},'reactions':{'aerobic_growth_heterotrophs':{'stoichiometry':{'SNH':'-0.09'}}}},base_dir=str(d))
    t=(d/'flowsheet.yaml').read_text(); import re
    print([l for l in t.splitlines() if re.search(r'\basm1\b',l)]); print(yaml.safe_load(t)['models']); print((d/'models/asm1_bsm2.yaml').read_text())
    P=Plant.from_spec(d/'flowsheet.yaml'); p=P.parameter_values({}); ix=P.parameter_names(); print([(n,float(p[i])) for i,n in enumerate(ix) if n.endswith('.muH')])
    print({u:getattr(getattr(x,'model',None),'name',None) for u,x in P.units.items()})
    r=save_model_edits(yaml.safe_load(t),d/'flowsheet.yaml',model='adm1',name='adm1_x',edits={'parameters':{'k_m_ac':{'value':'9'}}},base_dir=str(d)); t=(d/'flowsheet.yaml').read_text(); print([l for l in t.splitlines() if re.search(r'\badm1\b',l)]); print(yaml.safe_load(t)['models'])
    P=Plant.from_spec(d/'flowsheet.yaml'); print({u:getattr(getattr(x,'model',None),'name',None) for u,x in P.units.items()})
def own():
    # own values and set on the same model
    d,s=proj('bsm1','e_own'); print(s['models']); m=[k for k in s['models']][0]
    s['models'][m]['parameter_set']=[x.name for x in aquakin.parameter_sets('asm1')][0]; print(s['models'][m]['parameter_set'],{k:v for k,v in aquakin.parameter_sets('asm1')[0].values.items()})
    for ed in ({'muH':{'value':'7.5'}},{'KNH_H':{'value':'0.11'}},{'KOH':{'value':'0.3'}},{'KS':{'units':'mg/L'}}):
        try: r=save_model_edits(s,d/'flowsheet.yaml',model=m,name='q',edits={'parameters':ed},base_dir=str(d),dry_run=True); pl=plan_model_save(s,d/'flowsheet.yaml',model=m,name='q',edits={'parameters':ed},base_dir=str(d)); print(ed,r['warning'],pl.parameters)
        except Exception as e: print(ed,'EXC',e)
def variants():
    d,s=proj('bsm1','e_v'); 
    s=save_model_edits(s,d/'flowsheet.yaml',model='asm1',name='mine',edits={'parameters':{'k9':{'value':'0.1','units':'1/d'}},'species':{'XQ':{'new':True,'units':'g_COD/m3','phase':'particulate','composition':{'COD':'1','N':'0.086'}}},'reactions':{'qg':{'new':True,'rate':'k9*[XQ]','stoichiometry':{'XQ':'-1','XS':'1','XND':'0.086-i_XB'}},'aerobic_growth_heterotrophs':{'stoichiometry':{'SALK':None}}}},base_dir=str(d))['spec']
    f=d/'models/mine.yaml'; print(f.read_text())
    m=aquakin.load_model_from_file(f); i=m.reaction_names.index('qg'); S=np.asarray(m.compute_stoich(m.default_parameters())); print({m.species[j]:S[i,j] for j in range(m.n_species) if S[i,j]}); i=m.reaction_names.index('aerobic_growth_heterotrophs'); print({m.species[j]:S[i,j] for j in range(m.n_species) if S[i,j]})
    def sv(e): 
        nonlocal s
        try: s=save_model_edits(s,d/'flowsheet.yaml',model='mine',edits=e,base_dir=str(d))['spec']; m=aquakin.load_model_from_file(f); S=np.asarray(m.compute_stoich(m.default_parameters())); print('OK',m.n_reactions,m.n_species); return m,S
        except Exception as x: print('EXC',type(x).__name__,str(x)[:500])
    # put SALK back exactly, remove base reaction and add of the same name in one edit
    m,S=sv({'reactions':{'aerobic_growth_heterotrophs':{'stoichiometry':{'SALK':'-i_XB / 14'}}}}); i=m.reaction_names.index('aerobic_growth_heterotrophs'); print(S[i,m.species_index['SALK']],np.asarray(aquakin.load_model('asm1').compute_stoich(aquakin.load_model('asm1').default_parameters()))[0])
    sv({'remove':{'reactions':['ammonification']},'reactions':{'ammonification':{'new':True,'rate':'0.05*[SND]','stoichiometry':{'SND':'-1','SNH':'1'}}}})
    r=sv({'remove':{'reactions':['ammonification']}}); r=sv({'reactions':{'ammonification':{'new':True,'rate':'0.05*[SND]','stoichiometry':{'SND':'-1','SNH':'1'}}}})
    if r: m,S=r; i=m.reaction_names.index('ammonification'); print(m.rates_written['ammonification'],{m.species[j]:S[i,j] for j in range(m.n_species) if S[i,j]})
    print(f.read_text())
    r=sv({'remove':{'species':['XQ']}}); r=sv({'species':{'XQ':{'new':True,'units':'g_COD/m3','phase':'soluble','composition':{'COD':'1','N':'0'}}}}); print(f.read_text())
    r=sv({'remove':{'species':['SALK']}})
    r and print(r[0].species, f.read_text())
    r=sv({'species':{'SALK':{'new':True,'units':'kmol/m3','phase':'soluble','composition':{}}}}); 
    r and print(r[0].units_of('SALK'), [ (n,r[1][i,r[0].species_index['SALK']]) for i,n in enumerate(r[0].reaction_names)])
if __name__=='__main__':
    for f in (variants,): T(f)
