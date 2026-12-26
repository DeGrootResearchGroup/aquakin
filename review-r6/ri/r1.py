import warnings,yaml,shutil,copy,traceback
from pathlib import Path
import numpy as np, aquakin
from aquakin.plant.model_edit import *
from aquakin.plant.model_edit import save_model_edits,model_document,new_species
from aquakin_ui import model_form as mf
H=Path(__file__).parent
def row(m,rx,only=None):
    S=np.asarray(m.compute_stoich(m.default_parameters())); i=m.reaction_names.index(rx)
    return {s:round(float(S[i,k]),4) for k,s in enumerate(m.species) if S[i,k]}
def load(f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always'); m=aquakin.load_model_from_file(f)
    print('  load warnings',[str(x.message)[:200] for x in w]); return m
def checks(m): 
    print('  conservation',[str(x)[:200] for x in m.check_conservation()][:6]); print('  units',[str(x)[:200] for x in m.check_units()][:4])
def save(d,model,draftfn,name=None):
    f=d/'flowsheet.yaml'; spec=yaml.safe_load(f.read_text()); src=(spec.get('models') or {}).get(model); p=d/src['source'] if isinstance(src,dict) and src['source']!='shipped' else None
    doc=model_document(model,p); dr=draftfn(mf.draft_of(doc)); ed=mf.edits(doc,dr)
    r=save_model_edits(spec,f,model=model,edits=ed,name=name,base_dir=d,dry_run=True); print('  dry run',{k:v for k,v in r.items() if k in('errors','references','warnings','problems','dropped')}, [k for k in r])
    r=save_model_edits(spec,f,model=model,edits=ed,name=name,base_dir=d); return r,dr,ed
def case(sp,edit_first,comp,units=None):
    d=H/('p_'+sp+('c' if comp else '')); shutil.rmtree(d,ignore_errors=True); shutil.copytree(H/'tank0',d)
    save(d,'asm1',lambda dr: edit_first(mf.remove_species(dr,sp)),name='mine'); f=d/'models/mine.yaml'
    m1=load(f); print('  without',sp,{r:row(m1,r) for r in ('decay_heterotrophs',)}); checks(m1)
    print('  feed',[u.get('composition') for u in yaml.safe_load((d/'flowsheet.yaml').read_text())['units'].values() if 'composition' in u])
    def add(dr):
        e=new_species('mine',f,sp)['species']; print('  offered',e); 
        if comp and e['composition'] is not None: e['composition'].update(comp)
        if units: e['units']=units
        dr=mf.add_species(dr,{**e,'new':True}); print('  shown after Add',{r['name']:[x['value'] for x in r['stoichiometry'] if x['species']==sp] for r in dr['reactions']}); return dr
    r,dr,ed=save(d,'mine',add); print('  edits',ed); print(f.read_text())
    m=load(f); print('  after re-add',{r:row(m,r) for r in ('decay_heterotrophs','decay_autotrophs','aerobic_growth_autotrophs')}); checks(m)
    print('  panel after save',{r['name']:[x['value'] for x in r['stoichiometry'] if x['species']==sp] for r in model_document('mine',f)['reactions']})
    print('  feed',[u.get('composition') for u in yaml.safe_load((d/'flowsheet.yaml').read_text())['units'].values() if 'composition' in u])
def xi(dr):
    for r in dr['reactions']:
        if r['name'].startswith('decay'):
            h=[x for x in r['stoichiometry'] if x['species']=='XI']
            if h: h[0]['value']='f_P'
            else: r['stoichiometry'].append({'species':'XI','value':'f_P','listed':True})
    return dr
for a in (('XP',xi,None),('XP',xi,{'COD':'1','N':'i_XP'}),('SALK',lambda d:d,None,'g_CaCO3/m3')):
    print('=====',a[0],a[2:])
    try: case(*a)
    except Exception: traceback.print_exc(limit=4)
print('===== hand file')
(H/'hand.yaml').write_text("""model: {name: h, extends: asm1}
remove: {species: [XP]}
species:
- {name: XP, units: g_COD/m3, phase: particulate, default_concentration: 0.0, composition: {COD: 1, N: 0.06}}
reactions:
- {name: decay_heterotrophs, stoichiometry: {XI: f_P}}
- {name: decay_autotrophs, stoichiometry: {XI: f_P}}
""")
m=load(H/'hand.yaml'); print(row(m,'decay_heterotrophs')); checks(m)
