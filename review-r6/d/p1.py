import re,aquakin
txt=open('/home/user/aquakin/docs/model_catalog.md').read()
names=aquakin.list_models() if hasattr(aquakin,'list_models') else None
print(names)
import glob,os
names=sorted(os.path.basename(p)[:-5] for p in glob.glob('/home/user/aquakin/aquakin/models/*.yaml'))
for n in names:
    m=aquakin.load_model(n)
    mm=re.search(r'\n`%s`\n: (.*?)(?=\n`[a-z0-9_]+`\n: |\n#|\Z)'%n,txt,re.S)
    sz=re.findall(r'(\d+)\s+(?:species|states).*?(\d+)\s*\n?\s*reactions',mm.group(1),re.S) if mm else None
    print(n,m.n_species,m.n_reactions,len(m.parameters),m.time_unit,'DOC',sz, m.conditions_required,{k:float(v[0]) if hasattr(v,'__len__') else v for k,v in m.default_conditions().fields.items()} )
    alk=[(s,m.units_of(s),m.default_concentrations()[m.species.index(s)].item()) for s in m.species if 'ALK' in s or s in('SHCO','XTSS','XSS')]
    print('   ',alk)
def P(n,ks,ps=None):
    m=aquakin.load_model(n,parameter_set=ps) if ps else aquakin.load_model(n)
    d=dict(zip(m.parameters,map(float,m.default_parameters())))
    for k in ks:
        print(n,ps or '',k,{q:v for q,v in d.items() if re.search(k,q)})
P('asm2d',['KMAX','iPP','KIPP'])
P('asm2d_tud',['max','f_','K_f','KP_A','PP$','gly','GLY'])
P('asm3_biop',['ax','iPP','YPO4','qPHA'])
P('asm3_2step',['muNOB','muAOB','b'])
P('asm3_2step_anammox',['AMX'])
P('asm3_2step_comammox',['CMX'])
P('asm3_2step_n2o_nhx',['NH'])
P('asm3_2step_n2o',['NH'])
P('asmn_n2o',['AOB','KI','^K'])
P('wats_sewer',['y_hw','k_12','a_h2s','k_sox','theta'])
P('precipitation_struvite_calcite',['.'])
P('precipitation_metal_phosphate',['.'])
P('asm1',['.']); P('asm1',['.'],'bsm');P('asm1',['.'],'petersen_2002_zele')
P('ozone_bromate',['.']);P('uv_h2o2',['.'])
