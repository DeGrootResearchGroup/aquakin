exec(open('plant1.py').read().split('c=lambda')[0].split('def mm')[0])
# base model w/ composition; chain of three with composition: {}
B="""
model: {name: base}
species:
  - {name: A, units: g_COD/m3, default_concentration: 1.0, composition: {COD: 1.0, N: 0.1}}
  - {name: B, units: g_COD/m3, default_concentration: 1.0, composition: {COD: 1.0, N: 0.1}}
parameters: {k: {value: 1.0, units: 1/d}}
reactions: [{name: r, rate: "k*[A]", stoichiometry: {A: -1, B: 1}}]
"""
c=lambda m:(m.composition(),[(s,m.unit_of(s) if hasattr(m,'unit_of') else m.units_of(s)) for s in m.species], {r:0 for r in []})
go('base',B,c)
go('empty',"extends: base.yaml\nmodel: {name: e}\nspecies: [{name: A, composition: {}}]",c)
go('gc_same',"extends: empty.yaml\nmodel: {name: g}\nspecies: [{name: A, description: x}]",c)
go('gc_add',"extends: empty.yaml\nmodel: {name: g2}\nspecies: [{name: A, composition: {P: 0.2}}]",c)
go('null',"extends: base.yaml\nmodel: {name: n}\nspecies: [{name: A, composition: null}]",c)
go('merge',"extends: base.yaml\nmodel: {name: me}\nspecies: [{name: A, composition: {N: 0.2}}]",c)
go('nullN',"extends: base.yaml\nmodel: {name: me}\nspecies: [{name: A, composition: {N: null}}]",c)
go('asm1e',"extends: asm1\nmodel: {name: me}\nspecies: [{name: SNO, composition: {}}]",lambda m:m.composition()['SNO'])
go('dup',"extends: base.yaml\nmodel: {name: me}\nspecies: [{name: A, composition: {}}, {name: A, composition: {N: 1.0}}]",c)
# names
def nm(sp): return "model: {name: m}\nspecies:\n"+''.join(f"  - {{name: {n}, units: {u}, default_concentration: 1.0, composition: {{{co}}}{x}}}\n" for n,u,co,x in sp)+"parameters: {k: {value: 1.0, units: 1/d}}\nreactions: [{name: r, rate: \"k*[%s]\", stoichiometry: {%s: -1}}]\n"%(sp[0][0],sp[0][0])
g='g_N/m3'
go('no3',nm([('SNO',g,'N: 1.0','')]))
go('no3cod',nm([('SNO',g,'N: 1.0, COD: -4.57','')]))
go('no+no3',nm([('S_NO',g,'N: 1.0',''),('S_NO3',g,'N: 1.0',''),('S_N2',g,'N: 1.0','')]))
go('declared',nm([('SNO',g,'N: 1.0',', nitrogen_form: oxidized'),('SN2',g,'N: 1.0',', nitrogen_form: gas'),('S_ch4','kgCOD/m3','COD: 1.0',', dissolved_gas: true')]))
go('silenced',nm([('SNO',g,'N: 1.0',', nitrogen_form: kjeldahl'),('S_ch4','kgCOD/m3','COD: 1.0',', dissolved_gas: false')]))
go('gases',nm([('S_ch4','kgCOD/m3','COD: 1.0',''),('SH2','g_COD/m3','COD: 1.0',''),('SO','g_O2/m3','COD: -1.0','')]))
go('gasphase',nm([('SO','g_O2/m3','COD: -1.0',''),('S_ch4','kgCOD/m3','COD: 1.0',', phase: gas'),('N2',g,'N: 1.0',', phase: gas')]))
go('all3',nm([('SNO3',g,'N: 1.0, COD: -4.57',''),('SN2O',g,'N: 1.0',''),('SCH4','g_COD/m3','COD: 1.0','')]))
go('nocomp',nm([('SNO',g,'','')]))
go('NO3-N',nm([('NO3',g,'N: 1.0',''),('S_NO2',g,'N: 1.0',''),('S_N2O',g,'N: 1.0',''),('nitrate',g,'N: 1.0','')]))
# activity
pr=lambda a:f"extends: precipitation_struvite_calcite\nmodel: {{name: x}}\n"
import yaml
b=yaml.safe_load((Path(aquakin.__file__).parent/'models/adm1.yaml').read_text()); print({k:(v if k!='species' else '') for k,v in b['speciation'].items() if k!='totals'} .keys())
SP="""
speciation:
  field: pH
  temperature_field: T
  temperature_units: kelvin%s
  totals:
    carbonate: {species: S_IC, molar_mass: 1000}
    ammonia: {species: S_NH, molar_mass: 1000}
    phosphate: {species: S_PO4, molar_mass: 1000}
"""
s=yaml.safe_load((Path(aquakin.__file__).parent/'models/precipitation_struvite_calcite.yaml').read_text())
s['precipitation'].pop('ion_pairs',None); conds=[c for c in s['conditions'] if c['name']!='pH']
for a in ('','\n  activity_model: davies','\n  activity_model: debye_huckel'):
    f=dict(s,**yaml.safe_load(SP%a)); f['conditions']=conds; f['model']=dict(s['model'],name='both')
    for o in (None,'none','davies','debye_huckel'):
        go('act',yaml.safe_dump(f,sort_keys=False),lambda m:m.speciation and m.speciation.get('activity_model') if isinstance(m.speciation,dict) else 'ok',activity_model=o); print('     ^ file',a.strip() or 'none','override',o,'precip davies')
go('actchain',"extends: act.yaml\nmodel: {name: ch}\n",lambda m:'ok',activity_model='davies')
go('actnone',"extends: asm1\nmodel: {name: ch}\n",lambda m:'ok',activity_model='davies')
go('actbad',"extends: adm1\nmodel: {name: ch}\n",lambda m:'ok',activity_model='Davis')
