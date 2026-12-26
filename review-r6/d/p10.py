import aquakin,numpy as np,jax,jax.numpy as jnp,re,warnings,inspect,os
import aquakin.plant as P, aquakin.study as S
def T(name,f):
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always'); r=f()
        print(f'## {name}: {str(r)[:1100]}', [str(x.category.__name__)+': '+str(x.message)[:300] for x in w if x.category is not ResourceWarning] or '',flush=True)
    except Exception as e: print(f'## {name}: EXC {type(e).__name__}: {str(e)[:450]}',flush=True)
a=aquakin.load_model('asm1'); o=aquakin.load_model('ozone_bromate')
T('desc',lambda:(a.description_of('SNH'),a.units_of('SNH'),a.time_unit,o.time_unit))
T('ozone cons',lambda:o.check_conservation())
for n in ('adm1','wats_sewer','asm1','asm2d','asm3_2step','asmn_n2o'):
    m=aquakin.load_model(n)
    T('cons '+n,lambda:(len(m.check_conservation()),len(m.check_conservation(include_acknowledged=True)),{k:list(v) for k,v in m.conservation_acknowledged.items()}))
r=aquakin.BatchReactor(a,a.default_conditions()); s=r.solve(a.default_concentrations(),t_span=(0.,1.),t_eval=jnp.linspace(0,1,3))
T('df attrs',lambda:s.to_dataframe().attrs); T('csv',lambda:(s.to_csv('r.csv'),open('r.csv').readline())[1])
for n in ('asm2d','asm3','adm1','wats_sewer','asm2d_chemp'):
    m=aquakin.load_model(n); T('phases '+n,lambda:{p:[k for k,v in m.species_phases.items() if v==p] for p in set(m.species_phases.values())})
sp='''model: {name: s, version: "1", description: d, references: []}
species:
  - {name: CA, units: %s, default_concentration: 1.0}
  - {name: XC, units: %s, default_concentration: 0.01, phase: particulate}
  - {name: IC, units: %s, default_concentration: 1.0}
conditions:
  - {name: pH, units: "-", default: 9.0}
  - {name: T, units: K, default: 298.15}
precipitation:
  pH_field: pH
  temperature_field: T
  temperature_units: kelvin
  activity_model: none
  minerals:
    - name: calcite
      pKsp: 8.48
      order: 2
      solid: XC
      %s
      rate_constant: {value: 10.0, units: 1/d}
      ions:
        - {species: CA, molar_mass: %s, count: 1, charge: 2}
        - {species: IC, molar_mass: %s, count: 1, charge: 2, fraction: carbonate}
reactions: []
'''
def ld(*x): 
    open('s.yaml','w').write(sp%x); return aquakin.load_model_from_file('s.yaml')
q='"%s"'
T('calcite mass',lambda:(lambda m:dict(zip(m.species,map(float,np.array(m.stoich_matrix)[0]))))(ld('g/m3','g/m3','g/m3','solid_molar_mass: 100090',40078,12011)))
T('calcite mass no smm',lambda:(lambda m:dict(zip(m.species,map(float,np.array(m.stoich_matrix)[0]))))(ld('g/m3','g/m3','g/m3','',40078,12011)))
T('kmol ions mol solid',lambda:(lambda m:dict(zip(m.species,map(float,np.array(m.stoich_matrix)[0]))))(ld('kmol/m3','mol/m3','kmol/m3','',1,1)))
T('wrong molar mass',lambda:ld('mol/m3','mol/m3','mol/m3','',1,1) and 1)
T('mass solid no smm same mm',lambda:ld('mol/m3','g/m3','mol/m3','',1000,1000) and 1)
def solve(C):
    m=ld('mol/m3','mol/m3','mol/m3','',1000,1000); return aquakin.BatchReactor(m,m.default_conditions()).solve(m.concentrations(C,base='zero'),t_span=(0.,1.)).final
T('absent mineral',lambda:solve({'CA':1.,'IC':1.}))
T('SI check',lambda:0)
sbr=lambda **k:P.SBRUnit("sbr",a,[P.SBRPhase("fill",.1,feed=True),P.SBRPhase("react",.3,kla=240.),P.SBRPhase("decant",.1,decant=True)],full_volume=1000.,feed_flow=5000.,decant_flow=5000.,settling=P.InterfaceSettling(400.,200.),conditions={'T':293.15},**k)
T('sbr nofeed',lambda:sbr()); 
def nm(u): 
    p=P.Plant('p',time_unit='d');p.add_unit(u);return [n for n in p.parameter_names() if not n.startswith('asm1.')]
T('sbr storage names',lambda:nm(sbr(feed='storage',storage_volume=600.)))
T('storage names',lambda:(nm(P.StorageTank('s',a,volume=10.,output_flow=1.)),nm(P.StorageTank('s',a,volume=10.,level_setpoint=.5,level_gain=1.,size_parameters=True))))
T('mbr',lambda:nm(P.MBRUnit('u',a,volume=100.,conditions={'T':293.15},aeration=P.Aeration(kla=100.),size_parameters=True)))
T('dose',lambda:nm(P.DosingUnit('u',P.Reagent(a,a.concentrations({'SS':4e5},base='zero')),flow=1.)))
T('thr',lambda:nm(P.ThresholdSplitter('u',a,threshold=1.,threshold_port='a',remainder_port='b')))
T('ideal ports',lambda:(P.UVUnit('u',a,volume=1.,intensity=10.,d10=5.).output_ports))
T('hour clock kla_max',lambda:0)
