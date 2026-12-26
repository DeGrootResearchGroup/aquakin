from m1 import *
import re,os
W='/tmp/claude-0/s/454775769116/scratchpad/i/work/'
src=open('/home/user/aquakin/aquakin/models/adm1.yaml').read()
def renamed():
    t=re.sub(r'\bX_ac\b','X_MSA',src); t=re.sub(r'\bX_h2\b','X_MHY',t).replace('name: adm1','name: my_adm1',1)
    open(W+'ren.yaml','w').write(t); m=aquakin.load_model_from_file(W+'ren.yaml'); print([p.name for p in methane_producers(m)])
    SHOW[:]=['X_MSA','X_MHY','S_ac','S_gas_ch4']
    run(dig(m,3400./5,feed=F),m,'ren HRT5'); run(dig(m,170.,feed=F),m,'ren HRT20')
def extends():
    # user extends: adds an SAO organism without populations entry; and lowers the acetoclasts
    open(W+'ext.yaml','w').write('''
model: {name: adm1_sao, version: "1.0", description: x}
extends: adm1
species:
  - {name: X_sao, units: "kgCOD/m3", default_concentration: 0.01, phase: particulate, composition: {COD: 1.0, C: C_bac, N: N_bac}}
reactions:
  - name: sao_growth
    rate: "k_sao*[S_ac]/(0.2+[S_ac])*[X_sao]"
    stoichiometry: {S_ac: -1.0, X_sao: 0.05, S_h2: 0.95}
    parameters: {k_sao: {value: 4.0, units: "1/d"}}
  - name: sao_decay
    rate: "0.02*[X_sao]"
    stoichiometry: {X_sao: -1.0, X_c: 1.0}
''')
    m=aquakin.load_model_from_file(W+'ext.yaml'); print([p.name for p in methane_producers(m)],len(m.populations))
    SHOW[:]=['X_ac','X_h2','X_sao','S_ac','S_gas_ch4']; run(dig(m,170.,feed=F),m,'sao')
def two():
    m=aquakin.load_model('adm1'); SHOW[:]=['X_ac','X_h2','X_su','S_ac','S_gas_ch4']
    p=dig(m,170.,feed=F,n=2,V=1700.); run(p,m,'two')
    p=dig(m,170.,feed=F,n=2,V=1700.); p.units['d0'].volume=170*3.; run(p,m,'2phase HRT3+10')
def noseed():
    m=aquakin.load_model('adm1'); SHOW[:]=['X_ac','X_h2','X_su','S_ac','S_gas_ch4']
    p=dig(m,170.,feed=dict(S_ac=20.,S_IC=0.1,S_IN=0.03,S_cat=0.28)); run(p,m,'acetate only')
    p=dig(m,170.,feed=dict(F,X_pr=60.,S_IN=.05,X_I=0.)); run(p,m,'nh3 inhibited')
for f in (renamed,extends,two,noseed): T(f)
