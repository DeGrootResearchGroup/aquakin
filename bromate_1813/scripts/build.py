import re, aquakin, pathlib
src=pathlib.Path('../yaml/a.yaml').read_text()  # the shipped model at 31d0e7e, before #1818's text edits
out=pathlib.Path('../yaml')
def sp(n): return f'  - name: {n}\n    phase: soluble\n    description: "radical"\n    units: mol/L\n    default_concentration: 0.0\n'
def rx(name,rate,params,st):
    s=f'  - name: {name}\n    description: "variant"\n    rate: "{rate}"\n'
    if params:
        s+='    parameters:\n'
        for k,(v,u) in params.items(): s+=f'      {k}:\n        value: {v}\n        units: "{u}"\n        bounds: [{v/100}, {v*100}]\n'
    else: s+='    parameters: {}\n'
    return s+'    stoichiometry:\n'+''.join(f'      {k}: {v}\n' for k,v in st.items())+'\n'
def drop(t,name):
    n=re.sub(r'  - name: '+name+r'\n.*?(?=\n  - name: |\n  # |\Z)','',t,count=1,flags=re.S); assert n!=t,name; return n
def variant(tag,species,reactions,drops,cond=True):
    t=src.replace('name: ozone_bromate\n',f'name: ozone_bromate_{tag}\n',1)
    if cond: t=t.replace('\n# Evaluate the rates','  - name: Br_sink\n    units: "1/s"\n    description: "Br + NOM, pseudo-first-order"\n    default: 0.0\n\n# Evaluate the rates',1)
    t=t.replace('\nconditions:\n',''.join(map(sp,species))+'\nconditions:\n',1)
    for d in drops: t=drop(t,d)
    t=t.rstrip()+'\n\n'+''.join(reactions)
    (out/f'{tag}.yaml').write_text(t)
M2='M-1 s-1'; S1='1/s'
A='(1 - pH_switch(pKa_HOBr))'; Hf='pH_switch(pKa_HOBr)'
OHpool=rx('OH_HOBr_BrO',f'(k9 * {Hf} + k10 * {A}) * [OH] * [HOBr]',{'k9':(2e9,M2),'k10':(4.5e9,M2)},{'OH':-1,'HOBr':-1,'BrO':1})
CO3pool=rx('CO3_OBr_BrO',f'k18c * [CO3rad] * [HOBr] * {A}',{'k18c':(4.3e7,M2)},{'CO3rad':-1,'HOBr':-1,'BrO':1})
def disp(k): return rx('BrO_disp','k14 * [BrO] * [BrO]',{'k14':(k,M2)},{'BrO':-2,'HOBr':1,'BrO2-':1})
BrO3=rx('Br_O3','k12 * [Br] * [O3]',{'k12':(1.5e8,M2)},{'Br':-1,'O3':-1,'BrO':1})
NOM=rx('Br_NOM','{Br_sink} * [Br]',{},{'Br':-1,'Br-':1})
D=['OH_Br_oxidation','OH_HOBr_to_bromate','CO3_OBr_oxidation']
variant('b01',['Br','BrO'],[rx('OH_Br','k5 * [OH] * [Br-]',{'k5':(1.1e9,M2)},{'OH':-1,'Br-':-1,'Br':1}),BrO3,NOM,OHpool,CO3pool,disp(5e9)],D)
def adduct(kf,kr,kd):
    return [rx('ad_f','kf * [OH] * [Br-]',{'kf':(kf,M2)},{'OH':-1,'Br-':-1,'BrOH':1}),rx('ad_r','kr * [BrOH]',{'kr':(kr,S1)},{'BrOH':-1,'OH':1,'Br-':1}),
            rx('ad_d','kd * [BrOH]',{'kd':(kd,S1)},{'BrOH':-1,'Br':1})]
def ack(s): return s.replace('    parameters:','    units_acknowledged: "[H+] written 10 ** (-pH)"\n    parameters:',1)
br2=rx('Br_Br2f','kb * [Br] * [Br-]',{'kb':(1e10,M2)},{'Br':-1,'Br-':-1,'Br2r':1})
self2=rx('Br2_self','k2s * [Br2r] * [Br2r]',{'k2s':(2e9,M2)},{'Br2r':-2,'HOBr':1,'Br-':3})
def oxbr(k25): return [rx('OH_BrO2m','k25 * [OH] * [BrO2-]',{'k25':(k25,M2)},{'OH':-1,'BrO2-':-1,'BrO2':1}),
   rx('BrO2_dim','k27 * [BrO2] * [BrO2]',{'k27':(1.4e9,M2)},{'BrO2':-2,'BrO3-':1,'BrO2-':1}),
   rx('CO3_BrO2m','k25c * [CO3rad] * [BrO2-]',{'k25c':(1.1e8,M2)},{'CO3rad':-1,'BrO2-':-1,'BrO2':1})]
variant('b94',['BrOH','Br','Br2r','BrO','BrO2'],adduct(1e10,3.3e7,4.2e6)+[br2,self2,
  rx('Br2_OBr',f'k15 * [Br2r] * [HOBr] * {A}',{'k15':(8e7,M2)},{'Br2r':-1,'HOBr':-1,'BrO':1,'Br-':2}),OHpool,CO3pool,disp(4.9e9)]+oxbr(2e9),D+['CO3_BrO2_oxidation'])
variant('b98',['BrOH','Br','Br2r','BrO','BrO2'],adduct(1e10,3.3e7,4e6)+[
  ack(rx('Br_OHm','k10r * [Br] * 10 ** ({pH} - 14)',{'k10r':(1.3e10,M2)},{'Br':-1,'BrOH':1})),
  ack(rx('ad_H','k11 * [BrOH] * 10 ** (0 - {pH})',{'k11':(4.4e10,M2)},{'BrOH':-1,'Br':1})),
  rx('ad_Br','k12b * [BrOH] * [Br-]',{'k12b':(2e8,M2)},{'BrOH':-1,'Br-':-1,'Br2r':1}),
  br2,rx('Br2_diss','kbr * [Br2r]',{'kbr':(1e5,S1)},{'Br2r':-1,'Br':1,'Br-':1}),self2,
  rx('Br_OBr',f'k19 * [Br] * [HOBr] * {A}',{'k19':(4e9,M2)},{'Br':-1,'HOBr':-1,'BrO':1,'Br-':1}),
  rx('BrO_BrO2m','k23 * [BrO] * [BrO2-]',{'k23':(3.4e8,M2)},{'BrO':-1,'BrO2-':-1,'HOBr':1,'BrO2':1}),
  rx('Br2_BrO2m','k24 * [Br2r] * [BrO2-]',{'k24':(8e7,M2)},{'Br2r':-1,'BrO2-':-1,'HOBr':1,'BrO':1,'Br-':1}),
  rx('OH_BrO2','k26 * [OH] * [BrO2]',{'k26':(2e9,M2)},{'OH':-1,'BrO2':-1,'BrO3-':1}),
  BrO3,NOM,OHpool,CO3pool,disp(5e9)]+oxbr(1.9e9),D+['CO3_BrO2_oxidation'])
# lumps: Br at quasi-steady state; 1 s-1 floor keeps the shares finite when O3 = sink = 0
def lump(tag,w19):
    den='(k12 * [O3] + {Br_sink} + 1.0'+(f' + k19 * [HOBr] * {A}' if w19 else '')+')'
    p={'k5':(1.1e9,M2),'k12':(1.5e8,M2)}; 
    if w19: p['k19']=(4e9,M2)
    def r(name,num,st): return rx(name,f'k5 * [OH] * [Br-] * {num} / {den}',p,st).replace('    parameters:','    units_acknowledged: "the 1.0 is 1 s-1"\n    parameters:',1)
    L=[r('OH_Br_O3','k12 * [O3]',{'OH':-1,'Br-':-1,'O3':-1,'HOBr':0.5,'BrO2-':0.5}), r('OH_Br_NOM','({Br_sink} + 1.0)',{'OH':-1})]
    # Br- + OH -> Br; Br + OBr- -> BrO + Br-; BrO -> 0.5 BrO2- + 0.5 OBr-
    if w19: L.append(r('OH_Br_OBr',f'k19 * [HOBr] * {A}',{'OH':-1,'HOBr':-0.5,'BrO2-':0.5}))
    variant(tag,[],L,['OH_Br_oxidation'])
lump('c01',False); lump('c98',True)

