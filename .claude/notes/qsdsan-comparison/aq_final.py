import json,warnings; warnings.filterwarnings('ignore'); import numpy as np
import aquakin.core.ph_solver as ps; from adm1s_common import *
Q=json.load(open('qs_final.json')); q=Q['adm1s']; D=ps._PK_BASE; D['co3_2']=(60.,0.)
for k,i in (('w',0),('nh',1),('co3_1',2)): D[k]=(-np.log10(q['Ka'][i]),0.)
import aquakin, jax.numpy as jnp
m=aquakin.load_model('adm1'); p=np.array(m.default_parameters())
for k,(n,v) in Ks.items(): p[m.param_index[k]]=v
for g,(lo,hi) in PH.items(): p[m.param_index['pH_LL_'+g]]=lo; p[m.param_index['pH_UL_'+g]]=hi
for k,v in dict(pKa_IN=-np.log10(q['Ka'][1]),pKa_co2=-np.log10(q['Ka'][2]),K_H_h2=q['KH'][0],K_H_ch4=q['KH'][1],K_H_co2=q['KH'][2],R_T=.083145*308.15).items(): p[m.param_index[k]]=v
A=[]
for s in S3:
    C=np.zeros(m.n_species); t={k:s[k] for k in LIQ}; t.update(S_gas_h2=16*s['G_h2'],S_gas_ch4=64*s['G_ch4'],S_gas_co2=s['G_co2'])
    for k,v in t.items(): C[m.species_index[k]]=v
    A.append(np.asarray(m.rates(jnp.asarray(C),jnp.asarray(p),{'T':jnp.asarray([308.15])},0))[:22])
R=np.array(q['rates']); print('adm1 scaled: worst relative rate difference',(abs(np.array(A)-R)/abs(R)).max(), 'idle',(R==0).sum())
def st(q,m,p,SP,alk):
    S=np.array(q['st']); a=np.asarray(m.compute_stoich(jnp.asarray(p)))[:len(S)]; d=[(abs(a[i,m.species_index[k]]-S[i,q['cmps'].index(n)]*(alk if n=='S_ALK' else 1)),q['ids'][i],n) for k,n in SP.items() for i in range(len(S))]; return sorted(d,reverse=True)[:3]
q['st']=q['st'][:22]; print('adm1 matrix',st(q,m,p,{k:k for k in LIQ},1))
m=aquakin.load_model('asm2d'); p=np.array(m.default_parameters())
for k,(n,v) in P2.items(): p[m.param_index[k]]=v*(1e-3 if k in ALK2 else 1)
print('asm2d matrix',st(Q['asm2db'],m,p,SP2,1/12e3))
