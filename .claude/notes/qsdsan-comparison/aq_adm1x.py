import json,warnings,sys; warnings.filterwarnings('ignore')
import numpy as np
import aquakin.core.ph_solver as ps
from cases import *
q=json.load(open('qs_adm1x.json')); co3=sys.argv[1]=='co3'
D=[v for v in vars(ps).values() if isinstance(v,dict) and 'co3_2' in v][0]
if not co3: D['co3_2']=(60.0,0.0)
import aquakin, jax.numpy as jnp
m=aquakin.load_model('adm1'); p=np.array(m.default_parameters())
if not co3:
    K=dict(pKa_IN=-np.log10(q['Ka'][1]),pKa_co2=-np.log10(q['Ka'][2]),K_H_h2=q['KH'][0],K_H_ch4=q['KH'][1],K_H_co2=q['KH'][2],R_T=.083145*308.15)
    for k,v in K.items(): p[m.param_index[k]]=v
    for k,pk in (('w',0),('nh',1),('co3_1',2)):
        if k in D: D[k]=(-np.log10(q['Ka'][pk]),0.0)   # value at 35 C, no temperature term: removes the gas-constant rounding
print(list(D))
ra=[]
for s in S3:
    C=np.zeros(m.n_species); t={k:s[k] for k in LIQ}; t.update(S_gas_h2=16*s['G_h2'],S_gas_ch4=64*s['G_ch4'],S_gas_co2=s['G_co2'])
    for k,v in t.items(): C[m.species_index[k]]=v
    ra.append(np.asarray(m.rates(jnp.asarray(C),jnp.asarray(p),{'T':jnp.asarray([308.15])},0))[:22])
ra=np.array(ra); rq=np.array(q['rates']); d=np.abs(ra-rq)/np.abs(rq)
for i in range(3): print(i,q['pH'][i],'max rel',d[i].max(),q['ids'][d[i].argmax()],' uptake_acetate',d[i][10],' transfers',d[i][19:])
