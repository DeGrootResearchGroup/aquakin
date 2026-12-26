import aquakin,re
from aquakin.core import nodes as N
from aquakin.utils.latex import to_latex
import math
m=aquakin.load_model('adm1'); P=m.petersen_matrix()
for r,t,l in zip(P.reactions,P.rates,P.rate_latex):
    if r in('uptake_acetate','transfer_co2'): print(r,'\nWRITTEN',t,'\nLATEX',l,'\n')
g=''.join(P.to_latex().splitlines()); print('in table export:', g.count(r'\mathrm{pH} - 0 - '))
import yaml,pathlib
d=yaml.safe_load((pathlib.Path(aquakin.__file__).parent/'models/adm1.yaml').read_text())
print({k:v for k,v in d['expressions'].items() if 'pKa' in v or 'Ka' in k})
v=dict(zip(m.parameters,m.default_parameters())) if hasattr(m,'parameters') else {}
print({k:x for k,x in v.items() if 'pKa' in str(k)})
T=308.15
for n,pk,dh in (('NH4',9.25,51965),('CO2',6.35,7646)):
    K=10**-pk*math.exp(dh/8.31446*(1/298.15-1/T)); x=math.log(K)/2.30259
    print(n,'right 1/(1+10^(pH+x))',1/(1+10**(7.26+x)),'printed 1/(1+10^(pH-0-x))',1/(1+10**(7.26-0-x)))
XS,XH,XP,KX=80,1500,900,.1; q=XS/(XH+XP); b=XS/XH+XP
print('tud default conc: right',q/(KX+q),'printed',b/(KX+b))
