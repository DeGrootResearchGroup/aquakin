"""QSDsan ADM1 rates with round molar masses (12, 14, 16, 64, 112, 160, 208) in place of exact ones."""
import json,warnings; warnings.filterwarnings('ignore')
import numpy as np
from qsdsan import process_models as pc
from cases import *
import sys,qsdsan.process_models._adm1 as A
if len(sys.argv)>1:
    _b=A.brenth; A.brenth=lambda f,a,b,args,xtol,maxiter:_b(f,a,b,args=args,xtol=1e-22,rtol=1e-15,maxiter=500)
c=pc.create_adm1_cmps(); m=pc.ADM1(); par=m.rate_function._params
u=np.ones(27)
for k,w in dict(S_va=208,S_bu=160,S_pro=112,S_ac=64,S_h2=16,S_ch4=64,S_IC=12,S_IN=14).items(): u[c.index(k)]=1/w
par['unit_conv']=u; R=[];H=[]
for s in S3:
    y=np.zeros(32)
    for i,k in enumerate(LIQ): y[i]=s[k]*(12 if k=='S_IC' else 14 if k=='S_IN' else 1)
    y[27:30]=[s['G_h2'],s['G_ch4'],s['G_co2']]; y[30]=170; y[31]=308.15
    r=m.rate_function(y); r[21]/=12; R.append(r.tolist()); H.append(par['root'].data['pH'])
KH=par['KH']*u[7:10]
json.dump(dict(ids=list(m.IDs),rates=R,pH=H,Ka=par['Ka'].tolist(),KH=KH.tolist()),open('qs_adm1x.json','w'))
