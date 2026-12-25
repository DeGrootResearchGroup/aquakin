import json,warnings,sys; warnings.filterwarnings('ignore'); import numpy as np
import qsdsan.process_models._adm1 as A
from qsdsan import process_models as pc
from adm1s_common import *; import qs_dyn as D
_b=A.brenth; A.brenth=lambda f,a,b,args,xtol,maxiter:_b(f,a,b,args=args,xtol=1e-22,rtol=1e-15,maxiter=500)
c,m=D.asm2d(True); o={'asm2db':dict(ids=list(m.IDs),cmps=list(c.IDs),st=m.stoichio_eval().astype(float).tolist())}
c=pc.create_adm1_cmps(); m=pc.ADM1(**{q:v for q,v in Ks.values()},**{'pH_limits_'+k:v for k,v in PH.items()}); par=m.rate_function._params; u=np.ones(27)
for k,w in dict(S_va=208,S_bu=160,S_pro=112,S_ac=64,S_h2=16,S_ch4=64,S_IC=12,S_IN=14).items(): u[c.index(k)]=1/w
par['unit_conv']=u; R=[]
for s in S3:
    y=np.zeros(32)
    for i,k in enumerate(LIQ): y[i]=s[k]*(12 if k=='S_IC' else 14 if k=='S_IN' else 1)
    y[27:30]=[s['G_h2'],s['G_ch4'],s['G_co2']]; y[30]=170; y[31]=308.15; r=m.rate_function(y); r[21]/=12; R.append(r.tolist())
S=m.stoichio_eval().astype(float); C=dict(S_su=.0313,S_aa=.03,S_fa=.0217,S_va=.024,S_bu=.025,S_pro=.0268,S_ac=.0313,S_ch4=.0156,X_ch=.0313,X_pr=.03,X_li=.022,S_I=.03,X_I=.03,X_c=.02786,**{k:.0313 for k in 'X_su X_aa X_fa X_c4 X_pro X_ac X_h2'.split()})
S[:19,c.index('S_IC')]=-sum(S[:19,c.index(k)]*x for k,x in C.items()); S[:19,c.index('S_IN')]/=14
o['adm1s']=dict(ids=list(m.IDs),cmps=list(c.IDs),st=S.tolist(),rates=R,Ka=par['Ka'].tolist(),KH=(par['KH']*u[7:10]).tolist()); json.dump(o,open('qs_final.json','w'))
