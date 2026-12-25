import json,warnings,os; warnings.filterwarnings('ignore')
import numpy as np, exposan
from qsdsan import process_models as pc
from cases import *
D=os.path.dirname(exposan.__file__); out={}
def asm1(tag,P,path,bsm=False):
    c=pc.create_asm1_cmps()
    if bsm: c.S_ALK.i_charge=-1/12; c.S_NO.i_charge=-1/14; c.S_NH.i_charge=1/14
    m=pc.ASM1(**{q:v for q,v in P.values()},**({'path':path} if path else {}))
    R=[]
    for s in S1:
        y=np.zeros(len(c.IDs)+2)
        for k,v in s.items(): y[c.index(SP1[k])]=v*(12 if k=='SALK' else 1)
        R.append(m.rate_function(y).tolist())
    out[tag]=dict(ids=list(m.IDs),cmps=list(c.IDs),st=m.stoichio_eval().astype(float).tolist(),rates=R)
f=D+'/bsm1/data/'
for n,P in (('',P1),('_s',P1s)):
    asm1('asm1_default'+n,P,None); asm1('asm1_exposan'+n,P,f+'_asm1.tsv'); asm1('asm1_bsm1st'+n,P,f+'_asm1_bsm1.tsv',True)
for n,P in (('',P2),('_s',P2s)):
    c=pc.create_asm2d_cmps(); kw={q:v for q,v in P.values()}
    kw['f_XI_PAO']=kw['f_XI_AUT']=kw['f_XI_H']; kw['iN_SI']=.01
    m=pc.ASM2d(**kw); R=[]
    for s in S2:
        y=np.zeros(len(c.IDs)+2)
        for k,v in s.items(): y[c.index(SP2[k])]=v*(12 if k=='SALK' else 1)
        R.append(m.rate_function(y).tolist())
    out['asm2d'+n]=dict(ids=list(m.IDs),cmps=list(c.IDs),st=m.stoichio_eval().astype(float).tolist(),rates=R)
c=pc.create_adm1_cmps(); m=pc.ADM1(); R=[];X=[]
par=m.rate_function._params
for s in S3:
    y=np.zeros(32); 
    for i,k in enumerate(LIQ): y[i]=s[k]*(12.011 if k=='S_IC' else 14.0067 if k=='S_IN' else 1)
    y[27:30]=[s['G_h2'],s['G_ch4'],s['G_co2']]; y[30]=170; y[31]=308.15
    R.append(m.rate_function(y).tolist()); X.append({k:np.asarray(v).tolist() for k,v in par['root'].data.items()})
out['adm1']=dict(ids=list(m.IDs),cmps=list(c.IDs),st=m.stoichio_eval().astype(float).tolist(),rates=R,extra=X,conv=par['unit_conv'].tolist(),Ka=par['Ka'].tolist(),KH=par['KH'].tolist())
json.dump(out,open('qs_rates.json','w'))
