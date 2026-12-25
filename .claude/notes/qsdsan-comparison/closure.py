"""COD, N, P, charge (and C) closure of each code's matrix with one common, exact set of contents."""
import json,warnings; warnings.filterwarnings('ignore'); import numpy as np, aquakin
from cases import *
Q=json.load(open('qs_rates.json')); no3,n2=-64/14,-24/14
def rep(tag,S,names,cols,W):
    for q,w in W.items():
        r=S@np.array([w.get(c,0.) for c in cols]); i=np.abs(r).argmax(); print('%-22s %-6s max |imbalance| %.1e  %s'%(tag,q,abs(r[i]),names[i] if abs(r[i])>1e-9 else ''))
def pair(tag,name,P,SP,alkset,W,alk):
    m=aquakin.load_model(name); p=np.array(m.default_parameters())
    for k,(q,v) in P.items(): p[m.param_index[k]]=v*(1e-3 if k in alkset else 1)
    S=np.asarray(m.compute_stoich(p)); inv=[SP.get(s,s) for s in m.species]; S=S.copy()
    if 'S_ALK' in inv: S[:,inv.index('S_ALK')]*=alk
    if 'S_N2' not in inv: S=np.c_[S,-S[:,inv.index('S_NO')]*np.array([i==1 for i in range(len(S))])]; inv=inv+['S_N2']
    rep('aquakin '+name,S,list(m.reaction_names),inv,W)
    q=Q[tag]; T=np.array(q['st']); 
    rep('QSDsan  '+tag,T*np.array([1/12 if c=='S_ALK' else 1 for c in q['cmps']]),q['ids'],q['cmps'],W)
org=['S_I','S_S','X_I','X_S','X_BH','X_BA','X_P']
W1=dict(COD={**{k:1 for k in org},'S_O':-1,'S_NO':no3,'S_N2':n2},N={'X_BH':.08,'X_BA':.08,'X_P':.06,'X_I':.06,'S_NO':1,'S_NH':1,'S_ND':1,'X_ND':1,'S_N2':1},charge={'S_NO':-1/14,'S_NH':1/14,'S_ALK':-1})
pair('asm1_exposan','asm1',P1,SP1,(),W1,1); pair('asm1_bsm1st','asm1',P1,SP1,(),W1,1)
W2=dict(COD={**{k:1 for k in 'S_F S_A S_I X_I X_S X_H X_PAO X_PHA X_AUT'.split()},'S_O2':-1,'S_NO3':no3,'S_N2':n2},
 N={'S_I':.01,'S_F':.03,'X_I':.02,'X_S':.04,'X_H':.07,'X_PAO':.07,'X_AUT':.07,'S_NH4':1,'S_NO3':1,'S_N2':1},
 P={'S_F':.01,'X_I':.01,'X_S':.01,'X_H':.02,'X_PAO':.02,'X_AUT':.02,'S_PO4':1,'X_PP':1,'X_MeP':31/150.8},
 charge={'S_NH4':1/14,'S_NO3':-1/14,'S_PO4':-1.5/31,'S_A':-1/64,'X_PP':-1/31,'S_ALK':-1})
pair('asm2d','asm2d',P2,SP2,ALK2,W2,1e3)
m=aquakin.load_model('adm1'); S=np.asarray(m.compute_stoich(m.default_parameters()))[:19]; cols=list(m.species)
C=dict(S_su=.0313,S_aa=.03,S_fa=.0217,S_va=.024,S_bu=.025,S_pro=.0268,S_ac=.0313,S_ch4=.0156,X_ch=.0313,X_pr=.03,X_li=.022,S_I=.03,X_I=.03,X_c=.02786,S_IC=1,**{k:.0313 for k in 'X_su X_aa X_fa X_c4 X_pro X_ac X_h2'.split()})
b='X_su X_aa X_fa X_c4 X_pro X_ac X_h2'.split(); N=dict(S_aa=.007,X_pr=.007,S_I=.06/14,X_I=.06/14,X_c=.0376/14,S_IN=1,**{k:.08/14 for k in b})
W3=dict(COD={k:1 for k in LIQ if k not in('S_IC','S_IN','S_cat','S_an')},C=C,N=N)
rep('aquakin adm1',S,list(m.reaction_names),cols,W3)
q=Q['adm1']; T=np.array(q['st'])[:19].copy(); T[:,q['cmps'].index('S_IC')]/=12.011; T[:,q['cmps'].index('S_IN')]/=14.0067; rep('QSDsan  adm1',T,q['ids'],q['cmps'],W3)
