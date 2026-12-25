import json,sys,os,warnings; warnings.filterwarnings('ignore')
import numpy as np, qsdsan as qs, exposan
from qsdsan import process_models as pc, unit_operations as su, WasteStream, System
from cases import *
D=os.path.dirname(exposan.__file__); w=sys.argv[1] if len(sys.argv)>1 else ""
def asm1(bsm):
    c=pc.create_asm1_cmps()
    if bsm: c.S_ALK.i_charge=-1/12; c.S_NO.i_charge=-1/14; c.S_NH.i_charge=1/14
    return c,pc.ASM1(**{q:v for q,v in P1.values()},path=D+'/bsm1/data/'+('_asm1_bsm1.tsv' if bsm else '_asm1.tsv'))
def asm2d(b=False):
    c=pc.create_asm2d_cmps(); x={}
    if b:
        c.S_NO3.i_COD=-64/14; c.S_N2.i_COD=-24/14; c.S_NH4.i_charge=1/14; c.S_NO3.i_charge=-1/14; c.S_PO4.i_charge=-1.5/31; c.S_A.i_charge=-1/64; c.S_ALK.i_charge=-1/12
        import qsdsan; t=open(os.path.dirname(qsdsan.__file__)+'/data/process_data/_asm2d.tsv').read().replace('-3.45\t?','%r\t%r'%(-106.8/31,150.8/31)).replace('3.45\t?','%r\t%r'%(106.8/31,-150.8/31)); open('asm2db.tsv','w').write(t); x=dict(path='asm2db.tsv')
    kw={q:v for q,v in P2.values()}; kw['f_XI_PAO']=kw['f_XI_AUT']=kw['f_XI_H']; kw['iN_SI']=.01
    return c,pc.ASM2d(**kw,**x)
def conc(SP,s): return {SP[k]:v*(12 if k=='SALK' else 1) for k,v in s.items()}
B1=dict(SI=30,SS=60,XI=25,XS=200,XB_H=500,XB_A=100,XP=50,SO=8,SNO=20,SNH=30,SND=4,XND=10,SALK=7)
B2=dict(SO2=8,SF=30,SA=20,SI=30,SNH4=20,SN2=0,SNO3=15,SPO4=5,SALK=7,XI=1000,XS=150,XH=1000,XPAO=300,XPP=60,XPHA=10,XAUT=80,XMeOH=20,XMeP=5)
F1=dict(SI=30,SS=69.5,XI=51.2,XS=202.32,XB_H=28.17,XB_A=1,SNH=31.56,SND=6.95,XND=10.59,SALK=7)
F2=dict(SF=30,SA=20,SI=30,SNH4=16,SPO4=3.6,SALK=5,XI=25,XS=125,XH=30,XPAO=5,XAUT=1)
if __name__=='__main__':
    kind,mod=w.split('_',1); c,m=asm1(mod=='asm1b') if mod.startswith('asm1') else asm2d(mod=='asm2db'); SP=SP1 if mod.startswith('asm1') else SP2
    B,F=(B1,F1) if SP is SP1 else (B2,F2); te=np.array([0,.01,.05,.1,.25,.5,1.])
    if kind=='batch':
        u=su.BatchExperiment('BE',model=m); u.set_init_conc(**conc(SP,B))
        u.simulate(t_span=(0,1e-6),method='LSODA'); from scipy.integrate import solve_ivp
        y0=np.append(u._concs,0.)
        def f(t,y): u.ODE(t,None,y,None); return u._dstate.copy()
        r=solve_ivp(f,(0,1),y0,t_eval=te,method='LSODA',rtol=1e-10,atol=1e-11); assert r.success
        Y=r.y.T; t=r.t
    else:
        do=[k for k in c.IDs if k in('S_O','S_O2')][0]
        aer=pc.DiffusedAeration('aer',do,KLa=120,DOsat=8.0,V=1000)
        inf=WasteStream('inf',T=293.15); inf.set_flow_by_concentration(200,conc(SP,F),units=('m3/d','mg/L'))
        u=su.CSTR('CSTR',ins=inf,V_max=1000,DO_ID=do,aeration=aer,suspended_growth_model=m)
        st={k:v for k,v in conc(SP,B).items()}; st[do]=2; u.set_init_conc(**st)
        s=System('s',path=(u,)); s.set_dynamic_tracker(u)
        s.simulate(t_span=(0,400),t_eval=[0,300,400],method='BDF',rtol=1e-9,atol=1e-9)
        Y=np.array([u._state]); t=[400.]
    n=len(c.IDs); json.dump(dict(t=list(map(float,t)),ids=list(c.IDs),Y=np.asarray(Y)[:,:n].tolist()),open(f'qd_{w}.json','w')); print(w,np.shape(Y),'ok')
