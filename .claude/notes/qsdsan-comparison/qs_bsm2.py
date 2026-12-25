import json,sys,warnings; warnings.filterwarnings('ignore')
import numpy as np, time; t0=time.time()
from exposan.bsm2 import system as b
V=set(sys.argv[3].split('+')); src=open(b.__file__).read(); n0=len(src)
def rep(a,c):
    global src; assert src.count(a)>=1,a; src=src.replace(a,c,1)
if 'dew' in V: rep('TSS_removal_perc=96.29','TSS_removal_perc=98')
if 'flow' in V: rep('split=[0.6, 0.4]','fixed_flows={0: Q_intr}'); rep('Q = 20648.361','Q = 20648.')
if 'bsm' in V: rep("os.path.join(bsm1_path, '_asm1.tsv')","os.path.join(bsm1_path, '_asm1_bsm1.tsv')"); rep("    asm1 = pc.ASM1(components=cmps_asm1","    cmps_asm1.S_ALK.i_charge=-1/12; cmps_asm1.S_NO.i_charge=-1/14; cmps_asm1.S_NH.i_charge=1/14\n    asm1 = pc.ASM1(components=cmps_asm1")
import types; b=types.ModuleType('exposan.bsm2.patched'); b.__file__='x'; sys.modules[b.__name__]=b; exec(compile(src,'patched','exec'),b.__dict__)
s=b.create_system(kind='bsm2',reactor_model='CSTR'); U=s.flowsheet.unit
if 'pvap' in V: U.AD1.p_vapor=lambda convert_to_bar=True: .0313*np.exp(5290*(1/298.15-1/308.15)); U.AD1._S_vapor=U.AD1.ideal_gas_law(p=U.AD1.p_vapor())
if 'carbon' in V or 'mole' in V:
    c=U.AD1.components; m=U.AD1.model; S=m.stoichio_eval().astype(float); ic,i_n=c.index('S_IC'),c.index('S_IN')
    C=dict(S_su=.0313,S_aa=.03,S_fa=.0217,S_va=.024,S_bu=.025,S_pro=.0268,S_ac=.0313,S_ch4=.0156,X_ch=.0313,X_pr=.03,X_li=.022,S_I=.03,X_I=.03,X_c=.02786,**{k:.0313 for k in 'X_su X_aa X_fa X_c4 X_pro X_ac X_h2'.split()})
    if 'carbon' in V: S[:19,ic]=-sum(S[:19,c.index(k)]*x for k,x in C.items())*12.011
    if 'mole' in V: S[:19,i_n]*=14.0067/14; m.set_KS_IN(1e-4*14.0067/14)
    m.__dict__['stoichio_eval']=lambda: S
s.simulate(state_reset_hook='reset_cache',t_span=(0,float(sys.argv[2])),method='RK23'); print('spinup',time.time()-t0,flush=True)
from ptc import steady; steady(s,tmax=float(sys.argv[1]),every=3)
u=s.flowsheet.unit; o={}
for n in ('A1','A2','O1','O2','O3','AD1'): o[n]={i:float(v) for i,v in u[n].state.items()}
for x in s.streams:
    if x.state is not None: o['s:'+x.ID+':'+str(x.source)+'>'+str(x.sink)]={i:float(v) for i,v in zip([*x.components.IDs,'Q'],x.state)}
o['q_gas']=float(u.AD1._q_gas); o['C2']=[float(v) for v in u.C2._state]
json.dump(o,open(f'qb2_{sys.argv[3]}.json','w'))
print(time.time()-t0,'dmax',{n:float(np.abs(u[n]._dstate[:-1]).max()) for n in ('A1','O3','AD1')},list(o)); print(o['O3']); print(o['AD1'])
