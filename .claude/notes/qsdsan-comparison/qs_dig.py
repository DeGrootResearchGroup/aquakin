"""BSM2 digester alone in QSDsan: variants name the changed cause."""
import json,sys,warnings; warnings.filterwarnings('ignore')
import numpy as np
from qsdsan import process_models as pc, unit_operations as su, WasteStream, System
from cases import LIQ
v=set(sys.argv[1].split('+')); F=json.load(open('feed.json')); c=pc.create_adm1_cmps()
C=dict(S_su=.0313,S_aa=.03,S_fa=.0217,S_va=.024,S_bu=.025,S_pro=.0268,S_ac=.0313,S_ch4=.0156,X_ch=.0313,X_pr=.03,X_li=.022,S_I=.03,X_I=.03,X_c=.02786)
CW,NW=c.S_IC.chem_MW/c.S_IC.i_mass,c.S_IN.chem_MW/c.S_IN.i_mass
m=pc.ADM1(components=c)
S=m.stoichio_eval().astype(float); a=c.index('S_IC'); n=c.index('S_IN')
if 'carbon' in v:   # published carbon contents (kmol C per kg COD) close each row's inorganic carbon
    C.update({k:.0313 for k in 'X_su X_aa X_fa X_c4 X_pro X_ac X_h2'.split()})
    S[:19,a]=-sum(S[:19,c.index(k)]*x for k,x in C.items())*CW
if 'mole' in v:     # nitrogen contents as kg N on 14 g/mol, amounts as kmol on 14.0067
    S[:19,n]*=NW/14
m.__dict__['stoichio_eval']=lambda: S
u=su.AnaerobicCSTR('AD',ins=WasteStream('f',T=308.15),V_liq=3400,V_gas=300,T=308.15,model=m)
if 'pvap' in v: u.p_vapor=lambda convert_to_bar=True: .0313*np.exp(5290*(1/298.15-1/308.15)); u._S_vapor=u.ideal_gas_law(p=u.p_vapor())
u.algebraic_h2='odeh2' not in v
u.ins[0].set_flow_by_concentration(178.4674,{k:x*1e3*(CW if k=='S_IC' else NW if k=='S_IN' else 1) for k,x in F['in'].items() if x},units=('m3/d','mg/L'))

if 'mole' in v: m.set_KS_IN(1e-4*NW/14)
u.set_init_conc(**{k:x*1e3*(CW if k=='S_IC' else NW if k=='S_IN' else 1) for k,x in F['ref'].items() if k in LIQ})
s=System('s',path=(u,)); s.set_dynamic_tracker(u)
s.simulate(t_span=(0,600),method='BDF',rtol=1e-9,atol=1e-12)
y=u._state; o={k:float(y[c.index(k)]) for k in LIQ}; o['S_IC']/=CW; o['S_IN']/=NW
o.update(S_gas_h2=float(y[27]*16),S_gas_ch4=float(y[28]*64),S_gas_co2=float(y[29]),pH=float(m.rate_function._params['root'].data['pH']),q_gas=float(u._q_gas),pv=float(u.p_vapor()),Q=float(y[30]))
json.dump(o,open(f'dig_{sys.argv[1]}.json','w')); print(sys.argv[1],o['pH'],o['S_ac'],o['S_IC'],o['q_gas'],o['pv'],o['Q'])
