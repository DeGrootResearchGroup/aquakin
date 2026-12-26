"""ADM1DigesterUnit on the BSM2 test feed against the published steady state (Rosen & Jeppsson 2006, Table of the
BSM2 ADM1 implementation), its gas flow, and the COD balance by hand (feed COD = effluent + CH4/H2 out).
Two half-size digesters in parallel (V_gas is a model parameter: set 150) must equal one."""
from tiny import *
from aquakin.plant import *
from aquakin.plant.biogas import digester_gas
warnings.simplefilter('ignore')
adm1=aquakin.load_model('adm1')
F=dict(S_su=.01,S_aa=.001,S_fa=.001,S_va=.001,S_bu=.001,S_pro=.001,S_ac=.001,S_h2=1e-8,S_ch4=1e-5,S_IC=.04,S_IN=.01,S_I=.02,X_c=2.,X_ch=5.,X_pr=20.,X_li=5.,X_aa=.01,X_fa=.01,X_c4=.01,X_pro=.01,X_ac=.01,X_h2=.01,X_I=25.,S_cat=.04,S_an=.02)
R=dict(S_su=.0119548,S_aa=.0053147,S_fa=.0986214,S_va=.0116250,S_bu=.0132507,S_pro=.0157837,S_ac=.1976297,S_h2=2.359e-7,S_ch4=.0550887,S_IC=.1526778,S_IN=.1302298,S_I=.3286976,X_c=.3086976,X_ch=.0279472,X_pr=.1025741,X_li=.0294830,X_su=.4201660,X_aa=1.1791717,X_fa=.2430353,X_c4=.4319211,X_pro=.1373059,X_ac=.7605627,X_h2=.3170229,X_I=25.6173953,S_gas_h2=1.024e-5,S_gas_ch4=1.6256072,S_gas_co2=.0141505)
def one(V=3400.,n=1,clock='d',cond={'T':308.15}):
    f=1. if clock=='d' else 24.
    p=Plant('x',time_unit=clock)
    if n==2: p.add_unit(RatioSplitter('s',adm1,{'a':.5,'b':.5})); p.add_influent('feed',adm1.influent(F,Q=170.,T=290.),to='s.in')
    for i in range(n):
        p.add_unit(ADM1DigesterUnit(f'd{i}',adm1,volume=V/n,conditions=cond))
        if n==2: p.connect('s.'+'ab'[i],f'd{i}')
        else: p.add_influent('feed',adm1.influent(F,Q=170.,T=290.),to='d0')
    return p
p=one(); pr=p.default_parameters(); ss=p.steady_state(); print('conv',ss.converged)
st=p.named_state(ss.state)['d0']
print('worst vs reference',sorted(((abs(st[k]/v-1),k,st[k],v) for k,v in R.items()),reverse=True)[:5])
s=p.solve((0.,2.),t_eval=jnp.asarray([0.,1.,2.]),y0=ss.state,balance=True); g=p.digester_gas(s); print('GOT Q',float(g.Q[-1]),'p',float(g.p_ch4[-1]),float(g.p_co2[-1]),float(g.p_h2[-1]),'ch4 kg/d',float(g.ch4[-1]),'RIGHT 2955.70, .65077, .36255, 1.6e-5; methane by COD balance:')
cod=[k for k in F if k not in('S_IC','S_IN','S_cat','S_an')]
cin=170*sum(F[k] for k in cod); cout=170*sum(st[k] for k in cod+['X_su'])
print('  (COD in-out)/64*16=',(cin-cout)/4, 'incl dissolved ch4')
mb=p.mass_balance(s); print({k:(v.inflow,v.outflow,v.gas,v.accumulation,v.imbalance) for k,v in mb.components.items()}, cin*2*1e3)
print('pH',float(p.units['d0'].operating_pH(ss.state,p._params_for_unit('d0',pr))),'RIGHT 7.4655')
q=one(n=2); ov={'adm1.V_gas':150.,'adm1.k_P':25000.}
sq=q.steady_state(q.parameter_values(ov)); A=q.named_state(sq.state); print('parallel halves vs one, max rel',max(abs(A[d][k]-st[k])/(abs(st[k])+1e-12) for d in('d0','d1') for k in st))
s2=q.solve((0.,1.),y0=sq.state,params=q.parameter_values(ov)); g2=q.digester_gas(s2); print('parallel: digester_gas GOT',float(g2.Q[-1]),'(first only, #1991)')
h=one(clock='h'); sh=h.steady_state(); B=h.named_state(sh.state)['d0']; print('hour clock max rel',max(abs(B[k]-st[k])/(abs(st[k])+1e-12) for k in st)); gh=h.digester_gas(h.solve((0.,1.),y0=sh.state)); print('hour clock gas GOT',float(gh.Q[-1]),float(gh.ch4[-1]),'RIGHT',float(g.Q[-1]),float(g.ch4[-1]))
