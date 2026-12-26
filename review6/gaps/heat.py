"""HeatBalanceTemperature on CSTR, MBR, IFAS, UV and chlorine units. RIGHT: (a) T from dT/dt=Q/V(Tin-T) in closed form;
(b) with the tank T state at Ta and the feed at Tb, the tank's dC/dt equals that of the same plant without the model fed at Ta."""
from gp import *
from aquakin.plant import HeatBalanceTemperature
print(aquakin.__file__)
m1=aquakin.load_model('asm1'); Ta,Tb=283.15,293.15
S0={'XB_H':2000.,'XB_A':150.,'SND':5.,'SALK':7.,'SNH':10.,'SO':2.,'SS':5.,'XS':50.,'SNO':3.}
def feed(T): return m1.influent({"SS":60.,"SNH":30.,"SALK":7.,"SND":10.},Q=1000.,T=T)
AE=aquakin.Aeration(kla=100.,temperature_correction=True)
def unit(w,T):
    c={'T':T}; i=m1.concentrations(S0)
    if w=='mbr': return MBRUnit('u',m1,500.,waste_flow=20.,conditions=c,aeration=AE,initial_concentrations=i)
    if w=='cstr': return aquakin.CSTRUnit('u',m1,500.,['feed'],conditions=c,aeration=AE)
    if w=='ifas': return IFASUnit('u',m1,500.,['feed'],500.,.5,2e-4,n_layers=4,conditions=c,aeration=AE,biofilm_initial=m1.concentrations({**S0,'XB_H':1e4,'XB_A':1e3}))
def pl(w,Tin,heat,Tstat=Ta):
    p=aquakin.Plant('h',time_unit='d')
    if heat: p.set_temperature_model(HeatBalanceTemperature())
    p.add_unit(unit(w,Tstat)); p.add_influent('feed',feed(Tin),to='u.feed'); return p
if __name__=='__main__':
  for w in ('cstr','mbr','ifas'):
      A=pl(w,Tb,True); B=pl(w,Ta,False,Tstat=Ta); ov={'u':m1.concentrations(S0)} if w=='cstr' else None; ya=A.initial_state(ov); yb=B.initial_state(ov); print(w,'T state',ya[-1])
      ra=np.asarray(A._rhs(0.,ya,A.default_parameters())); rb=np.asarray(B._rhs(0.,yb,B.default_parameters())); n=len(yb); d=np.abs(ra[:n]-rb).max()/np.abs(rb).max(); print('  dC/dt','OK' if d<1e-10 else '***DIFF',d,'dT/dt GOT',ra[-1],'RIGHT',1000/500*(Tb-Ta))
      C=pl(w,Tb,False,Tstat=Ta); C.initial_state(); print('  (without the model at Tb the difference is',np.abs(np.asarray(C._rhs(0.,yb,C.default_parameters()))-rb).max()/np.abs(rb).max(),')')
      s=A.solve((0.,1.),jnp.array([.25,.5,1.])); print('  T GOT',np.asarray(s.state)[:,-1],'RIGHT',Tb+(Ta-Tb)*np.exp(-2*np.array([.25,.5,1.])),'outlet',np.asarray(A.stream(s,'u.'+A.units['u'].output_ports[0]).T))
