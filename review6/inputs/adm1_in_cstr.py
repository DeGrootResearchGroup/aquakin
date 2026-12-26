"""An anaerobic tank of 900 m3 running adm1 as a CSTRUnit (or an MBRUnit: an AnMBR) instead of an ADM1DigesterUnit.
RIGHT: methane by the COD balance (feed COD - liquid effluent COD)/4 kg CH4/d at steady state; and the same unit with the model's
V_liq parameter set to the tank's own volume by hand."""
from tiny import *
from aquakin.plant import *
from aquakin.plant.performance import evaluate_plant
warnings.simplefilter('ignore')
adm1=aquakin.load_model('adm1')
F=dict(S_su=.01,S_aa=.001,S_fa=.001,S_va=.001,S_bu=.001,S_pro=.001,S_ac=.001,S_h2=1e-8,S_ch4=1e-5,S_IC=.04,S_IN=.01,S_I=.02,X_c=2.,X_ch=5.,X_pr=20.,X_li=5.,X_aa=.01,X_fa=.01,X_c4=.01,X_pro=.01,X_ac=.01,X_h2=.01,X_I=25.,S_cat=.04,S_an=.02)
cod=[s for s in adm1.species if s not in('S_IC','S_IN','S_cat','S_an') and not s.startswith('S_gas')]
def plant(kind,V):
    p=Plant('x',time_unit='d'); c={'T':308.15}; X=[s for s in adm1.species if s.startswith('X_')]
    p.add_unit({'digester':lambda:ADM1DigesterUnit('u',adm1,volume=V,input_port_names=['feed'],conditions=c),'cstr':lambda:CSTRUnit('u',adm1,volume=V,input_port_names=['feed'],conditions=c),
     'mbr':lambda:MBRUnit('u',adm1,volume=V,waste_flow=V/45,rejection=.99,particulate_species=X,conditions=c)}[kind]())
    p.add_influent('feed',adm1.influent(F,Q=V/20,T=308.15),to='u.feed'); return p
for V in (900.,3400.,10000.):
  for kind in ('digester','cstr','mbr'):
    for fix in ((False,) if kind=='digester' else (False,True)):
      p=plant(kind,V); pr=p.parameter_values({'adm1.V_liq':V}) if fix else p.default_parameters()
      ss=p.steady_state(pr); s=p.solve((0.,1.),t_eval=jnp.asarray([0.,1.]),params=pr,y0=ss.state,balance=True)
      cin=V/20*sum(F.get(k,0.) for k in cod); cout=g=0
      for o in p.units['u'].output_ports:
          z=s.stream('u.'+o); cout+=float(z.Q[-1])*sum(float(z.C_named(k)[-1]) for k in cod); g+=float(z.Q[-1])*sum(float(z.C_named(k)[-1]) for k in('S_gas_ch4','S_gas_h2'))
      mb=p.mass_balance(s,components=('COD',)).components['COD']
      print(f"V={V:6.0f} {kind:9s}{'V_liq set' if fix else '         '} conv {bool(ss.converged)} CH4 GOT {float(p.digester_gas(s).ch4[-1]):8.1f} RIGHT {(cin-cout)/4:8.1f} kg/d; gas COD in the liquid outlets {g:6.1f} kg/d; mass_balance COD imbalance/inflow {mb.imbalance/mb.inflow:+.3f}")
print(plant('cstr',900.).check().summary())
