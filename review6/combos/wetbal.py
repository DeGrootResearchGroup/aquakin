"""BSM2 storm with bypass, days 7-14 from the saved day-7 state, balance=True: the library's solver-integrated COD terms against wet.py's hand terms."""
import sys,os,pickle; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from plants import *; from aquakin.plant.bsm import *
H=os.path.dirname(os.path.abspath(__file__)); S=pickle.load(open(H+'/wet/h_bsm2_bypass_storm_as_is.pkl','rb'))[0][3]
a=mod('adm1'); m=bsm2_asm1_model(); p=build_bsm2(m,a,do_control=True,bypass=InfluentBypass()); p.add_influent('feed',load_bsm2_influent('storm',m)); q=bsm2_parameters(m,a)
s=p.solve((7.,14.),jnp.linspace(7,14,673),params=q,y0=jnp.asarray(S['state'][672]),integrator=aquakin.IntegratorConfig(max_steps=500_000),balance=True); print('end state vs full run',float(np.max(np.abs(np.asarray(s.state[-1])-S['state'][-1])/np.maximum(np.abs(S['state'][-1]),1e-3))))
b=p.mass_balance(s,params=q); print(b.summary()); c=b['COD']; print(c.inflow,c.outflow,c.gas,c.accumulation,c.imbalance); print(c.accumulation_by_unit,c.inflow_by_source,c.outflow_by_outlet,b.gas_detail); print({k[4:-1]:v for k,v in S.items() if k.startswith('cod[')})
