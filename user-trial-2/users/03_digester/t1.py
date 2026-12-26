import aquakin
from aquakin.plant import *
import aquakin.plant as ap
m=aquakin.load_model("adm1")
try:
    HeadspaceDigesterUnit("d",m,volume=2500.,gas_volume=250.,conditions={"T":308.15})
    print("headspace ok")
except Exception as e: print(type(e).__name__,e)
p=ap.Plant("dig",time_unit="d")
u=ap.ADM1DigesterUnit("digester",m,volume=2500.,conditions={"T":308.15},input_port_names=["feed"])
p.add_unit(u)
feed=dict(X_ch=8.,X_pr=9.,X_li=8.,X_I=18.,S_IN=0.02,S_IC=0.02,S_cat=0.02)
p.add_influent("sludge",ap.InfluentSeries.constant(m,Q=125.,**feed),to="digester.feed")
print([n for n in p.parameter_names() if 'V_' in n or 'T' in n or n.startswith('dig')])
print([x for x in dir(p) if x[0]!='_'])
ss=p.steady_state()
print(ss)
print(type(ss),[x for x in dir(ss) if x[0]!='_'])
try: print({k:float(v) for k,v in ss.to_dict().items()})
except Exception as e: print(repr(e))
print([x for x in dir(ap) if 'gas' in x.lower()], [x for x in dir(aquakin) if 'gas' in x.lower() or 'methane' in x.lower()])
print("=======")
help(p.digester_gas)
print(ap.biogas, [x for x in dir(ap.biogas) if x[0]!='_']); 
g0=p.named_state(ss.state)["digester"]; print(g0)
pn=p.parameter_names(); pr=p.default_parameters()
import numpy as np
for n in ['adm1.V_gas','adm1.V_liq','adm1.k_P','digester.T']: print(n,float(pr[pn.index(n)]))
sol=p.solve(t_span=(0.,2.),t_eval=np.array([0.,1.,2.]),y0=ss.state)
g=p.digester_gas(sol); print(g)
print([x for x in dir(g) if x[0]!='_'])
print(p.check())
try: print(p.evaluate(sol))
except Exception as e: print(type(e).__name__,e)
