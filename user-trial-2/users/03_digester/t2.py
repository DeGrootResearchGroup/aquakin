exec(open("t1.py").read().split("ss=p.steady_state()")[0])
import numpy as np
pn=p.parameter_names()
def run(**kw):
    pr=np.array(p.default_parameters())
    for k,v in kw.items(): pr[pn.index(k.replace("__","."))]=v
    s=p.steady_state(params=pr)
    sol=p.solve(t_span=(0.,1.),t_eval=np.array([0.,1.]),y0=s.state,params=pr)
    g=p.digester_gas(sol); n=p.named_state(s.state)["digester"]
    print(kw, s.converged,"Q",float(g.Q[-1]),"ch4 kg/d",float(g.ch4[-1]),"pch4",float(g.p_ch4[-1]),"Sac",n['S_ac'],"S_gas_ch4",n["S_gas_ch4"])
    try: print("bal", str(p.mass_balance(sol))[:700])
    except Exception as e: print(repr(e))
run(); run(adm1__V_gas=250.); run(adm1__V_gas=250.,adm1__V_liq=2500.); run(adm1__V_gas=250.,adm1__V_liq=5000.)
run(digester__T=304.15,adm1__V_gas=250.)
try: ap.ADM1DigesterUnit("d",m,volume=2500.,gas_volume=250.)
except Exception as e: print(repr(e))
from aquakin.plant.biogas import DigesterGas
help(DigesterGas)
