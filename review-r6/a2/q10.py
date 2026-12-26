from q7 import P
from lib import *
from q5 import b
print("=======q10")
A='''
model: {name: alg}
species:
  - {name: N, units: g/m3, default_concentration: 40.0}
  - {name: X_ALG, units: g/m3, default_concentration: 100.0}
conditions:
  - {name: I, units: UU, default: 200.0}
parameters:
  mu: {value: 1.6, units: 1/d}
  KI: {value: 100.0, units: UU}
  kd: {value: 0.1, units: 1/d}
reactions:
  - {name: g, rate: "mu*monod({I},KI)*[X_ALG]", stoichiometry: {X_ALG: 1, N: -0.08}}
  - {name: d, rate: "kd*[X_ALG]", stoichiometry: {X_ALG: -1}}
'''
for uu in ("umol/m2/s","W/m2","umol/(m2.s)","uE/m2/s"):
    m,ws=load(A.replace("UU",uu)); print(uu,"time_unit",m.time_unit, m.check_units()); 
    def pl(tu):
        f={"d":1,"h":1/24}[tu]
        p=aquakin.Plant("p",time_unit=tu); p.add_unit(aquakin.CSTRUnit("t",m,volume=100.,input_port_names=["in"],conditions={"I":200.})); p.add_influent("f",m.influent({"N":40.},Q=50.*f if m.time_unit is None else 50.,T=293.15),to="t.in")
        s=p.solve(t_span=(0,2/f)); return np.asarray(s.state[-1])
    P(uu+" plant d",lambda: pl("d")); P(uu+" plant h",lambda: pl("h")); 
    def cu():
        p=aquakin.Plant("p",time_unit="h"); p.add_unit(aquakin.CSTRUnit("t",m,volume=100.,input_port_names=["in"],conditions={"I":200.})); p.add_influent("f",m.influent({"N":40.},Q=50.),to="t.in"); return str(p.check_units())[:600]
    P("check",cu)
print("exact X after 2 d: ",100*math.exp((1.6*2/3-.1-.5)*2))
P("expr shadow local",lambda: dc(load(b(rate="q*[A]",rx="  - {name: z, rate: 'q*[B]', parameters: {q: {value: 9.0}}, stoichiometry: {B: -1}}").replace("reactions:","expressions: {q: 'k*2'}\nreactions:"))[0]))
P("local+model shadows",lambda: dc(load(b(rx="  - {name: z, rate: 'k*[B]', parameters: {k: {value: 9.0}}, stoichiometry: {B: -1}}"))[0]))
P("expr k uses local k2 in z",lambda: dc(load(b(rate="K*[A]",rx="  - {name: z, rate: 'q*[B]', parameters: {k2: {value: 9.0}}, stoichiometry: {B: -1}}").replace("reactions:","expressions: {q: 'k2*2'}\nreactions:"))[0]))
