import warnings, tempfile, os, math, itertools; warnings.simplefilter("ignore")
import aquakin, numpy as np, jax.numpy as jnp
d=tempfile.mkdtemp(); c=itertools.count()
def load(t):
    f=os.path.join(d,f"m{next(c)}.yaml"); open(f,"w").write(t)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); m=aquakin.load_model_from_file(f)
    return m,[str(x.message)[:120] for x in w if "unclosed" not in str(x.message)]
print("== f2: T declared 'deg C' with arrhenius()")
for u in ("degC","deg C","oC","degF"):
    m,w=load(f'''
model: {{name: a}}
species: [{{name: A, units: g/m3, default_concentration: 1.0}}]
conditions: [{{name: T, units: "{u}", default: 20.0}}]
parameters: {{A0: {{value: 8.0e+8, units: 1/d}}, Ea: {{value: 50000.0, units: J/mol}}}}
reactions: [{{name: r, rate: "arrhenius(A0, Ea)*[A]", stoichiometry: {{A: -1}}}}]
''')
    print(f"{u!r}: dA/dt =",float(m.dCdt(m.default_concentrations(),m.default_parameters(),m.default_conditions().fields,0)[0]),"load warnings",w,"check_units",m.check_units())
print("hand at 20 C:",-8e8*math.exp(-50000/8.314462618/293.15))
print("== f3: temperature condition not named T, in a plant fed at 10 C")
for n in ("T","Temp"):
    m,w=load(f'''
model: {{name: a}}
species: [{{name: A, units: g/m3, default_concentration: 4.0}}]
conditions: [{{name: {n}, units: K, default: 293.15}}]
parameters: {{k: {{value: 3.0, units: 1/d, temperature: {{theta: 1.1, ref_T: 293.15, condition: {n}}}}}}}
reactions: [{{name: r, rate: "k*[A]", stoichiometry: {{A: -1}}}}]
''')
    def plant(T):
        p=aquakin.Plant("p",time_unit="d"); p.add_unit(aquakin.CSTRUnit("t",m,volume=100.,input_port_names=["in"],conditions={n:293.15}))
        p.add_influent("f",m.influent({"A":4.},Q=100.,T=T),to="t.in"); return p
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        p=plant(283.15); a=float(p.steady_state().state[0]); q=plant(None).set_temperature(10.0); b=float(q.steady_state().state[0])
        print(n,"influent at 283.15 K:",round(a,3)," set_temperature(10):",round(b,3),"warnings",[str(x.message)[:100] for x in w],"check_units:",[i.detail[:80] for i in p.check_units().issues])
print("hand at 10 C:",round(4/(1+3*1.1**-10),3),"  at 20 C:",4/4)
print("== f4: light half-saturation in umol/m2/s, rates 1/d, hourly plant")
for u in ("umol/(m2.s)","umol/m2/s"):
    m,w=load(f'''
model: {{name: a}}
species: [{{name: X, units: g/m3, default_concentration: 100.0}}]
conditions: [{{name: I, units: {u}, default: 200.0}}]
parameters: {{mu: {{value: 1.6, units: 1/d}}, KI: {{value: 100.0, units: {u}}}}}
reactions: [{{name: g, rate: "mu*monod({{I}},KI)*[X]", stoichiometry: {{X: 1}}}}]
''')
    p=aquakin.Plant("p",time_unit="h"); p.add_unit(aquakin.CSTRUnit("t",m,volume=100.,input_port_names=["in"],conditions={"I":200.}))
    fi=m.influent({"X":0.},Q=50. if m.time_unit else 50/24); p.add_influent("f",fi,to="t.in")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); s=p.solve(t_span=(0,24.))
    print(u,"time_unit",m.time_unit,"X after 1 d",float(s.state[-1][0]),"warnings",[str(x.message)[:100] for x in w])
print("hand:",100*math.exp(1.6*2/3-.5))
