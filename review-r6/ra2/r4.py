import warnings,tempfile,os,math,sys; warnings.simplefilter("ignore")
import aquakin, numpy as np, jax.numpy as jnp
d=tempfile.mkdtemp(dir=".")
def load(t,n=[0]):
    n[0]+=1; f=os.path.join(d,f"m{n[0]}.yaml"); open(f,"w").write(t); return aquakin.load_model_from_file(f)
def run(tag,fn):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: x=fn()
        except Exception as e: x=(type(e).__name__,str(e)[:260])
    print(tag,x,"| warn",[str(i.message)[:160] for i in w if "unclosed" not in str(i.message)][:3],flush=True)
    return x
print(aquakin.__file__); print("== item 2: exact X after 1 d batch-fed growth, washing D=.5/d",100*math.exp(1.6*2/3-.5))
def algae(extra_u,use="monod({I},KI)",val=100.,cond='{name: I, units: "umol/m2/s", default: 200.0}',tu="d"):
    r=1.6 if tu=="d" else 1.6/24
    return load(f'''
model: {{name: a}}
species: [{{name: X, units: g/m3, default_concentration: 100.0}}]
conditions: [{cond}]
parameters: {{mu: {{value: {r}, units: 1/{tu}}}, KI: {{value: {val}, units: {extra_u}}}}}
reactions: [{{name: g, rate: "mu*{use}*[X]", stoichiometry: {{X: 1}}}}]
''')
def go(m,clock,Qper):
    s={"d":1.,"h":24.,"min":1440.}[clock]
    p=aquakin.Plant("p",time_unit=clock); p.add_unit(aquakin.CSTRUnit("t",m,volume=100.,input_port_names=["in"],conditions={c:float(m.default_conditions().fields[c][0]) for c in m.conditions_required}))
    p.add_influent("f",m.influent({"X":0.},Q=50./s if m.time_unit is None else 50.*Qper),to="t.in")
    x=float(p.solve(t_span=(0,s)).state[-1][0]); return round(x,3),"check:",[(i.severity,i.detail[:170]) for i in p.check().issues+p.check_units().issues if hasattr(i,"severity")][:3] if hasattr(p.check(),"issues") else p.check_units().summary()
for u,use,c in (("umol/m2/s","monod({I},KI)",'{name: I, units: "umol/m2/s", default: 200.0}'),("umol/(m2.s)","monod({I},KI)",'{name: I, units: "umol/m2/s", default: 200.0}'),("W/m2","monod({I},KI)",'{name: I, units: "W/m2", default: 200.0}'),("1/s","monod({I},KI)",'{name: I, units: "1/s", default: 200.0}'),("m2/s","monod({I},KI)",'{name: I, units: "m2/s", default: 200.0}'),("umol_m2_s","monod({I},KI)",'{name: I, units: "umol/m2/s", default: 200.0}')):
    m=run(f"load {u}",lambda:algae(u,use,cond=c))
    if isinstance(m,tuple): continue
    print("  time_unit",m.time_unit,"model.check_units",[str(x)[:200] for x in m.check_units()])
    for ck in ("d","h"): run(f"  plant {ck}",lambda:go(m,ck,1.))
    if u=="umol/m2/s":
        def nodecl():
            p=aquakin.Plant("p"); p.add_unit(aquakin.CSTRUnit("t",m,volume=100.,input_port_names=["in"],conditions={"I":200.})); p.add_influent("f",m.influent({"X":0.},Q=50.),to="t.in"); return float(p.solve(t_span=(0,1.)).state[-1][0])
        run("  plant undeclared",nodecl)
        run("  reactor time_unit=h",lambda:float(aquakin.BatchReactor(m,m.default_conditions()).solve(jnp.array([100.]),t_span=(0,24.),time_unit="h").C[-1][0]))
        print("  summary:",[l for l in m.summary().splitlines() if "ime" in l][:3])
print("== item 4")
print("exact",-8e8*math.exp(-50000/8.314462618/293.15))
for u in ("degC","deg C","oC","degree C","degrees C","Deg. C","°C","degF","F","g/m3"):
    def f():
        m=load(f'''
model: {{name: a}}
species: [{{name: A, units: g/m3, default_concentration: 1.0}}]
conditions: [{{name: T, units: "{u}", default: 20.0}}]
parameters: {{A0: {{value: 8.0e+8, units: 1/d}}, Ea: {{value: 50000.0, units: J/mol}}}}
reactions: [{{name: r, rate: "arrhenius(A0, Ea)*[A]", stoichiometry: {{A: -1}}}}]
''')
        def pl():
            p=aquakin.Plant("p",time_unit="d"); p.add_unit(aquakin.CSTRUnit("t",m,volume=1.,input_port_names=["in"],conditions={"T":20.})); p.add_influent("f",m.influent({"A":1.},Q=1.),to="t.in"); return float(p.steady_state().state[0])
        try: x=pl()
        except Exception as e: x=str(e)[:120]
        return float(m.dCdt(m.default_concentrations(),m.default_parameters(),m.default_conditions().fields,0)[0]),"check_units",m.check_units(),"plant steady (exact %.3f)"%(1/(1+0.9842)),x
    run(repr(u),f)
print("== item 3 exact 10C",4/(1+3*1.1**-10))
for u,nm,df,ref in (("K","T",293.15,293.15),("K","Temp",293.15,293.15),("degC","Temp",20.,20.)):
    m=load(f'''
model: {{name: a}}
species: [{{name: A, units: g/m3, default_concentration: 4.0}}]
conditions: [{{name: {nm}, units: {u}, default: {df}}}]
parameters: {{k: {{value: 3.0, units: 1/d, temperature: {{theta: 1.1, ref_T: {ref}, condition: {nm}}}}}}}
reactions: [{{name: r, rate: "k*[A]", stoichiometry: {{A: -1}}}}]
''')
    def pl(T):
        p=aquakin.Plant("p",time_unit="d"); p.add_unit(aquakin.CSTRUnit("t",m,volume=100.,input_port_names=["in"],conditions={nm:df})); p.add_influent("f",m.influent({"A":4.},Q=100.,T=T),to="t.in"); return p
    run(nm+u+" influent 283.15",lambda:(float(pl(283.15).steady_state().state[0]),pl(283.15).check().summary()[:300]))
    run(nm+" set_temperature",lambda:float(pl(None).set_temperature(10.).steady_state().state[0]))
    run(nm+" set_temperature units=[t]",lambda:float(pl(None).set_temperature(10.,units=["t"]).steady_state().state[0]))
    run(nm+" unit.set_temperature",lambda:pl(None).units["t"].set_temperature(283.15))
