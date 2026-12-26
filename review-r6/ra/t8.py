from lib import *
def two(a,b): return f"""
model: {{name: two, version: "1", description: d}}
species:
  - {{name: IC, units: mol/m3, default_concentration: 5.0}}
  - {{name: Ca, units: mol/m3, default_concentration: 3.0}}
  - {{name: Cl, units: mol/m3, default_concentration: 50.0}}
  - {{name: Na, units: mol/m3, default_concentration: 50.0}}
  - {{name: X, units: mol/m3, default_concentration: 1.0}}
conditions: [{{name: T, units: degC, default: 25}}]
speciation:
  activity_model: {a}
  totals: {{carbonate: {{species: IC, molar_mass: 1000}}}}
  strong_anions: [{{species: Cl, molar_mass: 1000, charge: 1}}]
  strong_cations: [{{species: Na, molar_mass: 1000, charge: 1}},{{species: Ca, molar_mass: 1000, charge: 2}}]
precipitation:
  activity_model: {b}
  minerals:
    - {{name: cal, pKsp: 8.48, order: 2, solid: X, rate_constant: {{value: 10, units: 1/d}}, ions: [{{species: Ca, molar_mass: 1000, count: 1, charge: 2}},{{species: IC, molar_mass: 1000, count: 1, charge: 2, fraction: carbonate}}]}}
"""
def si(m):
    a=m._augment_conditions(m.default_concentrations(),m.default_parameters(),m.default_conditions().fields,0); return {k:round(float(a[k][0]),4) for k in a if k!="T"}
f=lambda mw:(si(mw[0]),round(float(rate(mw[0])[4]),4),mw[1])
T("8 none/none",lambda:f(load(two("none","none")))); T("8 override davies",lambda:f(load(two("none","none"),activity_model="davies")))
T("8 file davies/none",lambda:f(load(two("davies","none")))); T("8 file davies/davies",lambda:f(load(two("davies","davies"))))
T("8 file davies/davies override none",lambda:f(load(two("davies","davies"),activity_model="none")))
from aquakin.schema.loader import shipped_model_names, shipped_model_data
print("shipped with both:",[n for n in shipped_model_names() if shipped_model_data(n).get("speciation") and shipped_model_data(n).get("precipitation")])
# 9
v="model: {name: my, extends: asm3}\n"
def p9(body,**k):
    m,w=load(v+body,**k); i=m.param_index["muA"]; q=float(m.default_parameters()[i]); return q,m.parameter_units["muA"],m.time_unit,w,"units:",[str(x)[:130] for x in m.check_units()][:2]
if hasattr(aquakin,"parameter_sets"):
  T("9 plain",lambda:p9("",parameter_set="koch_2000")); T("9 own",lambda:p9("parameters: {muA: {value: 0.55}}")); T("9 own+set",lambda:p9("parameters: {muA: {value: 0.55}}",parameter_set="koch_2000"))
  T("9 1/h",lambda:p9("parameters: {muA: {value: 0.04, units: 1/h}}",parameter_set="koch_2000")); T("9 1/h no set",lambda:p9("parameters: {muA: {value: 0.04, units: 1/h}}"))
  def full():
    names=[n for n,u in aquakin.load_model("asm3").parameter_units.items() if u in ("1/d","d⁻¹") or "/d" in u]
    base=aquakin.load_model("asm3"); import re
    b="parameters:\n"+"".join(f"  {n}: {{value: {float(base.default_parameters()[base.param_index[n]])/24}, units: \"{base.parameter_units[n].replace('/d','/h').replace('³','3')}\"}}\n" for n in names)
    m,w=load(v+b,parameter_set="koch_2000"); m2,_=load(v+b); s=aquakin.load_model("asm3",parameter_set="koch_2000")
    i=m.param_index["muA"]; return names,m.time_unit,"whole model per h + set muA",float(m.default_parameters()[i]),m.parameter_units["muA"],"without set",float(m2.default_parameters()[i]),"right",float(s.default_parameters()[i])/24,w,m.check_units()
  T("9 whole model in 1/h",full)
  import inspect; print([l for l in m_.split("\n") if "file's own" in l] if (m_:=aquakin.load_model_from_file.__doc__) else "")
# 10
def SP(cat): return f"""
model: {{name: sp, version: "1", description: d}}
species: [{{name: IC, units: mol/m3, default_concentration: 6.0}},{{name: Na, units: mol/m3, default_concentration: 5.0}}]
conditions: [{{name: T, units: degC, default: 25}}]
speciation: {{totals: {{carbonate: {{species: IC, molar_mass: 1000}}}}, strong_cations: [{cat}]}}
reactions: [{{name: r, rate: "k*{{pH}}", parameters: {{k: {{value: 1, units: 1/d}}}}, stoichiometry: {{IC: 1}}}}]
"""
na="{species: Na, molar_mass: 1000, charge: 1}"
g=lambda mw:(float(rate(mw[0])[0]),mw[1])
T("10 Na once",lambda:g(load(SP(na)))); T("10 Na twice",lambda:g(load(SP(na+","+na)))); T("10 Na charge 2",lambda:g(load(SP(na.replace("charge: 1","charge: 2")))))
Zc="""
model: {name: col, version: "1", description: d}
species: [{name: Ca, units: mol/m3, default_concentration: 3}, {name: IC, units: mol/m3, default_concentration: 5}, {name: X, units: mol/m3, default_concentration: 1}]
conditions: [{name: T, units: degC, default: 25}, {name: pH, default: 8.0}]
precipitation:
  minerals: [{name: cal, pKsp: 8.48, order: 1, solid: X, rate_constant: {value: 10, units: 1/d}, ions: [{species: Ca, molar_mass: 1000, count: 1, charge: 2},{species: IC, molar_mass: 1000, count: 1, charge: 2, fraction: carbonate}]}]
"""
h=lambda mw:(rate(mw[0]),mw[0].reaction_names,mw[1])
T("10 derived",lambda:h(load(Zc)))
T("10 own same name",lambda:h(load(Zc+"reactions: [{name: cal_precipitation, rate: '0.5*{R_cal}', stoichiometry: {X: 1, Ca: -1, IC: -1}}]")))
T("10 own other name",lambda:h(load(Zc+"reactions: [{name: calx, rate: '0.5*{R_cal}', stoichiometry: {X: 1, Ca: -1, IC: -1}}]")))
km="""
model: {name: rev, version: "1", description: d}
species: [{name: A, units: mol/L, default_concentration: 2}, {name: B, units: mol/L, default_concentration: 1}]
parameters: {k: {value: 0.5, units: 1/s}, k-1: {value: 0.1, units: 1/s}}
reactions: [{name: r, rate: "k*[A] - k-1*[B]", stoichiometry: {A: -1, B: 1}}]
"""
T("10 k-1",lambda:(lambda mw:(rate(mw[0]),"right",.9,mw[1],[str(x)[:150] for x in mw[0].check_units()]))(load(km)))
T("10 k-1 simple",lambda:(lambda mw:(rate(mw[0]),mw[1],[str(x)[:150] for x in mw[0].check_units()]))(load(km.replace("k*[A] - k-1*[B]","k-1*[B]").replace("k: {value: 0.5, units: 1/s}, ",""))))
