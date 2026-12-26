from lib import *
from aquakin.core.ph_solver import solve_ph
print("=== parameter sets on a variant")
v="model: {name: my_asm3, extends: asm3}\n"
def ps(label,body,names,setn="koch_2000",T=None):
    try:
        m,ws=load(v+body,parameter_set=setn)
        p=m.default_parameters()
        out={n:(float(p[m.param_index[n]]),[ (round(math.exp(t[1]),4),t[2]) for t in m.temperature_corrections if m.parameters[t[0]]==n],m.parameter_units[n]) for n in names}
        print(f"[{label}]",out,"WARN:",ws)
    except Exception as e: print(f"[{label}]",type(e).__name__,str(e)[:300])
ps("plain","",["muA","muH","KS"])
ps("own muA, then set","parameters: {muA: {value: 0.55}, KS: {value: 3.3}}",["muA","KS"])
ps("own unit h","parameters: {muA: {value: 0.04, units: 1/h}}",["muA"])
ps("wrong set","",["muA"],setn="bsm")
ps("own bounds","parameters: {muA: {value: 0.9, bounds: [0.5,1.0]}}",["muA"])
ps("theta param","parameters: {th: {value: 1.05, units: '-'}, muH: {temperature: {theta: th}}}",["muH","th"])
ps("T in C","conditions: [{name: T, units: degC, default: 20}]",["muH"])
m=aquakin.load_model("asm3",parameter_set="koch_2000")
print(aquakin.load_model("asm3").default_parameters()[m.param_index["muA"]])
print("=== activity override")
two="""
model: {name: two}
species:
  - {name: S_IC, units: mol/m3, default_concentration: 5.0}
  - {name: S_Ca, units: mol/m3, default_concentration: 3.0}
  - {name: S_Cl, units: mol/m3, default_concentration: 50.0}
  - {name: S_Na, units: mol/m3, default_concentration: 50.0}
  - {name: X_cal, units: mol/m3, default_concentration: 1.0}
conditions: [{name: T, units: degC, default: 25}]
speciation:
  temperature_units: celsius
  %s
  totals: {carbonate: {species: S_IC, molar_mass: 1000}}
  strong_anions: [{species: S_Cl, molar_mass: 1000, charge: 1}]
  strong_cations: [{species: S_Na, molar_mass: 1000, charge: 1},{species: S_Ca, molar_mass: 1000, charge: 2}]
precipitation:
  temperature_units: celsius
  %s
  minerals:
    - {name: cal, pKsp: 8.48, order: 2, solid: X_cal, rate_constant: {value: 10, units: 1/d}, ions: [{species: S_Ca, molar_mass: 1000, count: 1, charge: 2},{species: S_IC, molar_mass: 1000, count: 1, charge: 2, fraction: carbonate}]}
"""
def si(m):
    a=m._augment_conditions(m.default_concentrations(),m.default_parameters(),m.default_conditions().fields,0)
    return {k:float(a[k][0]) for k in a if k!="T"}
show("both none",two%("",""),si)
show("both davies",two%("activity_model: davies\n  ionic_strength_field: I","activity_model: davies\n  ionic_strength_field: I"),si)
show("override davies on none/none",two%("",""),si,activity_model="davies")
show("file davies/none",two%("activity_model: davies",""),si)
for n in aquakin.shipped_model_names() if hasattr(aquakin,"shipped_model_names") else []:
    pass
from aquakin.schema.loader import shipped_model_names, shipped_model_data
print({n:(bool(d.get("speciation")),bool(d.get("precipitation"))) for n in shipped_model_names() if (d:=shipped_model_data(n)) and (d.get("speciation") or d.get("precipitation"))})
