from lib import *
def A(cond,par,rate): return f"""
model: {{name: t, version: "1", description: d}}
species: [{{name: A, units: g/m3, default_concentration: 1.0}}]
conditions: [{{name: T, {cond}}}]
parameters: {{{par}}}
reactions: [{{name: r, rate: "{rate}*[A]", stoichiometry: {{A: -1}}}}]
"""
C="units: degC, default: 20"; K="units: K, default: 293.15"
cov=lambda m: str(aquakin.units_coverage(m)) if hasattr(aquakin,"units_coverage") else ""
def r(t,*Ts):
    m,w=load(t); return [float(-rate(m,T=x)[0]) for x in Ts],w,[str(x) for x in m.check_units()],cov(m)
R=8.314462618
for e,u in ((50,"kJ/mol"),(50000,"J/mol"),(50,"kJ mol-1"),(12,"kcal/mol")):
    T(f"4 Ea {e} {u} right ratio35/20 {math.exp(-50000/R*(1/308.15-1/293.15)):.3f}",lambda:(lambda o:(o[0],o[0][1]/o[0][0],*o[1:]))(r(A(K,f'A: {{value: 1.0e9, units: 1/d}}, Ea: {{value: {e}, units: {u}}}',"arrhenius(A,Ea)"),293.15,308.15)))
T("4 RT written by hand kJ",lambda:r(A(K,'A: {value: 1.0e9, units: 1/d}, Ea: {value: 50, units: kJ/mol}, R: {value: 8.314, units: J/mol/K}',"A*exp(-Ea/(R*{T}))"),293.15))
T("10 theta .07",lambda:r(A(C,'k: {value: 1, units: 1/d, temperature: {theta: 0.07, ref_T: 20}}',"k"),20,25,10))
T("10 inline K",lambda:r(A(K,'k: {value: 1, units: 1/d}',"k*1.07**({T}-20)"),293.15,283.15))
T("10 inline temp decl K, theta exp",lambda:r(A(K,'k: {value: 1, units: 1/d}',"k*exp(0.07*({T}-20))"),293.15))
def G(mm,extra=""): return f"""
model: {{name: g, version: "1", description: d}}
species: [{{name: SO, units: g_O2/m3}}, {{name: SN2, units: g_N/m3}}]
conditions: [{{name: T, units: K, default: 293.15}}]
parameters: {{k: {{value: 0.0, units: 1/d}}}}
{extra}
gases: {{temperature_units: kelvin, species: {{SN2: {{gas: N2, molar_mass: {mm}}}, SO: {{gas: O2, molar_mass: 32000}}}}}}
reactions: [{{name: r, rate: "k*[SO]", stoichiometry: {{SO: -1}}}}]
"""
from aquakin.core.gases import saturation
for mm in (28000,28,14000): T(f"5 mm {mm} right ~ 0.78*98986Pa*6.4e-6*1.13*28={0.78*98986*6.4e-6*math.exp(1300*(1/293.15-1/298.15))*28:.2f}",lambda:(lambda mw:({e.species:float(saturation(e,293.15,0.7808*98986)) for e in mw[0].gases.entries},mw[1]))(load(G(mm))))
T("5 speciation same slip",lambda:load("""
model: {name: s, version: "1", description: d}
species: [{name: IC, units: g_C/m3, default_concentration: 60}]
conditions: [{name: T, units: K, default: 293.15}]
speciation: {temperature_units: kelvin, z_cation_eq: 0.004, totals: {carbonate: {species: IC, molar_mass: 12}}}
reactions: [{name: r, rate: "k*{pH}", parameters: {k: {value: 1, units: 1/d}}, stoichiometry: {IC: 1}}]
""")[1])
# 6
base="""
model: {name: b, version: "1", description: d}
species: [{name: P, units: g/m3, composition: {COD: 1.0, N: 0.1}}, {name: R1, units: g/m3, composition: {COD: 1.0}}]
reactions: [{name: r, rate: "k*[P]", parameters: {k: {value: 1, units: 1/d}}, stoichiometry: {P: -1, R1: 1}}]
"""
load(base,name="b.yaml")
for comp in ("{}","{COD: 1.0}","{COD: 1.0, N: 0}"):
    T(f"6 P: {comp}",lambda:(lambda mw:(mw[0].composition()["P"],mw[0].check_conservation(),mw[1]))(load(f'model: {{name: c, extends: ./b.yaml}}\nspecies: [{{name: P, composition: {comp}}}]\n')))
T("6 asm1 XI {}",lambda:(lambda m:(m.composition()["XI"]))(load('model: {name: c, extends: asm1}\nspecies: [{name: XI, composition: {}}]\n')[0]))
T("6 null",lambda:load(f'model: {{name: c, extends: ./b.yaml}}\nspecies: [{{name: P, composition: null}}]\n')[0].composition())
# 7
def Z(c,act="davies",frac="phosphate",I="ionic_strength_offset: 0.1"): return f"""
model: {{name: st, version: "1", description: d}}
species: [{{name: Mg, units: mol/m3, default_concentration: 4}}, {{name: NH, units: mol/m3, default_concentration: 20}}, {{name: P, units: mol/m3, default_concentration: 3}}, {{name: X, units: mol/m3, default_concentration: 1}}]
conditions: [{{name: T, units: degC, default: 25}}, {{name: pH, default: 7.5}}]
precipitation:
  activity_model: {act}
  {I}
  minerals: [{{name: s, pKsp: 13.26, order: 3, solid: X, rate_constant: {{value: 1, units: 1/d}}, ions: [{{species: Mg, molar_mass: 1000, count: 1, charge: 2}},{{species: NH, molar_mass: 1000, count: 1, charge: 1, fraction: ammonia}},{{species: P, molar_mass: 1000, count: 1, charge: {c}, fraction: {frac}}}]}}]
"""
def si(m,k="SI_s"):
    a=m._augment_conditions(m.default_concentrations(),m.default_parameters(),m.default_conditions().fields,0); return float(a[k][0])
for act in ("davies","none"):
    for c in (3,2,1,0): T(f"7 {act} charge {c}",lambda:(lambda mw:(si(mw[0]),float(rate(mw[0])[3]),mw[1]))(load(Z(c,act))))
s=math.sqrt(.12); print("hand Davies dSI 3->1 at I~.12:", -.509*(1-9)*(s/(1+s)-.3*.12), "ph 7.5")
