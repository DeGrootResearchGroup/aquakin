from lib import *
print(aquakin.__file__)
# item1: heterotroph growth, Y=0.4 kg VSS/kg COD. X +1 kg/m3 => S -2500 g/m3; O2 = -(2500-1420)
def m1(xu,o="auto",Y=None):
    s="-2500" if Y is None else '"-1000/Y"'
    return f"""
model: {{name: v, version: "1", description: d}}
conserved_for: [COD]
species:
  - {{name: S, units: g_COD/m3, default_concentration: 1, composition: {{COD: 1.0}}}}
  - {{name: O2, units: g_O2/m3, default_concentration: 1, composition: {{COD: -1.0}}}}
  - {{name: X, units: "{xu}", default_concentration: 1, composition: {{COD: 1.42}}}}
parameters: {{mu: {{value: 1, units: 1/d}}, Y: {{value: 0.4, units: "-"}}}}
reactions: [{{name: g, rate: "mu*[X]", stoichiometry: {{S: {s}, X: 1, O2: {o}}}}}]
"""
for u in ["kg/m3","kg_TSS/m3","kg_VSS/m3","kgVSS/m3","g_VSS/L","kg_SS/m3","kg_DM/m3","kg_X/m3","mg/l","cells/mL"]:
    def f(u=u):
        m,w=load(m1(u)); m2,w2=load(m1(u,"auto",1)); h,_=load(m1(u,"-1080"))
        cov=aquakin.units_coverage(m) if hasattr(aquakin,"units_coverage") else ""
        return f"O2 {st(m)[0,1]:.2f} expr-form {st(m2)[0,1]:.2f} (right -1080) chk auto {m.check_conservation()} chk right {h.check_conservation()} w={w} units={[str(x) for x in m.check_units()]} cov={cov}"
    T(u,f)
# all in same unreadable scale but g: scale harmless
T("g_VSS/m3",lambda: st(load(m1("g_VSS/m3").replace("-2500","-2.5"))[0])[0,1])
# item2. 1 e balance: growth on S with nitrate; S -2, X +1, 1 g COD to nitrate = 5 eq: 1 g COD=1/8 eq... 40 g COD/mol N -> 1/40 mol N
def m2(u,cN,cCOD,coef,extra=""):
    return f"""
model: {{name: dn, version: "1", description: d}}
species:
  - {{name: S, units: g_COD/m3, composition: {{COD: 1.0}}}}
  - {{name: NO3, units: {u}, composition: {{COD: {cCOD!r}, N: {cN!r}}}, nitrogen_form: oxidized}}
  - {{name: X, units: g_COD/m3, composition: {{COD: 1.0}}}}
parameters: {{mu: {{value: 1, units: 1/d}}}}
reactions: [{{name: dn, rate: "mu*[X]", stoichiometry: {{S: -2, X: 1, NO3: {coef!r}}}}}]
"""
mol=1/40
for l,u,cN,c in [("gN","g_N/m3",1,mol*14),("gNO3","g/m3",14/62,mol*62),("mol","mol/m3",14,mol),("kmol","kmol/m3",14,mol/1e3),("mg/L NO3","mg/L",14/62,mol*62)]:
    T(l,lambda: [load(m2(u,cN,-64/14*cN,-c))[0].check_conservation(), load(m2(u,cN,-64/14*cN,-c))[0].check_nitrogen()])
T("masked: gNO3 w/ N coef .35 (right 1.55)",lambda:[load(m2("g/m3",14/62,-64/62,-.35))[0].check_conservation(),load(m2("g/m3",14/62,-64/62,-.35))[0].check_nitrogen()])
