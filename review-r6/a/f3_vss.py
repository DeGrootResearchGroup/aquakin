from lib import *
Q="""
model: {name: vss}
conserved_for: [COD]
species:
  - {name: S, units: g_COD/m3, composition: {COD: 1.0}}
  - {name: O2, units: g_O2/m3, composition: {COD: -1.0}}
  - {name: X, units: %s, composition: {COD: 1.42}}
parameters: {mu: {value: 1, units: 1/d}}
reactions: [{name: g, rate: "mu*[X]", stoichiometry: {S: %s, X: 1, O2: %s}}]
"""
for u,s in [("g_TSS/m3",-2.5),("kg_TSS/m3",-2500),("kg_VSS/m3",-2500),("gVSS/L",-2500),("g/L",-2500)]:
    m,ws=load(Q%(u,s,"auto")); st=np.asarray(m.compute_stoich(m.default_parameters()))[0]
    m2,ws2=load(Q%(u,s,-1080 if s<-3 else -1.08))
    print(f"{u:10s} auto O2 coefficient {st[1]:.4f} (right {-2.5*(-s/2.5)+1.42*(-s/2.5)+0:.4f}) check={m.check_conservation()} | hand-balanced version check={m2.check_conservation()} warns={ws+ws2} units={m.check_units()}")
