"""check_conservation / check_nitrogen report a leak in a balanced denitrification when nitrate is not counted in g N."""
from lib import *
Q="""
model: {name: dn}
species:
  - {name: SS, units: g_COD/m3, composition: {COD: 1.0}}
  - {name: NO3, units: %s, composition: {COD: %r, N: %r}, nitrogen_form: oxidized}
  - {name: XB, units: g_COD/m3, composition: {COD: 1.0}}
parameters: {Y: {value: 0.5, units: "-"}, mu: {value: 1, units: 1/d}}
reactions: [{name: denit, rate: "mu*[XB]", stoichiometry: {SS: "-1/Y", XB: 1, NO3: %r}}]
"""
MN,MNO3=14.0,62.0
for label,unit,gN in [("g N/m3","g_N/m3",1.0),("g NO3/m3","g/m3",MN/MNO3),("mol/m3","mol/m3",MN),("kmolN/m3 ","kmol/m3",MN)]:
    # 2 g COD oxidized to 1 g biomass COD: 1 g COD accepted by nitrate -> N2 = 14/40 g N
    k=1e-3 if unit[0]=="k" else 1.0
    coef=-(14/40)/gN*k
    m,ws=load(Q%(unit,-64/14*gN,gN,coef)); m2,_=load(Q%(unit,-64/14*gN,gN,coef*1.0))
    print(f"{label:9s} coefficient {coef:.5g}: check_conservation {m.check_conservation()}  check_nitrogen {m.check_nitrogen()}  warnings {ws}")
# a wrong reaction that passes: nitrate in g NO3/m3 whose author forgot the N/NO3 mass ratio
gN=MN/MNO3
for f in np.linspace(.2,3,2801):
    pass
print("expected: [] and [] on every line (all four are the same reaction)")
