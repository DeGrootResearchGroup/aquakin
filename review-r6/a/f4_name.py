from lib import *
w("asm1x.yaml","""
model: {name: v, extends: asm1}
species: [{name: XI, composition: {}}, {name: XP, composition: {COD: 1.0}}]
""")
m=aquakin.load_model_from_file(D+"/asm1x.yaml"); b=aquakin.load_model("asm1")
print("base  XI",b.composition()["XI"],"XP",b.composition()["XP"]); print("child XI",m.composition()["XI"],"XP",m.composition()["XP"], "(file gives {} and {COD: 1.0})")
w("full.yaml","""
model: {name: f}
species: [{name: A, units: g/m3, composition: {}}, {name: B, units: g/m3, composition: {COD: 1.0}}]
reactions: [{name: r, rate: "[A]", stoichiometry: {A: -1, B: 1}}]
""")
print("no extends:",aquakin.load_model_from_file(D+"/full.yaml").composition())
# activity override
