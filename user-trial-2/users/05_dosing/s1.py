import aquakin
from aquakin.plant import *
m=aquakin.load_model("asm2d")
print(m); 
for n in dir(m):
    if not n.startswith('_'): print(n,end=' ')
print()
from aquakin.plant import a2o_influent, build_a2o, FerricDose
p=build_a2o(m,ferric=FerricDose(flow=1.0))
inf=a2o_influent(m); print(inf)
p.add_influent("feed",inf)
print(p); 
for n in dir(p):
    if not n.startswith('_'): print(n,end=' ')
s=p.to_spec("a2o_ref.yaml")
