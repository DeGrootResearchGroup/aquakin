import sys; sys.path.insert(0,'/tmp/claude-0/s/454775769116/scratchpad/re/pr1966')
import warnings, aquakin, numpy as np
from aquakin.plant.bsm import build_bsm1
from aquakin.plant.bsm.bsm2 import BSM2_ASM1_PARAMETERS as B
F={"SI":30.0,"SS":69.5,"XI":51.2,"XS":202.32,"XB_H":28.17,"SNH":31.56,"SND":6.95,"XND":10.59,"SALK":7.0}
def bld(m):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); p=build_bsm1(m); p.add_influent("feed",m.influent(F,Q=18446.0)); print("  warnings:",[str(x.message)[:120] for x in w])
    return p
def nh(p,pr=None): return round(float(p.named_state(p.steady_state(pr).state)["tank5"]["SNH"]),4)
z=aquakin.load_model("asm1",parameter_set="petersen_2002_zele"); p=bld(z)
v=p.default_parameters(); i=p.parameter_index; d=z.default_parameters()
print("T",{t:p.units[t].conditions["T"] for t in("tank1","tank5")},"refs",sorted({(z.parameters[a],r) for a,_,r,_ in z.temperature_corrections})[:20])
for n in B: print(n,"zele",round(float(d[z.param_index[n]]),4),"bench",B[n],"plant",round(float(v[i("asm1."+n)]),4))
print("zele as built",nh(p)); print("zele set values",nh(p,z.default_parameters()))
for a in("bsm",None):
    m=aquakin.load_model("asm1",parameter_set=a) if a else aquakin.load_model("asm1"); q=bld(m); print(a,q.units["tank5"].conditions["T"],nh(q))
print("bench at 15 C, feed carries T=15 on zele model:")
