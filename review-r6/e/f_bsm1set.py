from lib import *
from aquakin.plant.bsm import build_bsm1
F={"SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17,"SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0}
warnings.simplefilter("always")
m=aquakin.load_model("asm1",parameter_set="petersen_2002_zele"); p=build_bsm1(m); p.add_influent("feed",m.influent(F,Q=18446.0))
i=p.parameter_index; v=p.default_parameters()
print("muA: Zele set", m.parameter_set.values["muA"].value, "plant runs", float(v[i("asm1.muA")]), "tank T", p.units["tank5"].conditions, "refs",{round(r,2) for _,_,r,_ in m.temperature_corrections})
g=lambda pr: p.named_state(p.steady_state(pr).state)["tank5"]["SNH"]
print("SNH as built", g(None), " with the set's own values", g(m.default_parameters()) if True else 0)
b=aquakin.load_model("asm1"); q=build_bsm1(b); q.add_influent("feed",b.influent(F,Q=18446.0)); print("benchmark", q.named_state(q.steady_state().state)["tank5"]["SNH"])
