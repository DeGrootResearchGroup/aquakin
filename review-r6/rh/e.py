from h import *
from aquakin.plant.bsm import build_bsm1
m=aquakin.load_model("asm1"); F={"SI":30.,"SS":69.5,"XI":51.2,"XS":202.32,"XB_H":28.17,"SNH":31.56,"SND":6.95,"XND":10.59,"SALK":7.}
def go(par=None,**k):
    b=build_bsm1(m); b.add_influent("feed",m.influent(F,Q=18446.)); r=b.run_to_steady_state(**({"params":par} if par is not None else {}),**k); print("  ",k,"par" if par is not None else "",r.converged,round(r.time,1),float(b.stream(r.solution,b.effluent_endpoint,*(()if par is None else())).C_named("SNH")[-1]))
with item("6 default"): go()
with item("6 asm1 defaults"): go(par=m.default_parameters())
if not OLD:
    with item("6 norm"): go(criterion="norm")
    with item("6 norm asm1"): go(par=m.default_parameters(),criterion="norm")
