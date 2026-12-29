exec(open("2198/a.py").read().split('if __name__')[0])
from aquakin.plant.bsm import build_bsm1,build_bsm1_closed_loop
F={"SI":30.,"SS":69.5,"XI":51.2,"XS":202.32,"XB_H":28.17,"SNH":31.56,"SND":6.95,"XND":10.59,"SALK":7.}
sh=[("tank5",x) for x in ("SNH",)]
m=aquakin.load_model("asmn_n2o"); p=build_bsm1_closed_loop(m,nitrate_species="NOx"); p.add_influent("feed",m.influent(F,Q=18446.)); go("BSM1 NOx loop",p,None,sh+[("tank5","XB_AOB")]); go("  again",p,None,sh+[("tank5","XB_AOB")]); go("  check off",p,None,sh,check_washout=False)
q=build_bsm1(asm,use_takacs=False); print([n for n in q.parameter_names() if "underflow" in n or "wast" in n.lower() or "was" in n.lower()][:8] if hasattr(q,"parameter_names") else "")
q.add_influent("feed",asm.influent(F,Q=18446.)); names=q.parameter_names() if hasattr(q,"parameter_names") else []
w=[n for n in names if n.lower().endswith("wastage") or "was" in n.lower().split(".")[-1]]
if w: go("BSM1 wastage x8 (true washout?)",q,None,sh+[("tank5","XB_A")],params=q.parameter_values({w[0]:385.*8}))
