exec(open("2198/a.py").read().split('if __name__')[0])
from aquakin.plant.units import ReactionBalanceUnit
import aquakin.plant as ap, inspect
from aquakin.plant import mbr,sbr,headspace,ifas,digester,takacs,storage,primary_clarifier,delay,disinfection

import aquakin.plant.steady_solve as ss
old=ss._forward_fallback
def cnt(*a,**k): r=old(*a,**k); print("      forward run: time",r.time,"conv",r.converged,"XB_A",float(r.state[asm.species_index["XB_A"]]),flush=True); return r
ss._forward_fallback=cnt
for tu in ("d","h","min"):
  for Q in (100.,10.,5.,2.):
    q=Plant("c",time_unit=tu); q.add_unit(CSTRUnit("t",asm,100.,["in"],conditions={"T":293.15})); q.add_influent("feed",asm.influent({"SS":60.,"SNH":30.,"SALK":7.,"SO":0.},Q=Q),to="t.in"); go(f"clock {tu}, residence {100/Q:g} d",q,None,[("t","XB_H"),("t","XB_A")])
