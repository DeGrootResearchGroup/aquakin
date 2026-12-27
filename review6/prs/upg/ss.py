import warnings, aquakin
warnings.simplefilter("ignore")
from aquakin.plant.bsm import build_bsm1
m=aquakin.load_model("asm1")
p=build_bsm1(model=m)
p.add_influent("feed",m.influent({"SI":30.,"SS":69.5,"XI":51.2,"XS":202.32,"XB_H":28.17,"SNH":31.56,"SND":6.95,"XND":10.59,"SALK":7.},Q=18446.),to="inlet_mix.fresh")
i=m.species_index["SNH"]
for k in ({},{"criterion":"norm"}):
  try: s=p.run_to_steady_state(**k)
  except TypeError as e: print(e); continue
  st=p.states_by_unit(s.state) if hasattr(p,"states_by_unit") else None; print(k,{a:getattr(s,a) for a in ("time","iterations","residual","converged","method") if hasattr(s,a)}, p.named_states(s.state)["tank5"]["SNH"] if hasattr(p,"named_states") else float(s.state[p._named_positions()["tank5"]["SNH"]]),flush=True)
