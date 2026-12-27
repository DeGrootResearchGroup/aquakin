"""asmn_n2o on the closed-loop BSM1, default loop, BSM1's constant influent (no nitrifiers in it), steady_state() from its own start.
RIGHT = the state a 200 d dynamic run from the same start settles on."""
import warnings,numpy as np,jax.numpy as jnp,aquakin
from aquakin.plant import InfluentSeries
from aquakin.plant.bsm import build_bsm1_closed_loop
print(aquakin.__file__); m=aquakin.load_model("asmn_n2o")
p=build_bsm1_closed_loop(m); p.add_influent("feed",InfluentSeries.constant(m,Q=18446.,SI=30.,SS=69.5,XI=51.2,XS=202.32,XB_H=28.17,XB_AOB=0.,XB_NOB=0.,XP=0.,SO=0.,SNO3=0.,SNO2=0.,SNO=0.,SN2O=0.,SN2=0.,SNH2OH=0.,SNH=31.56,SND=6.95,XND=10.59,SALK=7.))
def say(t,y):
    E=p.outputs_at(0.,y)[("clarifier","overflow")].C; C=p.named_state(y)["tank2"]; print(t,"| holds",p.units["nitrate_control"].measured_species,"| tank 2 NOx",round(float(C["SNO3"]+C["SNO2"]),3),"AOB",round(float(C["XB_AOB"]),3),"| Qa",round(float(p.signals_at(0.,y)["bsm1_Qa"])),"| effluent NH",round(float(E[m.species_index["SNH"]]),3),"N2O",round(float(E[m.species_index["SN2O"]]),5),flush=True)
with warnings.catch_warnings(record=True) as W:
    warnings.simplefilter("always"); r=p.steady_state(); say("GOT steady_state()",r.state); print("  warnings:",[str(w.message)[:300] for w in W],"notes",{k:getattr(r,k) for k in ("converged","residual") if hasattr(r,k)})
say("RIGHT 200 d run",p.solve((0,200.),t_eval=jnp.array([200.])).state[-1])
