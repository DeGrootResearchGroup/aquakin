"""asm1 IFASUnit with a DO setpoint, seeded as a user gets it (no biofilm_initial): is there a steady state?
Run with PYTHONPATH=<version>. Judged by steady_state's own convergence and by the largest
rate of change left in the state it returns; compare the two versions."""
import warnings; warnings.simplefilter("ignore")
import numpy as np, aquakin
from aquakin import Aeration
from aquakin.plant.ifas import IFASUnit
print(aquakin.__file__)
m = aquakin.load_model("asm1"); x = m.species_index
def run(label, aer, **kw):
    p = aquakin.Plant("p", time_unit="d")
    p.add_unit(IFASUnit("tank", m, volume=1000., input_port_names=["in"], conditions={"T": 293.15}, aeration=aer, **kw))
    p.add_influent("f", m.influent({"SI": 30., "SS": 69.5, "XS": 202., "XB_H": 28., "SNH": 31., "SALK": 7.}, Q=2000.), to="tank.in")
    r = p.steady_state(); b = np.asarray(p.states_by_unit(r.state)["tank"]).ravel(); dy = np.abs(np.asarray(p.derivative(r.state)))
    print(label, "converged", bool(r.converged), "SS %.3f SNH %.3f" % (b[x["SS"]], b[x["SNH"]]), "largest rate %.3g" % dy.max(), "largest film XS %.4g" % b.reshape(-1, len(m.species))[:, x["XS"]].max(), flush=True)
for n in (None, 2, 4, 6):
    kw = dict(specific_surface_area=500., fill_fraction=.4, biofilm_thickness=5e-4)
    if n: kw["n_layers"] = n
    run(f"DO 2, layers {n or 'default'}", Aeration(do_setpoint=2.0), **kw)
run("kLa 100, layers 4", Aeration(kla=100.), specific_surface_area=500., fill_fraction=.4, biofilm_thickness=5e-4, n_layers=4)
run("DO 2, 0.2 mm film, 4", Aeration(do_setpoint=2.0), specific_surface_area=500., fill_fraction=.4, biofilm_thickness=2e-4, n_layers=4)
