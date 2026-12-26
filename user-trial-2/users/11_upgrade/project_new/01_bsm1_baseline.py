"""Baseline of our plant against the benchmark (report table 3)."""
import aquakin
from aquakin.plant.bsm import build_bsm1
model = aquakin.load_model("asm1")
plant = build_bsm1(model)
plant.add_influent("feed", model.influent(
    {"SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17,
     "SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0}, Q=18446.0))
ss = plant.run_to_steady_state()
eff = plant.stream(ss.solution, "effluent")
print({k: round(float(v), 3) for k, v in eff.final_named(["SNH", "SNO", "SS", "SALK"]).items()})
