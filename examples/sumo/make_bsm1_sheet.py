"""Write what sets BSM1 up in SUMO: a setup sheet, its model and its influent.

It writes into ``bsm1/`` beside this script:

- ``bsm1_setup.xlsx``: every unit, pipe, setting and constant, to type from;
- ``asm1_bsm1.xlsx``: ASM1 with the benchmark's constants (15 degC), for
  ``My Process Code/Model base/My Model Category``;
- ``dry_weather.tsv``: the 14-day dry-weather influent, to paste into the Inputs tab
  of the ``aquakin influent`` unit, with linear interpolation chosen.
"""

from pathlib import Path

import aquakin
from aquakin.plant.bsm import build_bsm1, load_bsm1_influent
from aquakin.plant.sumo_sheet import write_sumo_influent, write_sumo_plant_sheet
from aquakin.utils.sumo_model import write_sumo_model


def write_bsm1(folder):
    folder.mkdir(parents=True, exist_ok=True)
    model = aquakin.load_model("asm1")
    plant = build_bsm1(model=model)
    constants = plant.to_spec()["models"]["asm1"]["parameters"]
    influent = load_bsm1_influent("dry", model)
    plant.add_influent("feed", influent, to="inlet_mix.fresh")
    write_sumo_plant_sheet(plant, folder / "bsm1_setup.xlsx")
    write_sumo_model(model, folder / "asm1_bsm1.xlsx", params=model.parameter_values(constants))
    write_sumo_influent(influent, folder / "dry_weather.tsv")


if __name__ == "__main__":
    write_bsm1(Path(__file__).parent / "bsm1")
