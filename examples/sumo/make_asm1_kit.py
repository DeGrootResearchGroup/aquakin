"""Write the files that check aquakin's ASM1 against SUMO, and the expected answers.

It writes, beside this script:

- ``My Process Code/``: two ASM1 workbooks, one written by hand
  (``asm1_by_hand.py``) and one by aquakin's exporter, with the three process
  units that run either. Copy its contents into SUMO's own ``My Process Code``;
- ``expected_batch.csv`` and ``expected_steady.csv``: aquakin's answers to the two
  cases of ``INSTRUCTIONS.md``.
"""

from pathlib import Path

import asm1_by_hand
import jax.numpy as jnp
import numpy as np

import aquakin
from aquakin.plant import Aeration, CSTRUnit, Plant
from aquakin.plant.influent import InfluentSeries
from aquakin.utils.sumo_model import sumo_model
from aquakin.utils.sumo_units import write_sumo_instance, write_sumo_process_code
from aquakin.utils.xlsx import write_xlsx

HERE = Path(__file__).parent
FLOW, VOLUME, KLA, SATURATION = 1000.0, 5000.0, 240.0, 8.0
BATCH_HOURS = (0, 1, 2, 3, 4, 6, 8, 12, 16, 20, 24)
INFLUENT = {symbol: influent for symbol, _, influent, *_ in asm1_by_hand.COMPONENTS}
INITIAL = {symbol: initial for symbol, _, _, initial, *_ in asm1_by_hand.COMPONENTS}
TOLERANCES = {"rtol": 1e-9, "atol": 1e-9}


def tank(flow):
    """The kit's plant in aquakin: one aerated tank and a constant feed."""
    model = aquakin.load_model("asm1")
    plant = Plant("sumo_check", time_unit="d")
    aeration = Aeration(kla=KLA, do_sat=SATURATION)
    plant.add_unit(
        CSTRUnit("tank", model, VOLUME, ["inlet"], {"T": 293.15}, aeration=aeration)
    )
    feed = np.array([INFLUENT[s] for s in model.species])
    series = InfluentSeries(
        t=jnp.array([0.0, 1e4]), Q=jnp.full(2, flow), C=jnp.array([feed, feed]), model=model
    )
    plant.add_influent("feed", series, to="tank.inlet")
    return plant, model


def write_table(path, header, rows):
    lines = [",".join(header), *(",".join(row) for row in rows)]
    path.write_text("\n".join(lines) + "\n")


def batch():
    """No flow for a day from the initial concentrations: hourly concentrations."""
    plant, model = tank(0.0)
    days = jnp.array(BATCH_HOURS) / 24.0
    start = jnp.array([INITIAL[s] for s in model.species], dtype=float)
    solution = plant.solve(t_span=(0.0, 1.0), t_eval=days, y0=start, **TOLERANCES)
    columns = [np.asarray(solution.C_named("tank", s)) for s in model.species]
    return model.species, np.column_stack(columns)


def steady():
    """The tank's concentrations after 400 days of constant feed."""
    plant, model = tank(FLOW)
    solution = plant.solve(t_span=(0.0, 400.0), t_eval=jnp.array([400.0]), **TOLERANCES)
    return model.species, [float(solution.C_named("tank", s)[-1]) for s in model.species]


def write_kit(folder):
    model = aquakin.load_model("asm1")
    exported = sumo_model(
        model,
        influent=[INFLUENT[s] for s in model.species],
        initial=[INITIAL[s] for s in model.species],
    )
    write_sumo_process_code(
        exported, folder, "asm1_exported", oxygen="SO", flow=FLOW, volume=VOLUME, kla=KLA
    )
    by_hand = folder / "Model base" / "My Model Category" / "asm1_by_hand.xlsx"
    write_xlsx(by_hand, asm1_by_hand.sheets())
    write_sumo_instance(folder, "asm1_by_hand")


def main():
    write_kit(HERE / "My Process Code")
    species, rows = batch()
    write_table(
        HERE / "expected_batch.csv",
        ["hours", *species],
        [[str(h), *(f"{v:.6g}" for v in row)] for h, row in zip(BATCH_HOURS, rows, strict=True)],
    )
    species, values = steady()
    write_table(
        HERE / "expected_steady.csv",
        ["component", "concentration"],
        [[s, f"{v:.6g}"] for s, v in zip(species, values, strict=True)],
    )


if __name__ == "__main__":
    main()
