"""The stiff precipitation batches of #1687, under one #1865 candidate.

``python precipitation.py`` solves 12 states for 5 days under four step sequences
(rtol 1e-6, 1e-5, 1e-7, and a 3 % shorter span), 48 solves with a budget of
20,000 steps, and prints which complete, the total steps and each completed
solve's dissolved P relative to the state's median over all candidates' files.
"""

import os
import sys
import time

import jax.numpy as jnp
import numpy as np

import aquakin

bounded = aquakin.load_model("precipitation_metal_phosphate_bounded")
chemp = aquakin.load_model("asm2d_chemp")


def metal(fe, p):
    return bounded, bounded.concentrations({"S_Fe3": fe, "S_PO4": p, "S_Al": 0.0}), "S_PO4"


def mixed(fe, p):
    dose = {"S_Fe3": fe, "SPO4": 31.0 * p, "SALK": 0.1, "X_FePO4": 1e-6, "X_FeOH3": 1e-6}
    return chemp, chemp.concentrations(dose, base="zero"), "SPO4"


STATES = (
    [(f"bounded Fe{fe:g}/P2 pH6", metal(fe, 2.0), 6.0) for fe in (4.0, 5.0, 2.0)]
    + [(f"bounded Fe6/P4 pH{ph}", metal(6.0, 4.0), ph) for ph in (4.0, 5.0, 6.0, 7.0)]
    + [(f"chemp Fe6/P4 pH{ph}", mixed(6.0, 4.0), ph) for ph in (4.0, 5.0, 6.0, 7.0)]
    + [("chemp Fe2/P2 pH7", mixed(2.0, 2.0), 7.0)]
)
SEQUENCES = ((1e-6, 5.0), (1e-5, 5.0), (1e-7, 5.0), (1e-6, 4.85))
only = sys.argv[1] if len(sys.argv) > 1 else ""

done, start = 0, time.perf_counter()
for name, (model, C0, species), ph in STATES:
    if only not in name:
        continue
    marks, values = "", []
    for rtol, days in SEQUENCES:
        reactor = aquakin.BatchReactor(
            model,
            model.default_conditions().with_(pH=ph, T=298.15),
            settings=aquakin.SolverSettings(
                rtol=rtol, integrator=aquakin.IntegratorConfig(max_steps=20_000)
            ),
        )
        try:
            C = reactor.solve(C0, (0.0, days), t_eval=jnp.array([days])).C[-1]
            values.append(float(C[model.species_index[species]]))
            marks += "."
        except aquakin.integrate.StepBudgetError:
            marks += "X"
    done += marks.count(".")
    spread = np.ptp(values) / abs(np.median(values)) if values else np.nan
    print(f"{name:24s} {marks} P={np.median(values) if values else np.nan:.8g} spread={spread:.1e}", flush=True)
tag = os.environ.get("AQ_JAC", "") or "shipped"
rule = " +G" if os.environ.get("AQ_G") else ""
print(f"TOTAL {tag}{rule} {only}: {done} complete, {time.perf_counter() - start:.0f}s", flush=True)
