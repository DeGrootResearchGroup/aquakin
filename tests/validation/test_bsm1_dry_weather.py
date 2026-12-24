"""Validation: open-loop BSM1 on the dry-weather influent matches the benchmark.

The benchmark's dynamic protocol (Alex et al. 2008): the open-loop plant at its
steady state under the constant influent, 14 days of the dry-weather influent to
condition it, then 14 more days of the same influent, scored over days 7 to 14.
The reference values are the benchmark's published open-loop dynamic results:
the flow-weighted average effluent and the updated-convention indices. The
plant uses the BSM1 kinetic parameters (15 °C) and the benchmark settler's flux
rule (``settler_interface_flux="takacs"``).

The averages carry five significant figures, and every effluent species agrees
to within 5e-4, so they are compared at 1e-3. One figure is further off: the
sludge production, 2440.1 kg SS/d against the published 2435.7 (0.18 %), and
the OCI through its ``5 × sludge`` term (0.14 %). The aeration and pumping
energies agree to every published digit, so they are compared at 1e-6 and the
sludge and OCI at 3e-3.

References
----------
Alex, J. et al. (2008). Benchmark Simulation Model no. 1 (BSM1). IWA Task
Group on Benchmarking of Control Strategies for WWTPs, Lund University report
LTH-IEA-7229.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant.bsm import build_bsm1, evaluate_bsm1, load_bsm1_influent
from aquakin.plant.bsm.bsm1 import BSM1_Q_AVG
from aquakin.plant.bsm.bsm2 import BSM2_ASM1_PARAMETERS

pytestmark = pytest.mark.validation

#: The BSM1 constant (stabilization) influent, report Table 5.
_CONSTANT = {
    "SI": 30.0,
    "SS": 69.5,
    "XI": 51.2,
    "XS": 202.32,
    "XB_H": 28.17,
    "SNH": 31.56,
    "SND": 6.95,
    "XND": 10.59,
    "SALK": 7.0,
}

#: The published flow-weighted average effluent over days 7-14 (g/m³; SALK mol/m³).
_EFFLUENT = {
    "SS": 0.97352,
    "XI": 4.5794,
    "XS": 0.22285,
    "XB_H": 10.2208,
    "XB_A": 0.54217,
    "XP": 1.7572,
    "SO": 0.74639,
    "SNO": 8.8238,
    "SNH": 4.7589,
    "SND": 0.72901,
    "XND": 0.015691,
    "SALK": 4.4562,
}
_EFFLUENT_FLOW = 18061.3325  # m³/d
_EQI = 6690.1049  # kg/d, updated convention
_OCI = 16148.0067  # updated convention
_AERATION_ENERGY = 3341.3867  # kWh/d, updated convention
_PUMPING_ENERGY = 388.17  # kWh/d, updated convention
_SLUDGE = 2435.69  # kg SS/d to disposal


def _plant(asm1, influent):
    plant = build_bsm1(asm1, settler_interface_flux="takacs")
    plant.add_influent("feed", influent, to=plant.influent_endpoint)
    # BSM1's kinetic parameters (its asm1init.m), the same 15 °C set as BSM2's,
    # applied at the model's reference temperature so no correction acts on them.
    params = plant.parameter_values({f"asm1.{k}": v for k, v in BSM2_ASM1_PARAMETERS.items()})
    return plant, params


@pytest.fixture(scope="module")
def scored_week():
    """The plant, its parameters and the solution over days 7-14, saved every 15 min."""
    asm1 = aquakin.load_model("asm1")
    steady_plant, steady_params = _plant(asm1, asm1.influent(_CONSTANT, Q=BSM1_Q_AVG))
    steady = steady_plant.steady_state(steady_params)
    assert bool(steady.converged)
    plant, params = _plant(asm1, load_bsm1_influent("dry", asm1))
    conditioned = plant.solve((0.0, 14.0), jnp.asarray([14.0]), params, y0=steady.state)
    t_eval = jnp.linspace(7.0, 14.0, 7 * 96 + 1)
    solution = plant.solve((0.0, 14.0), t_eval, params, y0=conditioned.final_state)
    return plant, params, solution


@pytest.mark.verifies(
    "asm1",
    source="Alex et al. 2008, BSM1 open-loop dry-weather results",
    against="benchmark",
    scope="full",
)
@pytest.mark.validates("asm1", source="Alex et al. 2008, BSM1 open-loop dry-weather results", against="benchmark", parameters="published")
def test_the_average_effluent_is_the_published_one(scored_week):
    plant, _, solution = scored_week
    index = plant.units["tank1"].model.species_index
    effluent = plant.stream(solution, plant.effluent_endpoint)
    C, Q = np.asarray(effluent.C), np.asarray(effluent.Q).reshape(-1)
    average = (C * Q[:, None]).sum(axis=0) / Q.sum()
    misses = [
        (s, float(average[index[s]]), v)
        for s, v in _EFFLUENT.items()
        if float(average[index[s]]) != pytest.approx(v, rel=1e-3)
    ]
    assert misses == []
    assert float(Q.mean()) == pytest.approx(_EFFLUENT_FLOW, rel=1e-4)


def test_the_indices_are_the_published_ones(scored_week):
    plant, params, solution = scored_week
    evaluation = evaluate_bsm1(plant, solution, params)
    assert evaluation.eqi == pytest.approx(_EQI, rel=1e-3)
    assert evaluation.aeration_energy == pytest.approx(_AERATION_ENERGY, rel=1e-6)
    assert evaluation.pumping_energy == pytest.approx(_PUMPING_ENERGY, rel=1e-6)
    assert evaluation.sludge_production == pytest.approx(_SLUDGE, rel=3e-3)
    assert evaluation.oci == pytest.approx(_OCI, rel=3e-3)
