"""Validation: BSM1 in dry, rain and storm weather gives the benchmark's results.

The benchmark's dynamic protocol (Alex et al. 2008): the plant at its steady
state under the constant influent, 14 days of the dry-weather influent, then 14
days of the weather to be scored, over days 7 to 14. The reference values are
the benchmark's published dynamic results for the open loop and for the default
closed loop, with the updated indices. The plant uses the BSM1 kinetic
parameters (15 °C) and the benchmark settler's flux rule.

The open loop has no instruments, so it is the same plant as the reference:
its indices are compared at 3e-4. The reference's closed loop reads delayed
and noisy sensors, and this one ideal sensors, which gives an effluent quality
index 0.15 % lower in all three weathers (in rain, the benchmark's sensors
without their noise bring it to 0.04 %); it is compared at 2e-3, and the cost
index, which the instruments hardly move, at 3e-4. A share of time over a limit
is compared to two of the 15-minute samples.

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
from aquakin.plant.bsm import (
    build_bsm1,
    build_bsm1_closed_loop,
    evaluate_bsm1,
    load_bsm1_influent,
)
from aquakin.plant.bsm.bsm1 import BSM1_Q_AVG
from aquakin.plant.bsm.bsm2 import BSM2_ASM1_PARAMETERS
from tests.validation.test_bsm1_dry_weather import _CONSTANT

pytestmark = pytest.mark.validation

#: Per loop and weather: EQI (kg/d), OCI, sludge production (kg SS/d) and the
#: share of the week the effluent ammonia is over 4 g N/m³ (%).
_PUBLISHED = {
    ("open", "dry"): (6690.1049, 16148.0067, 2435.6900, 62.5000),
    ("open", "rain"): (8935.2016, 15731.7933, 2352.4473, 63.2440),
    ("open", "storm"): (8021.7327, 16966.3518, 2599.3590, 64.4345),
    ("closed", "dry"): (6123.0182, 16382.4026, 2440.6056, 17.1131),
    ("closed", "rain"): (8184.7262, 15984.5472, 2357.5863, 27.0833),
    ("closed", "storm"): (7220.7240, 17253.5664, 2605.4901, 26.9345),
}
_EQI_RTOL = {"open": 3e-4, "closed": 2e-3}
_SAMPLE = 100.0 / (7 * 96)


def _plant(asm1, loop, influent):
    build = build_bsm1 if loop == "open" else build_bsm1_closed_loop
    plant = build(asm1, settler_interface_flux="takacs")
    plant.add_influent("feed", influent, to=plant.influent_endpoint)
    params = plant.parameter_values({f"asm1.{k}": v for k, v in BSM2_ASM1_PARAMETERS.items()})
    return plant, params


@pytest.fixture(scope="module", params=["open", "closed"])
def conditioned(request):
    """The loop, the model, and the plant's state after 14 days of dry weather."""
    asm1 = aquakin.load_model("asm1")
    plant, params = _plant(asm1, request.param, asm1.influent(_CONSTANT, Q=BSM1_Q_AVG))
    steady = plant.steady_state(params)
    assert bool(steady.converged)
    plant, params = _plant(asm1, request.param, load_bsm1_influent("dry", asm1))
    state = plant.solve((0.0, 14.0), jnp.asarray([14.0]), params, y0=steady.state).final_state
    return request.param, asm1, state


@pytest.mark.verifies(
    "asm1",
    source="Alex et al. 2008, BSM1 dynamic results in dry, rain and storm weather",
    against="benchmark",
    scope="full",
)
@pytest.mark.validates(
    "asm1",
    source="Alex et al. 2008, BSM1 dynamic results in dry, rain and storm weather",
    against="benchmark",
    parameters="published",
)
@pytest.mark.parametrize("weather", ["dry", "rain", "storm"])
def test_the_scored_week_is_the_published_one(conditioned, weather):
    loop, asm1, state = conditioned
    plant, params = _plant(asm1, loop, load_bsm1_influent(weather, asm1))
    t_eval = jnp.linspace(7.0, 14.0, 7 * 96 + 1)
    solution = plant.solve((0.0, 14.0), t_eval, params, y0=state)
    scored = evaluate_bsm1(plant, solution, params)
    eqi, oci, sludge, over = _PUBLISHED[loop, weather]
    assert scored.eqi == pytest.approx(eqi, rel=_EQI_RTOL[loop])
    assert scored.sludge_production == pytest.approx(sludge, rel=3e-4)
    assert scored.oci == pytest.approx(oci, rel=3e-4)
    ammonia = np.asarray(plant.stream(solution, plant.effluent_endpoint).C_named("SNH"))
    # The published share weighs each sample by the interval that follows it.
    assert 100.0 * np.mean(ammonia[:-1] > 4.0) == pytest.approx(over, abs=2 * _SAMPLE)
