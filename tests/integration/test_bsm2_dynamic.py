"""Dynamic-influent BSM2 integration tests.

Drives the open-loop BSM2 plant with a time-varying influent and checks it
integrates efficiently to a finite, stable trajectory. This is the BSM2-scale
counterpart of the BSM1 dynamic test and exercises the fixed-flow-pump fix on
the 167-state, two-model (ASM1 + ADM1) plant: the recycle flows stay bounded
under diurnal / wet-weather forcing, so the monolithic solve does not blow up.

The influent files are synthesised (see ``scripts/generate_bsm2_influent.py``),
so these assert *qualitative* behaviour (finite, stable, plant stays healthy),
not published BSM2 dynamic metrics.
"""

import jax.numpy as jnp
import pytest

import aquakin
from aquakin.plant.bsm import bsm2_warm_start
from aquakin.plant.bsm.bsm2 import (
    bsm2_asm1_model,
    bsm2_constant_influent,
    bsm2_parameters,
    build_bsm2,
)
from aquakin.plant.influent import load_bsm2_influent

# Both tests solve the full two-model BSM2 plant (an algebraic steady state +
# dynamic runs), so they are marked slow: merge-to-main suite, not the fast gate.


_SS_CACHE = {}


def _models():
    # The BSM2-configured ASM1 (temperature corrections referenced to 15 °C) so
    # the seasonal influent temperature drives the kinetics from the right base.
    return bsm2_asm1_model(), aquakin.load_model("adm1")


def _build(asm1, adm1, influent):
    plant = build_bsm2(asm1_model=asm1, adm1_model=adm1)
    plant.add_influent("feed", influent)
    return plant


def _steady_state(asm1, adm1):
    """The constant-influent BSM2 steady state (computed once, cached), used as
    the dynamic-run initial condition.

    Solved algebraically (pseudo-transient continuation from the warm start)
    rather than by a 150-day dynamic solve: the two agree to a scaled state
    difference of about 6e-4, and the tests below assert on the 14-day dynamic
    response, not on how the steady state is reached."""
    if "y" in _SS_CACHE:
        return _SS_CACHE["y"]
    plant = _build(asm1, adm1, bsm2_constant_influent(asm1))
    ss = plant.steady_state(bsm2_parameters(asm1, adm1), y0=bsm2_warm_start(plant))
    assert bool(ss.converged)
    _SS_CACHE["y"] = ss.state
    return _SS_CACHE["y"]


def _run_dynamic(profile, t_end=14.0):
    asm1, adm1 = _models()
    y_ss = _steady_state(asm1, adm1)
    plant = _build(asm1, adm1, load_bsm2_influent(profile, asm1))
    n_save = int(t_end) + 1
    sol = plant.solve(
        t_span=(0.0, t_end), t_eval=jnp.linspace(0.0, t_end, n_save),
        params=bsm2_parameters(asm1, adm1), y0=y_ss,
        rtol=1e-4, atol=1e-3,
        integrator=aquakin.IntegratorConfig(max_steps=200_000),
    )
    return plant, sol


@pytest.mark.slow
def test_bsm2_dry_weather_runs_dynamic():
    """The dynamic dry-weather influent drives the full plant efficiently to a
    finite, healthy trajectory (the recycle flows stay bounded -- issue #30 at
    BSM2 scale)."""
    plant, sol = _run_dynamic("dry", t_end=14.0)
    assert jnp.all(jnp.isfinite(sol.state))
    # Activated sludge stays healthy under diurnal forcing.
    assert float(sol.C_named("tank5", "XB_H")[-1]) > 1500.0
    assert float(sol.C_named("tank5", "SNH")[-1]) < 3.0
    assert float(sol.C_named("tank5", "SNO")[-1]) > 3.0
    # Digester keeps producing methane.
    adm1 = plant.units["digester"].model
    dstate = plant.states_by_unit(sol.final_state)["digester"]
    assert float(dstate[adm1.species_index["S_gas_ch4"]]) > 1.0


@pytest.mark.slow
def test_bsm2_rain_weather_stable():
    """A wet-weather (rain) event -- doubling the influent flow -- stays finite
    and stable (the fixed recycle pumps keep throughput bounded)."""
    plant, sol = _run_dynamic("rain", t_end=14.0)
    assert jnp.all(jnp.isfinite(sol.state))
    assert float(sol.C_named("tank5", "XB_H")[-1]) > 1500.0
