"""Reverse-mode gradients through an input that is steady at first and changes days
later (#2097).

The stable-adjoint backward pass carries the time as one more state, so its
sparsity pattern has a time column. A probe near the start of the run finds that
column empty when nothing changes yet.
"""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.integrate.colored_jacobian import materialize_colored_jacobian
from aquakin.integrate.seam import _autonomize
from aquakin.plant import Aeration, CSTRUnit, ExpressionController, MixerUnit, Plant
from aquakin.plant.bsm import bsm1_warm_start, build_bsm1
from aquakin.plant.influent import InfluentSeries, load_bsm1_influent
from aquakin.plant.mixer import SetpointSplitter
from tests.finite_difference import central_fd

#: Past the few time units from its start in which a probe happens to look.
CHANGE = 12.0


def _changing_plant(model, change):
    """Four tanks in series with a pumped recycle, steady to day ``CHANGE``. Then
    ``change`` rises for a day: the feed's ``"load"`` or ``"flow"``, the recycle
    ``"pump"``, or the ``"law"`` that sets the tanks' kLa."""
    low = {"SI": 30.0, "SS": 69.5, "XI": 51.0, "XS": 202.0, "XB_H": 28.0, "SNH": 31.6, "SALK": 7.0}
    high = {**low, "SS": 150.0, "SNH": 50.0, "XS": 350.0} if change == "load" else low
    C = jnp.stack([model.concentrations(c, base="zero") for c in (low, low, high, high)])
    Q = jnp.array([1000.0, 1000.0, 2000.0, 2000.0]) if change == "flow" else jnp.full(4, 1000.0)
    t = jnp.array([0.0, CHANGE, CHANGE + 1.0, 60.0])
    rise = f"clip(t - {CHANGE}, 0, 1)"
    law = f"120 + 80*{rise}" if change == "law" else "120"
    back = f"500 + 1500*{rise}" if change == "pump" else "500"
    plant = Plant("series", time_unit="d")
    plant.add_unit(MixerUnit("mix", ["feed", "back"], model))
    for i in range(4):
        plant.add_unit(CSTRUnit(f"t{i}", model, volume=300.0, input_port_names=["in"],
                                conditions={"T": 293.15}, aeration=Aeration(kla_signal="kla")))
    plant.add_unit(ExpressionController("blower", signal_name="kla", law=law))
    plant.add_unit(SetpointSplitter("pump", model, {"back": back}, remainder_port="out"))
    plant.add_influent("feed", InfluentSeries(t=t, Q=Q, C=C, model=model), to="mix.feed")
    line = ["mix", "t0", "t1", "t2", "t3", "pump"]
    for before, after in itertools.pairwise(line):
        plant.connect(before, after)
    plant.connect("pump.back", "mix.back")
    return plant


@pytest.mark.parametrize("change", ["load", "flow", "pump", "law"])
def test_the_time_column_is_declared_not_probed(asm1, change):
    """The backward pass carries the time as a state. Its column was probed near
    the start, where an input that changes on day 12 is constant, so the input's
    rate of change was summed into the state columns that shared its colour."""
    plant = _changing_plant(asm1, change)
    y0, params = plant.initial_state(), plant.default_parameters()
    assert plant._colored.adjoint_jacobian_builder(0.0, 1e-6, 1e-6, y0) is not None
    chord = plant._colored._adjoint_builder[4]
    rhs, start = _autonomize(lambda t, y, p: plant._rhs(t, y, p), y0, 0.0)
    # Tanks of different contents, so that a flow alone changes every one of them.
    uneven = np.random.default_rng(0).lognormal(0.0, 0.5, start.size)
    changing = ((jnp.abs(start) + 1.0) * uneven).at[-1].set(CHANGE + 0.5)
    dense = np.asarray(jax.jacfwd(lambda y: rhs(0.0, y, params))(changing))
    assert np.count_nonzero(dense[:-1, -1])  # an input is changing
    ours = np.asarray(materialize_colored_jacobian(chord, lambda y: rhs(0.0, y, params), changing))
    np.testing.assert_allclose(ours, dense, rtol=0, atol=1e-12 * np.abs(dense).max())


@pytest.mark.slow
@pytest.mark.parametrize("change", ["flow", "pump"])
def test_a_gradient_through_an_input_that_changes_late(asm1, change):
    """d(SNH)/d(muA) in the last tank was wrong by orders of magnitude, with no
    message."""
    plant = _changing_plant(asm1, change)
    params, y0 = plant.default_parameters(), plant.initial_state()
    entry = plant._state_layout["t3"][0] + asm1.species_index["SNH"]
    _reverse_matches_differences(plant, params, y0, CHANGE + 3.0, entry)


@pytest.mark.slow
def test_bsm1s_gradient_through_a_flow_step(asm1):
    """BSM1's tanks on a constant feed whose flow rises 40 % on day 15."""
    plant = build_bsm1(asm1, use_takacs=False)
    steady = load_bsm1_influent("dry", asm1)
    Q, C = steady.Q.mean(), steady.C.mean(axis=0)
    plant.add_influent("feed", InfluentSeries(
        t=jnp.array([0.0, 15.0, 15.01, 30.0]), Q=Q * jnp.array([1.0, 1.0, 1.4, 1.4]),
        C=jnp.tile(C, (4, 1)), model=asm1))
    y0 = bsm1_warm_start(plant, asm1)
    entry = plant._state_layout["tank5"][0] + asm1.species_index["SNH"]
    _reverse_matches_differences(plant, plant.default_parameters(), y0, 16.0, entry)


def _reverse_matches_differences(plant, params, y0, end_time, entry):
    k = plant.parameter_index("asm1.muA")

    def end(p):
        times = jnp.array([end_time])
        return plant.solve((0.0, end_time), times, params=p, y0=y0, rtol=1e-7).state[-1, entry]

    assert plant.colored_jacobian_decision()
    reverse = float(jax.grad(end)(params)[k])
    assert reverse == pytest.approx(central_fd(end, params, k, rel_step=1e-3), rel=2e-3)
