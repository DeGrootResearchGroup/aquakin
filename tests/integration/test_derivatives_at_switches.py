"""Plant sensitivities where a state is held or a unit changes phase (#2074)."""

import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant import CSTRUnit, PlantSensitivitySettings, StorageTank
from aquakin.plant.influent import InfluentSeries
from aquakin.plant.plant import Plant
from aquakin.plant.sbr import SBRPhase
from tests.finite_difference import central_fd

K = "simple_decay.A_to_B.k"
FEED, TAU = 8.0, 20.0  # inlet A, and the tank's retention time V/Q


@pytest.fixture(scope="module")
def full_storage(simple_model):
    """A tank of first-order decay feeding a storage tank that starts above its
    full level with no release: it bypasses, so its volume and contents are held."""
    plant = Plant("full", time_unit="s")
    plant.add_unit(CSTRUnit("tank", simple_model, volume=200.0, input_port_names=["in"],
                            conditions=simple_model.condition_defaults()))
    plant.add_unit(StorageTank("store", simple_model, volume=100.0, initial_fraction=0.95))
    plant.add_influent("feed", InfluentSeries.constant(simple_model, {"A": FEED}, Q=10.0),
                       to="tank.in")
    plant.connect("tank", "store")
    return plant


@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_a_held_state_leaves_the_other_sensitivities_right(full_storage, mode):
    """``A = A_in / (1 + k tau)`` in the tank, in both directions of
    differentiation, for the rate constant and a scale on the influent's load. Every entry
    was NaN."""
    plant = full_storage
    k = float(plant.default_parameters()[plant.parameter_index(K)])
    load = {"kind": "influent_concentration", "port": "feed", "species": "A"}
    got = plant.steady_state_sensitivity(
        output_fn=lambda y: y[:1], wrt=[K], operating=[load], mode=mode
    )
    exact = [-FEED * TAU / (1 + k * TAU) ** 2, FEED / (1 + k * TAU)]
    np.testing.assert_allclose(np.asarray(got)[0], exact, rtol=1e-8)


def test_an_output_that_reads_a_held_state_is_named(full_storage):
    """Its own part is 0, as in the gradient of ``steady_state``, and it says so."""
    full_storage.initial_state()  # builds the layout
    offset, _ = full_storage._state_layout["store"]
    with pytest.warns(UserWarning, match="read 'store.A', held at the value"):
        got = full_storage.steady_state_sensitivity(output_fn=lambda y: y[offset], wrt=[K])
    np.testing.assert_array_equal(np.asarray(got), 0.0)


@pytest.mark.parametrize("corrector", ["staggered", "simultaneous"])
def test_forward_sensitivity_lands_on_an_sbrs_phases(make_small_sbr_plant, corrector):
    """A long quiet react phase, in which the substrate is used up and nothing
    moves, is followed by a short second fill. The simultaneous corrector stepped
    over that fill, and gave about 1e-53 for both."""
    phases = [
        SBRPhase("fill", 5.0, feed=True),
        SBRPhase("react", 3e4, mixed=True),
        SBRPhase("refill", 0.2, feed=True),
        SBRPhase("decant", 6.0, decant=True),
        SBRPhase("idle", 1.0),
    ]
    plant = make_small_sbr_plant(
        "storage", Q=1e-3, phases=phases, storage_volume=200.0, decant_flow=1.0
    )
    params, y0 = plant.default_parameters(), plant.initial_state()
    k = plant.parameter_index("sbr_decay.A_to_B.k")
    end = jnp.array([0.0, 30007.2])  # during the decant, after the second fill

    def final(p):
        return plant.solve((0.0, end[-1]), end, params=p, y0=y0, rtol=1e-8).state[-1, 0]

    _, ys, S = plant.solve_sensitivity(
        params, [k], t_span=(0.0, float(end[-1])), t_eval=end, y0=y0,
        settings=PlantSensitivitySettings(rtol=1e-4, corrector=corrector),
    )
    assert float(ys[-1, 0]) == pytest.approx(float(final(params)), rel=0.02)
    expected = central_fd(final, params, k, rel_step=1e-3)
    assert float(S[-1, 0, 0]) == pytest.approx(expected, rel=0.02)
