"""The plant calibration and identifiability tools check their inputs as the
reactor tools do, through the same functions.

``t_obs`` goes through the one ``check_t_obs`` (reactor ``calibrate`` and
``fisher_information``, ``Plant.calibrate``, ``plant_fisher_information``), a
multi-run ``t_span`` / ``y0`` list is split by the one ``per_run_span`` /
``per_run`` (``Plant.calibrate`` and ``plant_fisher_information``), and
``Plant.solve_sensitivity`` checks ``t_eval`` with the reactors'
``validate_t_eval``. Each case here was a crash deep in a solve, or a silently
wrong answer, before.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.integrate.fisher import Experiment
from aquakin.plant import plant_fisher_information

K = "simple_decay.A_to_B.k"
T_OBS = jnp.linspace(1.0, 10.0, 5)
OBSERVABLES = [("tank", ["A"])]
SIGMA = 0.01


@pytest.fixture(scope="module")
def plant(shared_cstr_plant):
    """The one-tank plant on the A -> B model (``K`` is its rate constant)."""
    return shared_cstr_plant


@pytest.fixture(scope="module")
def observations(plant):
    """The tank's ``A`` at ``T_OBS`` from the default state and parameters."""
    sol = plant.solve(t_span=(0.0, float(T_OBS[-1])), t_eval=T_OBS)
    return plant.stream(sol, "tank").C_named("A")[:, None]


# --- t_obs -------------------------------------------------------------------


def test_plant_fisher_information_refuses_a_negative_t_obs(plant):
    """A design sampled before the start is refused, as ``Plant.calibrate`` and
    ``fisher_information`` refuse it."""
    with pytest.raises(ValueError, match=r"run 0: t_obs must be non-negative; got -5\.0"):
        plant_fisher_information(plant, OBSERVABLES, jnp.linspace(-5.0, 15.0, 6), [K], sigma=SIGMA)


def test_every_entry_point_refuses_a_non_finite_t_obs(plant, observations, shared_decay_reactor):
    """An infinite sampling time is named, in each tool's own words for where."""
    t_bad = T_OBS.at[-1].set(jnp.inf)
    with pytest.raises(ValueError, match=r"run 0: t_obs must be finite"):
        plant_fisher_information(plant, OBSERVABLES, t_bad, [K], sigma=SIGMA)
    with pytest.raises(ValueError, match=r"dataset 0: t_obs must be finite"):
        plant.calibrate(observations, t_bad, [K], target="tank", observed_channels=["A"])
    with pytest.raises(ValueError, match=r"experiment 0: t_obs must be finite"):
        aquakin.fisher_information(
            shared_decay_reactor,
            Experiment(jnp.asarray([1.0, 0.0]), t_bad, sigma=SIGMA, observed_species=["A"]),
            ["A_to_B.k"],
        )
    with pytest.raises(ValueError, match=r"t_obs must be finite"):
        aquakin.calibrate(
            shared_decay_reactor,
            jnp.asarray([1.0, 0.0]),
            observations,
            t_bad,
            ["A_to_B.k"],
            observed_species=["A"],
        )


def test_fisher_information_names_a_descending_t_obs_as_such(shared_decay_reactor):
    """The reactor design names which rule ``t_obs`` broke."""
    with pytest.raises(ValueError, match=r"experiment 0: t_obs must be strictly ascending\."):
        aquakin.fisher_information(
            shared_decay_reactor,
            Experiment(jnp.asarray([1.0, 0.0]), T_OBS[::-1], sigma=SIGMA, observed_species=["A"]),
            ["A_to_B.k"],
        )


# --- per-run t_span / y0 -----------------------------------------------------


@pytest.mark.parametrize("n_spans", [1, 3])
def test_plant_calibrate_refuses_a_t_span_list_of_the_wrong_length(
    plant, observations, n_spans
):
    """A two-dataset fit given one window per dataset too few (which indexed
    past the list) or too many (which dropped the last silently) is refused."""
    y0 = plant.initial_state()
    with pytest.raises(
        ValueError, match=rf"t_span has {n_spans} entries but there are 2 datasets"
    ):
        plant.calibrate(
            [observations, observations],
            [T_OBS, T_OBS],
            [K],
            target="tank",
            observed_channels=["A"],
            y0=[y0, y0],
            t_span=[(0.0, 10.0)] * n_spans,
        )


def test_plant_calibrate_refuses_a_y0_list_of_the_wrong_length(plant, observations):
    y0 = plant.initial_state()
    with pytest.raises(ValueError, match="y0 has 3 entries but there are 2 datasets"):
        plant.calibrate(
            [observations, observations],
            [T_OBS, T_OBS],
            [K],
            target="tank",
            observed_channels=["A"],
            y0=[y0, y0, y0],
        )


def test_plant_fisher_information_refuses_a_t_span_list_of_the_wrong_length(plant):
    with pytest.raises(ValueError, match="t_span has 3 entries but there are 2 runs"):
        plant_fisher_information(
            plant, OBSERVABLES, [T_OBS, T_OBS], [K], sigma=SIGMA, t_span=[(0.0, 10.0)] * 3
        )


def test_a_one_run_list_design_equals_the_single_run_design(plant):
    """``t_obs``, ``y0`` and ``t_span`` given as one-entry lists describe the
    same single run as the bare values, so the information is the same."""
    y0 = plant.initial_state()
    single = plant_fisher_information(
        plant, OBSERVABLES, T_OBS, [K], sigma=SIGMA, y0=y0, t_span=(0.0, 10.0)
    )
    listed = plant_fisher_information(
        plant, OBSERVABLES, [T_OBS], [K], sigma=SIGMA, y0=[y0], t_span=[(0.0, 10.0)]
    )
    np.testing.assert_allclose(listed.matrix, single.matrix, rtol=1e-12)


# --- solve_sensitivity t_eval ------------------------------------------------


def test_solve_sensitivity_refuses_t_eval_outside_t_span(plant):
    """A save time past the end is refused up front, as a reactor refuses it,
    rather than ending in a collapsed step deep in the solve."""
    with pytest.raises(ValueError, match=r"t_eval must lie within t_span \[0\.0, 1\.0\]"):
        plant.solve_sensitivity(None, [K], t_span=(0.0, 1.0), t_eval=jnp.asarray([0.5, 2.0]))
