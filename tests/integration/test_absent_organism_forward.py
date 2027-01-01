"""Forward derivatives through a solve where an organism is at exactly zero (#2159).

An ``asm1`` batch with plenty of oxygen and no nitrifiers. The nitrifiers' derivative
by the heterotrophs' decay rate is 0; round-off in it used to grow as they would, and after
60 d the ammonia's was -1.7e12 for -1.0.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin import DifferentiationConfig
from tests.helpers import FORWARD_MODE_MAX_STEPS

REVERSE = DifferentiationConfig()
FORWARD = DifferentiationConfig(mode="forward", method="through_solve")


def _reactor(model, rtol=1e-6, diff=REVERSE, **integrator):
    return aquakin.BatchReactor(model, model.default_conditions(), settings=aquakin.SolverSettings(
        rtol=rtol, diff=diff, integrator=aquakin.IntegratorConfig(**integrator)))


def _start(model):
    C = model.default_concentrations().at[model.species_index["SO"]].set(2000.0)
    return C.at[model.species_index["XB_A"]].set(0.0)


@pytest.fixture(scope="module")
def slopes(asm1):
    """``(days, ammonia)``: its derivative by ``bH`` at the model's own value, by a
    central difference of tight solves, which no derivative of the solver enters."""
    reactor, days = _reactor(asm1, rtol=1e-10), jnp.array([20.0, 40.0, 60.0])
    params, at = asm1.default_parameters(), asm1.param_index["bH"]
    up, down = (reactor.solve(_start(asm1), (0.0, 60.0), t_eval=days,
                              params=params.at[at].add(d)).C[:, asm1.species_index["SNH"]]
                for d in (1e-3, -1e-3))
    return days, np.asarray(up - down) / 2e-3


@pytest.mark.parametrize("options", [{}, {"order": 5}, {"reuse_jacobian": True},
                                     {"persistent_newton": True}],
                         ids=["default", "order 5", "reuse_jacobian", "persistent_newton"])
def test_a_forward_derivative_is_the_difference_of_the_solve(asm1, slopes, options):
    days, expected = slopes
    reactor = _reactor(asm1, diff=FORWARD, max_steps=FORWARD_MODE_MAX_STEPS, **options)
    params, at = asm1.default_parameters(), asm1.param_index["bH"]

    def states(value):
        return reactor.solve(_start(asm1), (0.0, 60.0), t_eval=days,
                             params=params.at[at].set(value)).C

    found = np.asarray(jax.jacfwd(states)(params[at]))
    np.testing.assert_array_equal(found[:, asm1.species_index["XB_A"]], 0.0)
    np.testing.assert_allclose(found[:, asm1.species_index["SNH"]], expected, rtol=1e-3)


def test_the_fisher_information_is_that_of_the_solve(asm1, slopes):
    """By the logarithm of ``bH``, as a fit has it."""
    days, expected = slopes
    design = aquakin.Experiment(C0=_start(asm1), t_obs=days, observed_species=["SNH"], sigma=1.0)
    found = aquakin.fisher_information(_reactor(asm1), design, ["bH"])
    by_log = asm1.default_parameters()[asm1.param_index["bH"]] * expected
    np.testing.assert_allclose(found.matrix, [[np.sum(by_log**2)]], rtol=2e-3)


@pytest.mark.parametrize("inner, outer", [("seed", "muA"), ("muA", "seed")])
def test_a_second_derivative_by_the_seed_and_the_growth_rate(asm1, inner, outer):
    """The derivative by ``muA`` is 0 without nitrifiers, and its own by their seed is not:
    -28.8 for the ammonia after 2 d, which an exact zero carried over makes -15.7."""
    reactor = _reactor(asm1, rtol=1e-8, diff=FORWARD, max_steps=FORWARD_MODE_MAX_STEPS)
    params, at = asm1.default_parameters(), asm1.param_index["muA"]
    of = jnp.array([asm1.species_index["SNH"], asm1.species_index["XB_A"]])

    def end(seed, muA):
        return reactor.solve(_start(asm1).at[asm1.species_index["XB_A"]].set(seed), (0.0, 2.0),
                             params=params.at[at].set(muA)).C[-1, of]

    which = {"seed": 0, "muA": 1}
    found = jax.jacfwd(jax.jacfwd(end, which[inner]), which[outer])(0.0, params[at])
    by_seed, h = jax.jit(jax.jacfwd(end, 0)), 1e-3
    expected = (by_seed(0.0, params[at] + h) - by_seed(0.0, params[at] - h)) / (2 * h)
    assert float(expected[0]) == pytest.approx(-28.82, abs=0.01)
    np.testing.assert_allclose(found, expected, rtol=1e-4)


def test_a_design_that_seeds_the_organism_is_found(asm1):
    """The design's gradient differentiates the forward Jacobian by the seed. With a zero
    carried over from the first derivative it points the wrong way, and the search ends
    at no seed, where it started, with a log determinant of -1.10 for 2.75."""
    start = aquakin.Experiment(C0=_start(asm1), t_obs=jnp.array([1.0, 2.0, 4.0]),
                               observed_species=["SNH", "SNO"], sigma=1.0)
    found = aquakin.optimize_experiment(_reactor(asm1), start, ["bH", "muH"], optimize_times=False,
                                        initial_bounds={"XB_A": (0.0, 50.0)})
    seed = found.experiments[0].C0[asm1.species_index["XB_A"]]
    assert seed == pytest.approx(1.428, abs=0.05)
    assert found.value == pytest.approx(2.753, abs=0.01)
