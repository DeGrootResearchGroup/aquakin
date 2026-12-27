"""A reverse-mode gradient whose sparsity pattern misses an entry (#2108): the
backward pass notices at the step where the entry matters, does that step again
with the dense Jacobian, and warns once.

The pattern is made to miss what a pump carries once it starts, as it did before
the couplings came from the plant's wiring (#2050).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aquakin import IntegratorConfig
from aquakin.integrate import pattern_miss
from aquakin.integrate.pattern_miss import PatternedJacobian, PatternMiss, step_miss
from aquakin.plant import CSTRUnit, Plant, colored
from aquakin.plant.influent import InfluentSeries
from aquakin.utils.run_warnings import collect_warnings
from tests.integration.test_late_flow_gradient import COLOURED, START, _tiny_plant

DENSE = IntegratorConfig(colored_jacobian=False)
WARNING = "sparsity pattern"


@pytest.fixture
def blinded(monkeypatch):
    """The pattern without the wiring's couplings, and a guard that looks at the
    start only, so that nothing notices before the backward pass."""
    monkeypatch.setattr(
        colored, "wiring_pattern", lambda p: np.zeros((p._total_state_size,) * 2, dtype=bool)
    )
    monkeypatch.setattr(colored, "_times_inputs_change", lambda *a, **k: [])


def _gradient(plant, where, integrator, transform=lambda f: f):
    y0, entry = plant.initial_state(), plant._state_layout[where][0]
    times = jnp.array([START + 1.0])

    def end(p):
        sol = plant.solve((0.0, START + 1.0), times, params=p, y0=y0, rtol=1e-6, integrator=integrator)
        return sol.state[-1, entry]

    return transform(jax.grad(end))


def _pattern_warnings(raised):
    return [e["message"] for e in raised if WARNING in e["message"]]


@pytest.mark.parametrize("kind", ["storage", "recycle"])
def test_a_missed_entry_is_repaired_with_one_warning(simple_model, blinded, monkeypatch, kind):
    plant, where = _tiny_plant(simple_model, kind)
    params = plant.default_parameters()
    dense = np.asarray(_gradient(plant, where, DENSE)(params))
    with collect_warnings() as raised:
        ours = np.asarray(_gradient(plant, where, COLOURED)(params))
    assert plant._colored._adjoint_builder[2]  # the coloured backward pass ran
    np.testing.assert_allclose(ours, dense, rtol=1e-9)
    (message,) = _pattern_warnings(raised)
    assert f"{where}.A" in message and "please report" in message

    # Without the check the same gradient is wrong, so the case tests something.
    monkeypatch.setattr(pattern_miss, "PATTERN_MISMATCH", np.inf)
    plant, where = _tiny_plant(simple_model, kind)
    unchecked = np.asarray(_gradient(plant, where, COLOURED)(params))
    assert np.abs(unchecked - dense).max() > 1e-3 * np.abs(dense).max()


def test_a_right_pattern_gives_no_warning_and_the_same_gradient(simple_model, monkeypatch):
    plant, where = _tiny_plant(simple_model, "recycle")
    params = plant.default_parameters()
    with collect_warnings() as raised:
        checked = np.asarray(_gradient(plant, where, COLOURED)(params))
    assert not _pattern_warnings(raised)
    monkeypatch.setattr(pattern_miss, "PATTERN_MISMATCH", np.inf)
    plant, where = _tiny_plant(simple_model, "recycle")
    np.testing.assert_array_equal(checked, _gradient(plant, where, COLOURED)(params))


def test_a_batch_under_jit_is_repaired(simple_model, blinded):
    plant, where = _tiny_plant(simple_model, "storage")
    params = plant.default_parameters()
    batch = jnp.stack([params, 1.1 * params])
    dense = [np.asarray(_gradient(plant, where, DENSE)(p)) for p in batch]
    with collect_warnings() as raised:
        ours = np.asarray(_gradient(plant, where, COLOURED, lambda f: jax.jit(jax.vmap(f)))(batch))
    np.testing.assert_allclose(ours, dense, rtol=1e-9)
    assert _pattern_warnings(raised)


def test_the_adjoint_trajectory_is_repaired(simple_model, blinded):
    def run(integrator):
        plant, where = _tiny_plant(simple_model, "storage")
        plant.initial_state()
        entry = plant._state_layout[where][0]
        return plant.adjoint_trajectory(
            lambda y: y[entry], (0.0, START + 1.0), jnp.array([START + 1.0]), integrator=integrator
        )

    with collect_warnings() as raised:
        ours = run(COLOURED)
    assert len(_pattern_warnings(raised)) == 1
    np.testing.assert_allclose(ours.params_grad, run(DENSE).params_grad, rtol=1e-9)


class _LateTerm(CSTRUnit):
    """A tank with a term on day 30 that its declared pattern does not have: A is
    lost by an amount that depends on B."""

    def rhs(self, t, state, inputs, params, signals=None):
        change = super().rhs(t, state, inputs, params, signals)
        a, b = (self.model.species_index[s] for s in "AB")
        return change.at[a].add(-0.05 * jnp.clip(t - START, 0.0, 1.0) * state[b])


def test_a_unit_whose_own_pattern_is_wrong_later_is_repaired(simple_model):
    """The unit's fault, not the plant's: nothing at the start shows it."""
    def plant():
        plant = Plant("odd", time_unit="s")
        plant.add_unit(_LateTerm("late", simple_model, volume=200.0, input_port_names=["in"],
                                 conditions=simple_model.condition_defaults()))
        plant.add_influent("feed", InfluentSeries.constant(simple_model, {"A": 100.0}, Q=20.0), to="late.in")
        plant.initial_state()
        return plant

    ours = plant()
    params = ours.default_parameters()
    with collect_warnings() as raised:
        gradient = np.asarray(_gradient(ours, "late", COLOURED)(params))
    (message,) = _pattern_warnings(raised)
    assert "late.A" in message
    np.testing.assert_allclose(gradient, _gradient(plant(), "late", DENSE)(params), rtol=1e-9)


def _builder(J, missing=None):
    """A builder of the constant Jacobian ``J`` that loses the entry ``missing``,
    summed into the column it shares a colour with."""
    seen = np.array(J)
    if missing is not None:
        row, column, shared = missing
        seen[row, shared] += seen[row, column]
        seen[row, column] = 0.0
    return PatternedJacobian(lambda f, y, v: (jnp.asarray(seen), jnp.asarray(J) @ v), str)


def test_a_column_summed_into_its_colours_other_column_is_seen():
    """At states of equal size, where a trial direction of equal steps would give
    the wrong Jacobian and the right one the same product."""
    J = np.diag([-1.0, -2.0, -3.0]) + 0.0
    J[0, 2] = 5.0
    y, kappa = jnp.zeros(3), jnp.ones(3)
    _, off, terms = _builder(J).checked(None, y)
    assert float(step_miss(kappa, off, terms).size) < 1e-15
    _, off, terms = _builder(J, missing=(0, 2, 1)).checked(None, y)
    miss = step_miss(kappa, off, terms)
    assert float(miss.size) > 1e-3 and int(miss.state) == 0
    # A row the backward step does not use cannot make the gradient wrong.
    assert float(step_miss(kappa.at[0].set(0.0), off, terms).size) == 0.0


def test_the_worst_miss_keeps_one_that_is_not_a_number():
    first = PatternMiss(jnp.array(1e-3), jnp.array(4), jnp.array(1))
    unknown = PatternMiss(jnp.array(jnp.nan), jnp.array(7), jnp.array(2))
    for a, b in ((first, unknown), (PatternMiss.none(jnp.float64), unknown)):
        worst = a.worst(b)
        assert np.isnan(worst.size) and int(worst.state) == 7
    assert int(first.worst(unknown).steps) == 3
    assert int(first.worst(PatternMiss.none(jnp.float64)).state) == 4


def test_only_the_members_of_a_batch_that_missed_are_reported():
    miss = PatternMiss(jnp.array([0.0, 0.5]), jnp.array([1, 2]), jnp.array([0, 3]))
    with collect_warnings() as raised:
        jax.jit(jax.vmap(lambda m: pattern_miss.report_miss(m, "state {}".format)))(miss)
        jax.effects_barrier()
    (message,) = _pattern_warnings(raised)
    assert "state 2, in 3 backward steps" in message


def test_a_miss_of_the_time_is_named(simple_model):
    """The backward pass carries the time after the plant's states."""
    plant, where = _tiny_plant(simple_model, "storage")
    n = plant.initial_state().size
    assert colored._state_label(plant, n) == "the time"
    assert colored._state_label(plant, plant._state_layout[where][0]) == f"{where}.A"
