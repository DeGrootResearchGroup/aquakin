"""A reverse-mode gradient whose sparsity pattern misses an entry (#2108): the
backward pass notices at the step where the entry matters, does that step again
with the dense Jacobian, and warns once.

The pattern is made to miss what a pump carries once it starts, as it did before
the couplings came from the plant's wiring (#2050).
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aquakin import IntegratorConfig
from aquakin.integrate import pattern_miss
from aquakin.integrate.pattern_miss import PatternMiss, repaired, step_miss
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
    assert "effect of t3.A" in message and "please report" in message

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
    assert "effect of late.B" in message
    np.testing.assert_allclose(gradient, _gradient(plant(), "late", DENSE)(params), rtol=1e-9)


class _TraceUptake(CSTRUnit):
    """A tank where B takes A up from day 30, which its declared pattern does not
    have. The term is as small as A is."""

    def rhs(self, t, state, inputs, params, signals=None):
        change = super().rhs(t, state, inputs, params, signals)
        a, b = (self.model.species_index[s] for s in "AB")
        return change.at[a].add(-0.5 * jnp.clip(t - START, 0.0, 1.0) * state[a] * state[b])


@pytest.mark.parametrize(
    "a, b",
    [(1.0, 1.0), (1e-8, 1.0), (1e-9, 1.0), (1e-12, 1.0), (100.0, 0.0), (100.0, 1e-30), (1e-12, 0.0), (1e-10, 1e-14)],
)
def test_a_missed_entry_is_seen_whatever_the_size_of_the_states(simple_model, a, b):
    """A trace compound beside a large one, and a state at or near zero, whose
    influence is not zero: the derivative with respect to the initial B."""

    def gradient(integrator):
        plant = Plant("trace", time_unit="s")
        plant.add_unit(_TraceUptake("late", simple_model, volume=200.0, input_port_names=["in"],
                                    conditions=simple_model.condition_defaults()))
        plant.add_influent("feed", InfluentSeries.constant(simple_model, {"A": a, "B": b}, Q=20.0), to="late.in")
        start = plant.initial_state().at[:2].set(jnp.array([a, b]))
        k = next(i for i, n in enumerate(plant.parameter_names()) if n.endswith("k"))
        params = plant.default_parameters().at[k].set(0.0)
        times = jnp.array([START + 1.0])

        def end(y0):
            sol = plant.solve((0.0, START + 1.0), times, params=params, y0=y0, rtol=1e-6, integrator=integrator)
            return sol.state[-1, 0] / a

        return np.asarray(jax.grad(end)(start))

    with collect_warnings() as raised:
        ours = gradient(COLOURED)
    dense = gradient(DENSE)
    assert abs(dense[1]) > 1e-3
    np.testing.assert_allclose(ours, dense, rtol=1e-6)
    assert len(_pattern_warnings(raised)) == 1


def _miss(J, kappa, *, lacks=(), noise=0.0):
    """The miss of a step of one stage of ``f(y) = J y``, whose patterned Jacobian
    lacks some entries and whose exact product has some round-off."""
    J, kappa = jnp.asarray(J), jnp.asarray(kappa)
    seen = J.at[tuple(zip(*lacks, strict=True))].set(0.0) if lacks else J
    exact = J.T @ kappa + noise
    y = jnp.ones(3)
    return step_miss(*(a[None] for a in (y, J @ y, seen, kappa, exact)))


def test_a_miss_is_measured_by_each_states_own_terms():
    """However small the state's share is beside the others', and only where the
    stage's cotangent uses the row."""
    J = np.diag([-1.0, -2.0, -3.0])
    J[0, 2] = 1e-8
    assert float(_miss(J, [1.0, 1e3, 0.0]).size) < 1e-15
    miss = _miss(J, [1.0, 1e3, 0.0], lacks=[(0, 2)])
    assert float(miss.size) > 0.5 and int(miss.state) == 2
    assert float(_miss(J, [0.0, 1e3, 0.0], lacks=[(0, 2)]).size) < 1e-15


def test_round_off_in_a_product_that_is_zero_is_not_a_miss():
    """Nor does it hide one beside it."""
    J = np.diag([-1.0, -2.0, 0.0])
    noise = jnp.array([0.0, 0.0, 1e-14])
    assert float(_miss(J, [1.0, 1.0, 0.0], noise=noise).size) < 1e-15
    J[0, 1] = 1e-6
    miss = _miss(J, [1.0, 0.0, 0.0], noise=noise, lacks=[(0, 1)])
    assert float(miss.size) > 1e-3 and int(miss.state) == 1


def test_large_cotangents_that_cancel_do_not_hide_a_miss():
    """An output that weighs a sum the reaction conserves far above the state that
    lacks the entry: the parameters' share is what is left when the sum cancels."""
    J = np.array([[-0.1, 0.0, 0.0], [0.1, 0.0, 0.0], [1.0, 0.0, -1.0]])
    miss = _miss(J, [1e8, 1e8, 1.0], lacks=[(2, 0)])
    assert float(miss.size) > pattern_miss.PATTERN_MISMATCH and int(miss.state) == 0


def test_two_equal_and_opposite_missed_entries_do_not_cancel():
    J = np.diag([-1.0, 0.0, 0.0])
    J[0, 1], J[0, 2] = 1.0, -1.0
    assert float(_miss(J, [1.0, 0.0, 0.0], lacks=[(0, 1), (0, 2)]).size) > 1e-3


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_a_loss_that_is_not_finite_does_not_blame_the_pattern(simple_model, bad):
    """A fit's trial point can give one; alone, and as one member of a batch."""
    plant, where = _tiny_plant(simple_model, "recycle")
    y0, entry = plant.initial_state(), plant._state_layout[where][0]
    params, times = plant.default_parameters(), jnp.array([START + 1.0])
    seeds = jnp.array([1.0, bad])

    def loss(integrator, weight):
        sol = plant.solve((0.0, START + 1.0), times, params=params, y0=y0 * weight, rtol=1e-6, integrator=integrator)
        return sol.state[-1, entry]

    def gradient(integrator):
        return np.asarray(jax.vmap(lambda seed: jax.vjp(partial(loss, integrator), 1.0)[1](seed)[0])(seeds))

    with collect_warnings() as raised:
        ours = gradient(COLOURED)
        jax.effects_barrier()
    assert not _pattern_warnings(raised)
    assert not np.isfinite(ours[1])
    np.testing.assert_allclose(ours[0], gradient(DENSE)[0], rtol=1e-9)


@pytest.mark.parametrize("redone, blamed", [(1.0, 1), (np.nan, 0)])
def test_the_pattern_is_at_fault_only_where_the_dense_step_is_finite(redone, blamed):
    lost = PatternMiss(jnp.array(jnp.nan), jnp.array(2), jnp.array(0))
    swept = (jnp.array([jnp.nan]), jnp.zeros(1), lost)
    lam, _, miss = repaired(jnp.ones(1), swept, lambda: (jnp.array([redone]), jnp.zeros(1)))
    np.testing.assert_array_equal(lam, [redone])
    assert int(miss.steps) == blamed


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
    assert "effect of state 2" in message


def test_a_miss_of_the_time_is_named(simple_model):
    """The backward pass carries the time after the plant's states."""
    plant, where = _tiny_plant(simple_model, "storage")
    n = plant.initial_state().size
    assert colored._state_label(plant, n) == "the time"
    assert colored._state_label(plant, plant._state_layout[where][0]) == f"{where}.A"


@pytest.mark.parametrize("missed", [False, True])
def test_a_gradient_can_be_differentiated(simple_model, request, missed):
    """With and without a step that is done again."""
    if missed:
        request.getfixturevalue("blinded")

    def second(integrator):
        plant, where = _tiny_plant(simple_model, "storage")
        params = plant.default_parameters()
        k = plant.parameter_index("simple_decay.A_to_B.k")
        first = _gradient(plant, where, integrator, lambda f: lambda p: f(p)[k])
        return np.asarray(jax.grad(first)(params))

    dense = second(DENSE)
    assert np.abs(dense).max() > 0
    np.testing.assert_allclose(second(COLOURED), dense, rtol=1e-7)
