"""Unit tests for CFDReactor: shape validation, error semantics, return types."""

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.integrate._cache import reactor_settings_key
from aquakin.integrate._solver import StepBudgetError


@pytest.fixture(scope="module")
def reactor(simple_model):
    """One reactor shared by the module, so its per-cell-count compiled step is
    built once. Tests that inspect ``_jit_cache`` or need the step's first
    (compiling) call use :func:`fresh_reactor`."""
    return aquakin.CFDReactor(simple_model)


@pytest.fixture
def fresh_reactor(simple_model):
    """A reactor with an empty ``_jit_cache``, for the tests that count its
    entries and for a step whose own call compiles it."""
    return aquakin.CFDReactor(simple_model)


@pytest.fixture
def simple_state(simple_model):
    """Minimal valid call shape for the simple A -> B model."""
    n_cells = 4
    C = np.zeros((n_cells, simple_model.n_species))
    C[:, simple_model.species_index["A"]] = 1.0
    conds = {"T": np.full(n_cells, 293.15)}
    return C, conds


def test_step_returns_numpy(reactor, simple_state):
    C, conds = simple_state
    out = reactor.step(C, conds, dt=1.0)
    assert isinstance(out, np.ndarray)
    assert out.dtype == np.float64
    assert out.shape == C.shape


def test_step_preserves_mass(reactor, simple_state):
    """For A -> B the total A+B per cell is conserved."""
    C, conds = simple_state
    total_in = C.sum(axis=1)
    out = reactor.step(C, conds, dt=5.0)
    total_out = out.sum(axis=1)
    assert np.allclose(total_out, total_in, rtol=1e-8, atol=1e-10)


def test_step_default_params_uses_model_defaults(reactor, simple_state):
    C, conds = simple_state
    out_default = reactor.step(C, conds, dt=1.0)
    out_explicit = reactor.step(
        C, conds, dt=1.0, params=np.asarray(reactor.model.default_parameters())
    )
    assert np.allclose(out_default, out_explicit)


def test_step_rejects_wrong_C_shape(reactor):
    bad = np.zeros((3, 5))  # 5 species columns; model has 2
    with pytest.raises(ValueError, match="C has 5 species columns but model has 2"):
        reactor.step(bad, {"T": np.full(3, 293.15)}, dt=1.0)


def test_step_rejects_1d_C(reactor):
    with pytest.raises(ValueError, match="C must be 2-D"):
        reactor.step(np.zeros(2), {"T": np.full(2, 293.15)}, dt=1.0)


def test_step_rejects_missing_condition(reactor):
    C = np.zeros((3, 2))
    with pytest.raises(ValueError, match=r"missing required field\(s\): \['T'\]"):
        reactor.step(C, {}, dt=1.0)


def test_step_rejects_wrong_condition_shape(reactor, simple_state):
    C, _ = simple_state
    bad_conds = {"T": np.full(C.shape[0] + 1, 293.15)}  # wrong cell count
    with pytest.raises(ValueError, match=r"conditions\['T'\] has shape \(5,\), expected \(4,\)"):
        reactor.step(C, bad_conds, dt=1.0)


def test_step_rejects_non_positive_dt(reactor, simple_state):
    C, conds = simple_state
    with pytest.raises(ValueError, match="dt must be positive"):
        reactor.step(C, conds, dt=0.0)
    with pytest.raises(ValueError, match="dt must be positive"):
        reactor.step(C, conds, dt=-1.0)


def test_step_rejects_wrong_params_shape(reactor, simple_state):
    C, conds = simple_state
    with pytest.raises(ValueError, match=r"params has shape \(99,\), expected \(1,\)"):
        reactor.step(C, conds, dt=1.0, params=np.zeros(99))


def test_step_rejects_zero_cells(reactor):
    C = np.zeros((0, 2))
    conds = {"T": np.zeros(0)}
    with pytest.raises(ValueError, match="C must have at least 1 row"):
        reactor.step(C, conds, dt=1.0)


def test_step_jit_cache_hit(fresh_reactor, simple_state):
    C, conds = simple_state
    assert fresh_reactor._jit_cache == {}
    fresh_reactor.step(C, conds, dt=1.0)
    assert len(fresh_reactor._jit_cache) == 1
    # Same n_cells — cache should be reused, not regrown.
    for _ in range(3):
        fresh_reactor.step(C, conds, dt=2.0)
    assert len(fresh_reactor._jit_cache) == 1


def test_step_jit_cache_keyed_on_n_cells(fresh_reactor, simple_model):
    """Different cell counts get separate cache entries (the cell count leads
    the key, the solver settings follow)."""
    C2 = np.zeros((2, simple_model.n_species))
    C2[:, simple_model.species_index["A"]] = 1.0
    C5 = np.zeros((5, simple_model.n_species))
    C5[:, simple_model.species_index["A"]] = 1.0
    fresh_reactor.step(C2, {"T": np.full(2, 293.15)}, dt=1.0)
    fresh_reactor.step(C5, {"T": np.full(5, 293.15)}, dt=1.0)
    assert {key[0] for key in fresh_reactor._jit_cache} == {2, 5}


def test_step_raises_on_pathological_inputs(reactor, fresh_reactor, simple_state):
    """A solver failure raises the one documented error, cold or warm.

    NaN parameters stall Diffrax's adaptive controller until it exhausts
    ``max_steps``. ``step`` re-raises that as the ``StepBudgetError`` (a
    ``RuntimeError``) naming the step budget both on a cold reactor (the failing call compiles the step) and
    on a warm one (the step was compiled by an earlier successful call). The two
    once surfaced as different types: ``JaxRuntimeError`` cold, ``ValueError``
    warm.
    """
    C, conds = simple_state
    bad = np.asarray([np.nan])
    msg = r"CFD reactor step hit its integrator step budget \(max_steps=\d+\)"
    reactor.step(C, conds, dt=1.0)  # warm: the compiled step already exists
    for r in (fresh_reactor, reactor):
        with pytest.raises(RuntimeError, match=msg) as info:
            r.step(C, conds, dt=1.0, params=bad)
        assert type(info.value) is StepBudgetError


def test_invalid_on_nan_rejected(simple_model):
    with pytest.raises(ValueError, match="on_nan must be 'raise' or 'ignore'"):
        aquakin.CFDReactor(simple_model, on_nan="explode")


def _inject_nonfinite_inner(reactor, n_cells, bad_row):
    """Pre-populate the jit cache with a stub that returns a non-finite cell
    (beside a successful solve result, as the compiled step returns its
    per-cell results), isolating step()'s post-solve finiteness/mask handling
    from the solver."""
    import diffrax

    def fake(C, cond, dt, params, *_floor):
        return C.at[bad_row, 0].set(jnp.nan), diffrax.RESULTS.successful

    reactor._jit_cache[(n_cells, reactor_settings_key(reactor))] = fake


def test_step_ignore_returns_nonfinite_without_raising(simple_model, simple_state):
    """on_nan='ignore' passes non-finite cells through with no signal."""
    C, conds = simple_state
    reactor = aquakin.CFDReactor(simple_model, on_nan="ignore")
    _inject_nonfinite_inner(reactor, C.shape[0], bad_row=1)
    out = reactor.step(C, conds, dt=1.0)
    assert isinstance(out, np.ndarray)
    assert not np.all(np.isfinite(out[1]))                    # the corrupted cell
    assert np.all(np.isfinite(np.delete(out, 1, axis=0)))     # the rest is finite


def test_step_return_mask_flags_nonfinite_under_ignore(simple_model, simple_state):
    """return_mask lets the caller detect dropped cells even under 'ignore'."""
    C, conds = simple_state
    reactor = aquakin.CFDReactor(simple_model, on_nan="ignore")
    _inject_nonfinite_inner(reactor, C.shape[0], bad_row=2)
    out, mask = reactor.step(C, conds, dt=1.0, return_mask=True)
    assert mask.shape == (C.shape[0],)
    assert not mask[2]
    assert mask.sum() == C.shape[0] - 1


def test_step_return_mask_all_true_on_clean(reactor, simple_state):
    """A clean step with return_mask=True returns an all-True mask."""
    C, conds = simple_state
    out, mask = reactor.step(C, conds, dt=1.0, return_mask=True)
    assert out.shape == C.shape
    assert mask.shape == (C.shape[0],)
    assert mask.all()


def test_step_raise_detects_injected_nonfinite(simple_model, simple_state):
    """on_nan='raise' (default) surfaces a non-finite result as RuntimeError."""
    C, conds = simple_state
    reactor = aquakin.CFDReactor(simple_model)   # on_nan='raise'
    _inject_nonfinite_inner(reactor, C.shape[0], bad_row=0)
    with pytest.raises(RuntimeError, match="non-finite"):
        reactor.step(C, conds, dt=1.0)


def test_species_field_order_matches_model(reactor):
    assert reactor.species_field_order == reactor.model.species


def test_condition_field_names_matches_model(reactor):
    assert reactor.condition_field_names == reactor.model.conditions_required


def test_ignore_reports_a_non_finite_cell_in_the_mask(simple_model):
    """Under ``on_nan="ignore"`` a NaN cell comes back NaN and ``False`` in the
    mask, and the others are solved: ``A = e^{-k dt}``. It used to spend the
    whole step budget and fail the step for every cell."""
    reactor = aquakin.CFDReactor(simple_model, on_nan="ignore")
    C = np.tile([1.0, 0.0], (3, 1))
    C[1, 0] = np.nan
    C_new, mask = reactor.step(C, {"T": np.full(3, 293.15)}, 1.0, return_mask=True)
    np.testing.assert_array_equal(mask, [True, False, True])
    assert np.all(np.isnan(C_new[1]))
    np.testing.assert_allclose(C_new[[0, 2], 0], np.exp(-0.1), rtol=1e-5)



def test_ignore_reports_a_cell_whose_condition_is_nan_in_the_mask(temperature_decay_model):
    """A cell with a finite state but a NaN condition its rate reads comes back NaN
    and ``False`` in the mask under ``on_nan="ignore"``, and the others are solved:
    ``A = exp(-k T / 293.15 dt)``. It used to spend the step budget and raise
    ``StepBudgetError`` for the whole step."""
    reactor = aquakin.CFDReactor(temperature_decay_model, on_nan="ignore")
    C = np.tile([1.0, 0.0], (3, 1))
    T = np.array([293.15, np.nan, 2 * 293.15])
    C_new, mask = reactor.step(C, {"T": T}, 1.0, return_mask=True)
    np.testing.assert_array_equal(mask, [True, False, True])
    assert np.all(np.isnan(C_new[1]))
    np.testing.assert_allclose(C_new[[0, 2], 0], np.exp([-0.1, -0.2]), rtol=1e-5)


def test_ignore_with_no_solvable_cell_returns_every_cell_as_nan(temperature_decay_model):
    """When no cell can start a solve, every cell comes back NaN and ``False``,
    with and without the mask, rather than the step raising."""
    reactor = aquakin.CFDReactor(temperature_decay_model, on_nan="ignore")
    C = np.tile([1.0, 0.0], (2, 1))
    conds = {"T": np.full(2, np.nan)}
    C_new, mask = reactor.step(C, conds, 1.0, return_mask=True)
    np.testing.assert_array_equal(mask, [False, False])
    assert np.all(np.isnan(C_new))
    assert np.all(np.isnan(reactor.step(C, conds, 1.0)))


@pytest.mark.parametrize("scale", [1e-2, 1e-5])
def test_default_atol_follows_a_field_below_the_reference(reference_one_model, scale):
    """A field ``scale`` times below the model's reference concentrations
    decays to the accuracy ``rtol`` gives at the reference (issue #1472): the
    default absolute floor is lowered with the field's largest entry. With the
    floor fixed at ``rtol`` times the reference, the error at t = 50 was 6.9e-3
    at 1e-2 and 0.47 at 1e-5."""
    reactor = aquakin.CFDReactor(reference_one_model)
    n_cells = 3
    C = np.zeros((n_cells, 2))
    C[:, 0] = scale * np.array([1.0, 0.5, 0.25])
    conds = {"T": np.full(n_cells, 293.15)}
    k = float(reference_one_model.default_parameters()[0])
    out = reactor.step(C, conds, dt=50.0)
    # rtol=1e-6 over a 50 s decay; 2e-4 is the batch reactor's bound on the
    # same decay, which leaves a factor of five over its measured error.
    np.testing.assert_allclose(out[:, 0], C[:, 0] * np.exp(-k * 50.0), rtol=2e-4, atol=0)


def test_an_rtol_set_after_a_step_is_used_by_the_next_step(simple_model, simple_state):
    """Setting ``reactor.rtol`` after a step changes the next one (issue
    #1638): it equals, bit for bit, the step of a reactor built at that
    ``rtol``, which holds the decay to ``exp(-k dt)`` within a decade of it.
    The step compiled at the first ``rtol`` (1e-2) used to be reused, and the
    error stayed at 2.4e-4."""
    C, conds = simple_state
    loose = aquakin.SolverSettings(rtol=1e-2)
    reactor = aquakin.CFDReactor(simple_model, settings=loose)
    reactor.step(C, conds, dt=10.0)
    reactor.rtol = 1e-10
    later = reactor.step(C, conds, dt=10.0)
    tight = aquakin.SolverSettings(rtol=1e-10)
    built = aquakin.CFDReactor(simple_model, settings=tight).step(C, conds, dt=10.0)
    np.testing.assert_array_equal(later, built)
    k = float(simple_model.default_parameters()[0])
    np.testing.assert_allclose(later[:, 0], np.exp(-k * 10.0), rtol=1e-9, atol=0)
