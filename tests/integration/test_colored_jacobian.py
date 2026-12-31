"""Colored-AD Jacobian materialization for the implicit-stage solve.

The plant Jacobian is sparse (dense per-unit kinetic blocks + sparse inter-unit
coupling), so the per-step implicit operator can be formed by column compression
-- ``C`` colored Jacobian-vector products instead of ``n`` -- giving a matrix
identical to the dense one when the sparsity pattern is a superset of the real
nonzeros. These tests pin (1) the coloring/reconstruction math, (2) that the
positive-state probe yields a superset pattern, (3) that the colored solve
reproduces the default trajectory and gradient to tolerance with no step
explosion, and (4) that the setup guard catches a bad pattern and every forward
solve falls back -- ``forward_fast`` to diffrax, the colored solve and the
staggered sensitivity corrector to the dense Jacobian -- as a first solve under
tracing does.
"""

import itertools

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.integrate import colored_jacobian as cj
from aquakin.integrate.colored_jacobian import (
    build_colored_root_finder,
    colored_jacobian_max_error,
    greedy_color,
    jacobian_sparsity_pattern,
)
from aquakin.plant import colored as plant_colored
from tests.helpers import reject_colored_pattern

# --------------------------------------------------------------------------
# Synthetic sparse RHS (fast, no plant) -- the coloring/reconstruction math.
# --------------------------------------------------------------------------

def _synthetic_rhs(n=12, seed=0):
    """A nonlinear RHS whose Jacobian has a known block-sparse pattern."""
    rng = np.random.default_rng(seed)
    A = np.zeros((n, n))
    for b in range(0, n - n % 4, 4):
        A[b:b + 4, b:b + 4] = rng.standard_normal((4, 4))   # dense 4-blocks
    A[0, n - 4] = 1.3
    A[n - 3, 2] = -0.7                                       # off-diagonal links
    Aj = jnp.asarray(A)

    def rhs(y):
        return jnp.tanh(Aj @ y) + 0.1 * y                   # Jacobian sparsity == A | I

    truth = (np.abs(A) > 0) | np.eye(n, dtype=bool)
    return rhs, truth


def test_greedy_color_is_structurally_orthogonal():
    _, truth = _synthetic_rhs()
    color = greedy_color(truth)
    for c in range(color.max() + 1):
        cols = np.where(color == c)[0]
        # no row may carry two columns of the same color
        assert np.all(truth[:, cols].sum(axis=1) <= 1)


def test_pattern_is_superset_of_truth():
    rhs, truth = _synthetic_rhs()
    P = jacobian_sparsity_pattern(rhs, jnp.ones(truth.shape[0]), n_probe=16, seed=1)
    assert np.all(P[truth])                       # superset: covers every true nonzero


def test_pattern_captures_small_natural_scale_column():
    """A component at a tiny natural scale with a steep near-zero Jacobian column
    (an inhibition knee, like the ADM1 dissolved hydrogen) must be captured even
    when a large-scale block sets the Jacobian magnitude. The historical
    ``|y0|+1`` floor lifts such a component into its saturated, flat regime, where
    its column slope collapses below the relative threshold set by the large
    block and is missed; the own-scale / y0 probes keep it in its physical
    regime. Regression for the colored-Jacobian fall-back on the soluble-holdup
    BSM2 plant, whose settled hydrogen column was being dropped."""
    K = 1.0e-8
    BIG = 1.0e6   # a stiff large-scale block, as biomass/settling are in the plant
    def rhs(y):
        a, b, u, v = y
        inh = 1.0 / (1.0 + u / K)              # steep at u~K, flat (slope->0) at u>>K
        return jnp.array([inh * a,             # column (a <- u): steep only near u~K
                          -2.0 * b,
                          -1.0 * u + 1.0,
                          -BIG * v + BIG * b])  # large block -> big max|J| at probes
    y0 = jnp.array([1.0, 1.0, K, 1.0])         # u sits at its inhibition knee
    P = jacobian_sparsity_pattern(rhs, y0, n_probe=8, seed=0)
    assert P[0, 2], "steep small-natural-scale column missed under a large Jacobian scale"
    rf, _ = build_colored_root_finder(rhs, y0, rtol=1e-3, atol=1e-3, n_probe=8)
    jscale = float(jnp.max(jnp.abs(jax.jacfwd(rhs)(y0)))) + 1e-300
    assert colored_jacobian_max_error(rhs, y0, rf) < 1e-8 * jscale


def _two_scale_rhs():
    """Row 0 is a large-scale block; row 1 is small-scale throughout and couples
    to column 0; row 2 holds only a round-off-sized link to column 0."""
    BIG = 1.0e6

    def rhs(y):
        a, b, c = y
        return jnp.array([-BIG * a, 1e-6 * a - 1e-6 * b, 1e-30 * a - 1e-30 * c])

    return rhs


def test_pattern_threshold_is_relative_to_each_row():
    """A coupling that is large within its own row but tiny beside the largest
    entry of the whole Jacobian must be kept -- a plant's settler-to-digester
    transport entries sit ~1e-11 below its digester kinetics. A threshold scaled
    to the whole matrix drops it, and the colored Jacobian then loses it."""
    P = jacobian_sparsity_pattern(_two_scale_rhs(), jnp.ones(3), n_probe=4, seed=0)
    assert P[1, 0], "small-row coupling dropped by a whole-matrix threshold"


def test_pattern_coverage_misses_counts_entries_outside_the_pattern():
    """The coverage check counts a dense entry the pattern lacks, scored against
    its own row, and ignores an entry at round-off scale against the matrix."""
    rhs = _two_scale_rhs()
    states = [jnp.ones(3), 2.0 * jnp.ones(3)]
    full = np.ones((3, 3), dtype=bool)
    assert cj.pattern_coverage_misses(rhs, states, full) == (0, 0.0)

    lacks = full.copy()
    lacks[1, 0] = False                                  # the real small-row link
    count, worst = cj.pattern_coverage_misses(rhs, states, lacks)
    assert count == 2                                    # once per state
    assert worst == pytest.approx(1.0)                   # as large as its row

    noise = full.copy()
    noise[2, 0] = False                                  # only a 1e-30 link
    assert cj.pattern_coverage_misses(rhs, states, noise) == (0, 0.0)


def test_colored_reconstruction_is_exact_synthetic():
    rhs, _ = _synthetic_rhs(n=12)
    rf, n_colors = build_colored_root_finder(
        rhs, jnp.ones(12), rtol=1e-3, atol=1e-3, n_probe=16)
    assert n_colors <= 5                          # ~ widest dense block
    rng = np.random.default_rng(3)
    for _ in range(6):
        y = jnp.asarray(rng.standard_normal(12))
        assert colored_jacobian_max_error(rhs, y, rf) < 1e-10


def test_materialize_colored_jacobian_equals_jacfwd_on_support():
    """The shared materializer (used by the per-step solve, the setup guard and
    the adjoint/steady builders) reconstructs ``jax.jacfwd`` exactly on the
    pattern's support."""
    rhs, _ = _synthetic_rhs(n=12)
    rf, _ = build_colored_root_finder(
        rhs, jnp.ones(12), rtol=1e-3, atol=1e-3, n_probe=16)
    rng = np.random.default_rng(5)
    for _ in range(5):
        y = jnp.asarray(rng.standard_normal(12))
        Jc = cj.materialize_colored_jacobian(rf, rhs, y)
        Jd = jax.jacfwd(rhs)(y)
        # Equal where the pattern is present; the pattern is a superset of the
        # true nonzeros, so this is the whole Jacobian here.
        assert float(jnp.max(jnp.abs(Jc - Jd))) < 1e-10


def test_state_jacobian_dense_and_colored():
    """``state_jacobian`` -- the per-step Jacobian of the lean forward
    integrators -- is the dense Jacobian without a root finder and the colored
    one with it, of ``rhs(t, y, args)`` with ``t`` and ``args`` threaded through.
    Both match a central finite difference on a superset pattern, and the colored
    one is masked by its root finder's pattern."""
    rhs_y, truth = _synthetic_rhs(n=12)
    n = truth.shape[0]

    def rhs(t, y, scale):
        return scale * rhs_y(y) + t * y

    t, scale = 0.5, 2.0
    y = jnp.asarray(np.random.default_rng(7).standard_normal(n))
    step = 1e-6
    fd = np.stack(
        [(rhs(t, y + step * e, scale) - rhs(t, y - step * e, scale)) / (2 * step)
         for e in np.eye(n)],
        axis=1,
    )

    dense = cj.state_jacobian(rhs)(t, y, scale)
    np.testing.assert_allclose(dense, fd, atol=1e-8)

    rf, _ = build_colored_root_finder(rhs_y, jnp.ones(n), rtol=1e-3, atol=1e-3, n_probe=16)
    colored = cj.state_jacobian(rhs, rf)(t, y, scale)
    np.testing.assert_allclose(colored, fd, atol=1e-8)

    # A root finder whose pattern is the diagonal alone: the colored Jacobian
    # keeps nothing off it, where the dense one has the real couplings.
    off = ~np.eye(n, dtype=bool)
    assert np.count_nonzero(np.asarray(dense)[off]) == np.count_nonzero(truth[off])
    diagonal, _ = build_colored_root_finder(
        rhs_y, jnp.ones(n), rtol=1e-3, atol=1e-3, probe_pattern=np.eye(n, dtype=bool))
    masked = np.asarray(cj.state_jacobian(rhs, diagonal)(t, y, scale))
    assert np.all(masked[off] == 0.0)


def test_colored_jacobian_guard_passes_and_warns():
    """``colored_jacobian_guard`` returns True for a superset pattern and, for a
    pattern with a nonzero removed, warns ('falling back to dense') and returns
    False -- the single guard the three plant builders share."""
    rhs, truth = _synthetic_rhs(n=12)
    y0 = jnp.ones(12)
    rf, _ = build_colored_root_finder(rhs, y0, rtol=1e-3, atol=1e-3, n_probe=16)
    assert cj.colored_jacobian_guard(rhs, y0, rf, context="test") is True

    # Drop a genuine off-diagonal coupling from the pattern -> the colored matrix
    # no longer matches the dense one, so the guard must warn and return False.
    import equinox as eqx
    bad_pattern = np.array(rf.pattern)    # writable copy (jax array is read-only)
    bad_pattern[0, 12 - 4] = 0.0          # the A[0, n-4] = 1.3 link
    rf_bad = eqx.tree_at(lambda r: r.pattern, rf,
                         jnp.asarray(bad_pattern, dtype=rf.pattern.dtype))
    with pytest.warns(RuntimeWarning, match="falling back to dense"):
        ok = cj.colored_jacobian_guard(rhs, y0, rf_bad, context="test")
    assert ok is False


# --------------------------------------------------------------------------
# Plant integration (BSM1) -- correctness of the wired solve.
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def bsm1():
    """A constant-influent BSM1 plant + warm start (built fresh per call via the
    factory so each test gets an independent instance/cache)."""
    from aquakin.plant.bsm import bsm1_warm_start, build_bsm1
    from aquakin.plant.bsm.bsm1 import BSM1_Q_AVG
    from aquakin.plant.influent import InfluentSeries

    def make(use_takacs=True):
        asm1 = aquakin.load_model("asm1")
        p = build_bsm1(model=asm1, use_takacs=use_takacs)
        C0 = asm1.concentrations({
            "SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17,
            "SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0})
        inf = InfluentSeries(t=jnp.array([0.0, 100.0]),
                             Q=jnp.full((2,), BSM1_Q_AVG),
                             C=jnp.tile(C0, (2, 1)), model=asm1)
        p.add_influent("feed", inf, to="inlet_mix.fresh")
        y0 = bsm1_warm_start(p)
        return p, y0

    return make


def _rhs_at(plant, y0, params):
    """The plant RHS as y -> dy/dt at t=0 with the cached recycle map (the exact
    function the solver's chord Jacobian linearises)."""
    plant._build_state_layout()
    plant._build_parameter_layout()
    t0 = jnp.asarray(0.0)
    plant._recycle._check_recycle_map_constant(t0, y0, params)
    states0 = plant._split_state(y0)
    rmap = plant._recycle._maybe_recycle_map(t0, states0, params)
    return lambda y: plant._rhs(t0, y, params, recycle_map=rmap)


@pytest.mark.slow
def test_plant_pattern_superset_over_trajectory(bsm1):
    """The positive-probe pattern covers the J nonzeros at states the solve
    actually visits (not just the probe states). On the ideal clarifier: the
    probe alone does not cover the layered settler's regime-switching couplings,
    which is what the structural pattern is for (the next test)."""
    plant, y0 = bsm1(use_takacs=False)
    params = plant.default_parameters()
    rhs = _rhs_at(plant, y0, params)
    P = jacobian_sparsity_pattern(rhs, y0, n_probe=24)
    # gather real trajectory states and check each state's J nonzeros are covered
    sol = plant.solve(t_span=(0.0, 6.0), t_eval=jnp.linspace(0.0, 6.0, 60),
                      params=params, y0=y0, rtol=1e-5, atol=1e-3,
                      integrator=aquakin.IntegratorConfig(max_steps=2_000_000))
    fj = jax.jit(jax.jacfwd(rhs))
    for row in np.asarray(sol.state):
        J = np.asarray(fj(jnp.maximum(jnp.asarray(row), 0.0)))
        true = np.abs(J) > 1e-9 * (np.abs(J).max() + 1e-300)
        assert np.all(P[true]), "trajectory J has a nonzero outside the pattern"


@pytest.mark.slow
def test_forward_pattern_covers_the_takacs_trajectory(bsm1):
    """The pattern the coloured forward solve uses (probe unioned with the
    structural pattern) covers every dense-Jacobian entry, scored against its
    own row, at the states the Takács BSM1 visits from its warm start. The
    settler's feed coupling through the non-settleable floor switches on in the
    clarification layers only along the trajectory, so a pattern derived at one
    settler profile missed it."""
    plant, y0 = bsm1()
    params = plant.default_parameters()
    sol = plant.solve(t_span=(0.0, 8.0), t_eval=jnp.linspace(0.0, 8.0, 41),
                      params=params, y0=y0, rtol=1e-5, atol=1e-3,
                      integrator=aquakin.IntegratorConfig(max_steps=2_000_000))
    rf = plant._colored.forward_root_finder(0.0, y0, params, 1e-5, 1e-3)
    assert rf is not None                                   # guard passed
    rhs = _rhs_at(plant, y0, params)
    count, worst = cj.pattern_coverage_misses(
        rhs, list(np.asarray(sol.state)), rf.pattern, row_rtol=1e-9, abs_floor=0.0)
    assert count == 0, f"{count} trajectory entries missed ({worst:.1e} of its row)"


@pytest.mark.slow
def test_plant_colored_matches_dense_jacobian(bsm1):
    plant, y0 = bsm1()
    params = plant.default_parameters()
    rhs = _rhs_at(plant, y0, params)
    rf, _ = build_colored_root_finder(rhs, y0, rtol=1e-4, atol=1e-3)
    rng = np.random.default_rng(0)
    base = np.abs(np.asarray(y0)) + 1.0
    for _ in range(6):
        y = jnp.asarray(base * np.exp(rng.normal(0.0, 1.0, y0.shape[0])))
        Jscale = float(jnp.max(jnp.abs(jax.jacfwd(rhs)(y)))) + 1e-300
        assert colored_jacobian_max_error(rhs, y, rf) < 1e-8 * Jscale


@pytest.mark.slow
def test_plant_colored_solve_matches_default(bsm1):
    # Colouring changes only how the step Jacobian is formed (the same order,
    # the same Newton tolerances), so on the Takács plant the coloured and dense
    # solves agree far inside the bound.
    plant, y0 = bsm1()
    params = plant.default_parameters()
    te = jnp.linspace(0.0, 8.0, 41)
    kw = dict(t_span=(0.0, 8.0), t_eval=te, params=params, y0=y0,
              rtol=1e-5, atol=1e-3)
    s_def = plant.solve(
        **kw, integrator=aquakin.IntegratorConfig(max_steps=2_000_000))
    s_col = plant.solve(
        **kw, integrator=aquakin.IntegratorConfig(
            max_steps=2_000_000, colored_jacobian=True))
    assert plant._colored._root_finder[2] is True          # guard passed
    a, b = np.asarray(s_def.state), np.asarray(s_col.state)
    assert np.all(np.isfinite(b))
    rel = np.max(np.abs(a - b) / (np.abs(a) + 1e-6))
    assert rel < 1e-3


@pytest.mark.slow
def test_plant_colored_gradient_matches_default(bsm1):
    plant, y0 = bsm1()
    base = plant.default_parameters()
    # build the colored RF concretely first (the pattern needs concrete arrays)
    plant.solve(t_span=(0.0, 0.1), t_eval=jnp.array([0.1]), params=base, y0=y0,
                rtol=1e-4, atol=1e-3,
                integrator=aquakin.IntegratorConfig(
                    max_steps=1_000_000, colored_jacobian=True))
    assert plant._colored._root_finder[2] is True

    def loss(scale, colored):
        s = plant.solve(t_span=(0.0, 3.0), t_eval=jnp.array([3.0]),
                        params=base * scale, y0=y0,
                        diff=aquakin.DifferentiationConfig(method="through_solve"),
                        rtol=1e-5, atol=1e-3,
                        integrator=aquakin.IntegratorConfig(
                            max_steps=2_000_000, colored_jacobian=colored))
        return jnp.sum(s.state[-1] ** 2)

    g_def = jax.grad(lambda s: loss(s, False))(1.0)
    g_col = jax.grad(lambda s: loss(s, True))(1.0)
    assert np.isfinite(g_def) and np.isfinite(g_col)
    # This is the FORWARD colored solve: the chord's convergence point depends
    # on the Jacobian it is given, so colored and dense may differ by up to the
    # Newton tolerance; the colored J equals the dense one to round-off.
    assert abs(g_col - g_def) / (abs(g_def) + 1e-12) < 1e-4


def test_colored_rejected_with_events(bsm1):
    # colored_jacobian is rejected with events= (the segmented solve manages its
    # own integrator). It IS supported with gradient="stable_adjoint" (it colors
    # the discrete-adjoint backward Jacobian build) -- covered by
    # test_plant_stable_adjoint.test_stable_adjoint_colored_jacobian_matches_dense.
    plant, y0 = bsm1()
    params = plant.default_parameters()
    ev = [aquakin.Event(at_times=[1.0])]
    with pytest.raises(ValueError, match="colored_jacobian"):
        plant.solve(t_span=(0.0, 2.0), t_eval=jnp.array([2.0]), params=params,
                    y0=y0, events=ev,
                    integrator=aquakin.IntegratorConfig(colored_jacobian=True))


# --------------------------------------------------------------------------
# A one-tank plant (fast) -- the forward solves when the colored path is
# unavailable: a pattern the start-state guard rejects, or a first solve under
# tracing.
# --------------------------------------------------------------------------

_TANK_SOLVE = dict(
    t_span=(0.0, 10.0),
    t_eval=jnp.linspace(0.0, 10.0, 6),
    y0=jnp.array([0.2, 0.0]),
    rtol=1e-8,
    atol=1e-10,
)


def test_forward_fast_falls_back_to_diffrax_on_a_rejected_pattern(cstr_plant, monkeypatch):
    """``forward_fast`` needs the colored Jacobian; when the guard rejects the
    pattern it warns and returns the diffrax solve itself."""
    reject_colored_pattern(monkeypatch)
    params = cstr_plant.default_parameters()
    with pytest.warns(RuntimeWarning, match="falling back to the diffrax forward path"):
        fast = cstr_plant.solve(**_TANK_SOLVE, params=params, forward_fast=True)
    assert cstr_plant._colored._root_finder[2] is False
    diffrax_solve = cstr_plant.solve(**_TANK_SOLVE, params=params)
    np.testing.assert_array_equal(np.asarray(fast.state), np.asarray(diffrax_solve.state))


def test_colored_solve_keeps_the_dense_solver_on_a_rejected_pattern(cstr_plant, monkeypatch):
    """``colored_jacobian=True`` with a rejected pattern solves with the solver
    it was given: the dense solve's trajectory."""
    reject_colored_pattern(monkeypatch)
    params = cstr_plant.default_parameters()
    with pytest.warns(RuntimeWarning, match="falling back to dense"):
        colored = cstr_plant.solve(
            **_TANK_SOLVE, params=params,
            integrator=aquakin.IntegratorConfig(colored_jacobian=True))
    dense = cstr_plant.solve(**_TANK_SOLVE, params=params)
    np.testing.assert_array_equal(np.asarray(colored.state), np.asarray(dense.state))


@pytest.mark.parametrize("order", [3, 5])
def test_a_colored_solve_integrates_with_the_requested_order(cstr_plant, order):
    """Colouring changes only how the step Jacobian is formed, not the ESDIRK
    method: on the tank (linear, two states, so the coloured Jacobian is the
    dense one and the chord converges in one iteration) the coloured and dense
    solves of the same order agree to round-off. A different method at the same
    tolerance differs by far more."""
    params = cstr_plant.default_parameters()

    def solve(colored):
        return np.asarray(cstr_plant.solve(
            **_TANK_SOLVE, params=params,
            integrator=aquakin.IntegratorConfig(order=order, colored_jacobian=colored)).state)

    colored = solve(True)
    assert cstr_plant._colored._root_finder[2] is True
    np.testing.assert_allclose(colored, solve(False), rtol=0.0, atol=1e-13)


def test_a_colored_solver_takes_each_solves_newton_tolerances(cstr_plant):
    """The coloured root finder is built once per plant, at the first solve's
    tolerances; each later solve's chord Newton still stops at that solve's own
    ``NEWTON_TOL_FACTOR`` times ``rtol`` / ``atol``, as the dense one does."""
    from aquakin.integrate._solver import NEWTON_TOL_FACTOR

    params = cstr_plant.default_parameters()
    cstr_plant.solve(**_TANK_SOLVE, params=params,
                     integrator=aquakin.IntegratorConfig(colored_jacobian=True))
    y0 = _TANK_SOLVE["y0"]
    atol = jnp.full(y0.shape, 1e-6)
    solver = cstr_plant._colored.jacobian_solver(None, 0.0, y0, params, 1e-4, atol, order=3)
    assert isinstance(solver.root_finder, cj.ColoredVeryChord)
    assert solver.root_finder.rtol == pytest.approx(NEWTON_TOL_FACTOR * 1e-4)
    np.testing.assert_allclose(solver.root_finder.atol, NEWTON_TOL_FACTOR * atol)


def test_auto_colors_the_forward_solve_from_the_size_gate(make_cstr_plant):
    """Under the default ``colored_jacobian="auto"`` a plant below
    ``_COLORED_MIN_STATES`` solves with the dense Jacobian (no coloured root
    finder is built), and one at the gate solves with the coloured one, to the
    same trajectory. The two-state tank is gated on its instance only."""
    small = make_cstr_plant()
    params = small.default_parameters()
    dense = np.asarray(small.solve(**_TANK_SOLVE, params=params).state)
    assert small.colored_jacobian_decision() == ("dense", 2)
    assert small._colored._root_finder is None

    gated = make_cstr_plant()
    gated._COLORED_MIN_STATES = 2                          # this instance only
    colored = np.asarray(gated.solve(**_TANK_SOLVE, params=params).state)
    assert gated.colored_jacobian_decision() == ("colored", 2)
    assert gated._colored._root_finder[2] is True
    np.testing.assert_allclose(colored, dense, rtol=0.0, atol=1e-13)


def test_staggered_sensitivity_uses_the_dense_jacobian_on_a_rejected_pattern(
    make_cstr_plant, monkeypatch
):
    """The staggered corrector steers its iterations with the colored Jacobian
    when the guard accepts the pattern and with the dense one when it rejects it.
    On this plant the two matrices are equal, so the sensitivities are too; the
    rejected (diagonal) Jacobian would move them by ~1e-10."""

    def sensitivity(plant):
        settings = aquakin.plant.PlantSensitivitySettings(
            rtol=_TANK_SOLVE["rtol"], atol=_TANK_SOLVE["atol"], corrector="staggered")
        window = {k: _TANK_SOLVE[k] for k in ("t_span", "t_eval", "y0")}
        _, _, S = plant.solve_sensitivity(
            plant.default_parameters(), ["simple_decay.A_to_B.k"], settings=settings, **window)
        return np.asarray(S)

    accepted = make_cstr_plant()
    colored = sensitivity(accepted)
    assert accepted._colored._root_finder[2] is True

    reject_colored_pattern(monkeypatch)
    rejected = make_cstr_plant()
    with pytest.warns(RuntimeWarning, match="falling back to dense"):
        dense = sensitivity(rejected)
    assert rejected._colored._root_finder[2] is False
    np.testing.assert_allclose(dense, colored, rtol=0.0, atol=1e-13)


def test_a_first_colored_solve_under_tracing_runs_dense(cstr_plant):
    """The colored pattern is probed from concrete arrays, so a first
    ``colored_jacobian=True`` solve differentiated through the diffrax solve
    leaves it unbuilt and solves dense: the dense solve's gradient."""
    params = cstr_plant.default_parameters()

    def final_A(scale, colored):
        sol = cstr_plant.solve(
            **_TANK_SOLVE, params=params * scale,
            diff=aquakin.DifferentiationConfig(method="through_solve"),
            integrator=aquakin.IntegratorConfig(colored_jacobian=colored))
        return sol.state[-1, 0]

    g_colored = jax.grad(final_A)(1.0, True)
    assert cstr_plant._colored._root_finder is None
    g_dense = jax.grad(final_A)(1.0, False)
    assert float(g_colored) == float(g_dense) != 0.0


# --------------------------------------------------------------------------
# BSM2 (slow) -- the large stiff plant the optimization targets.
# --------------------------------------------------------------------------

@pytest.mark.slow
def test_colored_bsm2_soluble_holdup_no_fallback():
    """The settler soluble-holdup states put the digester at its settled
    operating point, where the dissolved-hydrogen Jacobian column is steep at a
    tiny natural scale. The two-scale probe must capture it so the colored path
    is used rather than falling back to dense. Regression for the reported
    soluble-holdup colored-Jacobian fall-back."""
    from aquakin import HeatBalanceTemperature
    from aquakin.plant.bsm import bsm2_warm_start
    from aquakin.plant.bsm.bsm2 import (
        BSM2_CONSTANT_INFLUENT_T,
        bsm2_asm1_model,
        bsm2_constant_influent,
        bsm2_parameters,
        build_bsm2,
    )

    asm1 = bsm2_asm1_model()
    adm1 = aquakin.load_model("adm1")
    params = bsm2_parameters(asm1, adm1)
    p = build_bsm2(asm1_model=asm1, adm1_model=adm1,
                   do_temperature_correction=True,
                   temperature_model=HeatBalanceTemperature(),
                   settler_soluble_holdup=True)
    p.add_influent("feed", bsm2_constant_influent(asm1, T=BSM2_CONSTANT_INFLUENT_T))
    y0 = p.steady_state(params, y0=bsm2_warm_start(p)).state
    # The colored root finder is built and guarded once, at the solve's start
    # state, before the first step, so a short horizon exercises the whole
    # regression. (That the colored solve tracks the dense trajectory is
    # test_plant_colored_solve_matches_default's job.)
    s_col = p.solve(
        t_span=(0.0, 0.25), t_eval=jnp.array([0.25]), params=params, y0=y0,
        rtol=1e-4, atol=1e-3,
        integrator=aquakin.IntegratorConfig(
            max_steps=8_000_000, colored_jacobian=True))
    assert p._colored._root_finder[2] is True       # guard passed: colored, not dense
    assert np.all(np.isfinite(np.asarray(s_col.state)))


# --------------------------------------------------------------------------
# Colored Jacobian in the PTC steady-state solve (Plant.steady_state).
# PTC forms the same plant dF/dy each Newton step; coloring it gives a
# bit-identical operating point in C colored JVPs instead of n. PTC's narrow
# operating-point neighbourhood makes the warm-start pattern valid throughout.
# --------------------------------------------------------------------------

@pytest.mark.slow
def _chain_rhs(y, theta):
    """A line of 10 cells of 2 species, each fed by the cell before: a banded,
    nonlinear right-hand side with a positive steady state."""
    c = y.reshape(10, 2)
    upstream = jnp.concatenate([jnp.array([[1.0, 0.0]]), c[:-1]])
    rate = theta[0] * c[:, 0] ** 2 / (1.0 + c[:, 0])
    reaction = jnp.stack([-rate, rate - theta[1] * c[:, 1]], axis=1)
    return (upstream - c + reaction).reshape(-1)


def test_a_structured_jacobian_is_the_dense_one_in_the_steady_solve():
    """On a banded right-hand side, ``StructuredJacobian`` forms ``jax.jacfwd``
    from as few colours as any colouring can (the most nonzeros in a row: 3)
    rather than 20 columns, on every platform, takes the block solve, solves like a
    dense solve, and given as ``jac_fn`` leaves the PTC root and its
    implicit-function-theorem gradient (reverse and forward mode) at the dense
    ones, to round-off."""
    from aquakin.core.jacobian_pattern import jacobian_pattern
    from aquakin.integrate.banded import BlockTridiagonalLU
    from aquakin.integrate.steady import solve_steady_state

    theta = jnp.array([0.7, 0.3])
    y = jnp.asarray(np.random.default_rng(0).uniform(0.1, 1.0, 20))
    pattern = jacobian_pattern(_chain_rhs, y, theta, wrt=0).pattern
    structured = cj.StructuredJacobian.from_pattern(pattern)
    fewest = int(np.asarray(structured.colouring.pattern).sum(axis=1).max())
    assert structured.colouring.seed_matrix.shape == (20, fewest)
    assert isinstance(structured.linear_solver, BlockTridiagonalLU)
    J = jax.jacfwd(lambda z: _chain_rhs(z, theta))(y)
    np.testing.assert_allclose(structured(lambda z: _chain_rhs(z, theta), y), J, atol=1e-14)
    A = 3.0 * jnp.eye(20) - J
    b = jnp.arange(20.0)
    np.testing.assert_allclose(structured.solve(A, b), np.linalg.solve(A, b), atol=1e-12)

    def root(th, jac_fn):
        return solve_steady_state(_chain_rhs, th, jnp.ones(20), jac_fn=jac_fn, tol=1e-12).state

    dense, colored = root(theta, None), root(theta, structured)
    assert float(jnp.max(jnp.abs(_chain_rhs(dense, theta)))) < 1e-10
    np.testing.assert_allclose(colored, dense, rtol=0, atol=1e-13)
    for derivative in (jax.jacrev, jax.jacfwd):
        by_dense = derivative(lambda th: root(th, None))(theta)
        by_colour = derivative(lambda th: root(th, structured))(theta)
        np.testing.assert_allclose(by_colour, by_dense, rtol=0, atol=1e-12)
    h = 1e-6
    fd = (root(theta.at[0].add(h), None) - root(theta.at[0].add(-h), None)) / (2 * h)
    np.testing.assert_allclose(jax.jacrev(lambda th: root(th, structured))(theta)[:, 0], fd, atol=1e-8)


def test_greedy_color_of_a_large_pattern_is_quick():
    """The column-conflict product runs in BLAS: 3000 columns colour in well
    under a second (an integer product took tens of seconds)."""
    import time

    n = 3000
    band = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :]) <= 3
    start = time.perf_counter()
    color = greedy_color(band)
    assert time.perf_counter() - start < 5.0
    for c in range(color.max() + 1):
        assert band[:, color == c].sum(axis=1).max() == 1  # no row meets a colour twice


def test_colored_ptc_matches_dense_and_the_closed_form_on_a_recycle_loop(simple_model):
    """The fast-tier check of coloured PTC: four decay tanks in series, half of
    the last one's outflow returned to the first. The coloured build passes its
    guard and compresses the 8 states; it takes the dense PTC's steps to the
    same state, which is the closed form. (A gradient skips the coloured build,
    under the trace, so it is left to the BSM1 test.)

    Each tank turns ``A_in`` into ``r A_in``, ``r = q / (q + k)``, with
    ``q = 20 / 100`` (the feed of 10 plus the returned 10), and the first tank
    mixes the feed and the return equally, so ``A_3 = s / (2 - s)``,
    ``s = r**4``."""
    from aquakin.plant import CSTRUnit, Plant, RatioSplitter
    from tests.helpers import constant_feed

    plant = Plant("loop", time_unit="s")
    tanks = ["t0", "t1", "t2", "t3"]
    for name in tanks:
        ports = ["inlet", "back"] if name == "t0" else ["inlet"]
        plant.add_unit(CSTRUnit(name, simple_model, 100.0, ports, conditions={"T": 293.15}))
    plant.add_unit(RatioSplitter("split", simple_model, {"back": 0.5, "out": 0.5}))
    plant.add_influent("feed", constant_feed(simple_model), to="t0.inlet")
    for up, down in itertools.pairwise(tanks):
        plant.connect(up, f"{down}.inlet")
    plant.connect("t3", "split.in")
    plant.connect("split.back", "t0.back")
    params, y0 = plant.default_parameters(), plant.initial_state()

    dense = plant.steady_state(params, y0=y0)
    colored = plant.steady_state(params, y0=y0, colored_jacobian=True)

    builder, n_colors, ok = plant._colored._steady_builder
    assert ok is True and builder is not None  # guard passed
    assert n_colors < y0.shape[0]  # actually compressed
    assert int(dense.iterations) == int(colored.iterations)
    a, b = np.asarray(dense.state), np.asarray(colored.state)
    assert np.max(np.abs(a - b) / (np.abs(a) + 1e-12)) < 1e-10

    i_k = plant.parameter_index("simple_decay.A_to_B.k")
    k, q = float(params[i_k]), 0.2
    r = q / (q + k)
    s = r**4
    i_a3 = plant._state_layout["t3"][0]
    # The steady solve's residual tolerance bounds the state's error.
    assert b[i_a3] == pytest.approx(s / (2.0 - s), rel=1e-8)


@pytest.mark.slow  # ~65-95 s: BSM1's dense, coloured and IFT-gradient steady solves
def test_colored_ptc_matches_dense_bsm1(bsm1):
    """Colored PTC reaches the same BSM1 steady state as dense PTC, the guard
    passes (colored J == dense J at the warm start), and the IFT gradient still
    flows. The colored matrix equals the dense one on the pattern support, so the
    PTC steps -- iteration count, residual, state -- are identical."""
    plant, y0 = bsm1()
    params = plant.default_parameters()

    dense = plant.steady_state(params, y0=y0)
    colored = plant.steady_state(params, y0=y0, colored_jacobian=True)

    builder, n_colors, ok = plant._colored._steady_builder
    assert ok is True and builder is not None          # guard passed
    assert n_colors < y0.shape[0]                       # actually compressed
    a, b = np.asarray(dense.state), np.asarray(colored.state)
    assert np.all(np.isfinite(b))
    # Identical step sequence -> identical result (not just within tolerance).
    assert int(dense.iterations) == int(colored.iterations)
    assert np.max(np.abs(a - b) / (np.abs(a) + 1e-12)) < 1e-10

    # IFT parameter gradient through the colored steady state stays finite (the
    # gradient Jacobian is dense; under the trace the colored build is skipped).
    g = jax.grad(lambda p: plant.steady_state(
        p, y0=y0, colored_jacobian=True).state.sum())(params)
    assert np.all(np.isfinite(np.asarray(g)))


@pytest.mark.slow
def test_colored_ptc_matches_dense_bsm2():
    """The real ~45-color case: colored PTC reaches the published BSM2 steady
    state identically to dense PTC, with the guard passing on the full
    two-model plant."""
    from aquakin.plant.bsm import bsm2_warm_start
    from aquakin.plant.bsm.bsm2 import (
        BSM2_CONSTANT_INFLUENT_T,
        bsm2_asm1_model,
        bsm2_constant_influent,
        bsm2_parameters,
        build_bsm2,
    )

    asm1 = bsm2_asm1_model()
    adm1 = aquakin.load_model("adm1")
    params = bsm2_parameters(asm1, adm1)
    p = build_bsm2(asm1_model=asm1, adm1_model=adm1)
    p.add_influent("feed", bsm2_constant_influent(asm1, T=BSM2_CONSTANT_INFLUENT_T))
    y0 = bsm2_warm_start(p)

    dense = p.steady_state(params, y0=y0)
    colored = p.steady_state(params, y0=y0, colored_jacobian=True)

    builder, n_colors, ok = p._colored._steady_builder
    assert ok is True and builder is not None
    assert n_colors < y0.shape[0]                       # ~46 vs 167
    a, b = np.asarray(dense.state), np.asarray(colored.state)
    assert np.all(np.isfinite(b))
    assert bool(dense.converged) and bool(colored.converged)
    # The colored linearize+vmap materialization differs from dense jacfwd only
    # by round-off in the multi-model recycle solve, so the converged states
    # agree to PTC tolerance (~1e-7) rather than bit-for-bit (cf. the
    # single-model BSM1, which is exact).
    assert np.max(np.abs(a - b) / (np.abs(a) + 1e-9)) < 1e-5


def test_output_state_pattern_is_traced_from_the_outlets():
    """A unit's outlet pattern is read from its own ``compute_outputs``: the
    union over its ports of the state entries each outlet concentration can
    depend on. Entries no outlet reads (an interior state) are left out, and a
    feed whose value is zero at the evaluation the plant hands over still keeps
    the entries it multiplies -- the inputs reach the trace as unknowns, not as
    constants."""
    from types import SimpleNamespace

    from aquakin.plant.colored import _output_state_pattern
    from aquakin.plant.streams import Stream

    model = SimpleNamespace(n_species=3)

    class TwoOutlets:
        output_ports = ("top", "bottom")
        model = SimpleNamespace(n_species=3)

        def compute_outputs(self, t, state, inputs, params, signals=None):
            feed = inputs["in"]
            top = state[:3]
            bottom = state[4:7] * feed.Q + feed.C          # state[3] feeds neither
            return {
                "top": Stream(Q=feed.Q, C=top, model=model),
                "bottom": Stream(Q=feed.Q, C=bottom, model=model),
            }

    unit = TwoOutlets()
    no_flow = {"in": Stream(Q=jnp.asarray(0.0), C=jnp.zeros(3), model=model)}
    pattern = _output_state_pattern(unit, jnp.ones(7), no_flow, None, {}, jnp.asarray(0.0))
    eye = np.eye(3, dtype=bool)
    expected = np.concatenate([eye, np.zeros((3, 1), dtype=bool), eye], axis=1)
    np.testing.assert_array_equal(pattern, expected)


def test_adjoint_pattern_check_fails_closed():
    """Any miss reported at the guard states warns and refuses the colored
    backward; no miss accepts it. The states checked are the default, the
    perturbed copies and (when given) the solve's start state, each carrying the
    default time entry."""
    from aquakin.plant.colored import ColoredJacobianManager

    mgr = ColoredJacobianManager(plant=None)
    y0_aug = np.array([1.0, 2.0, 0.0, 5.0])               # last entry: time
    y_solve = np.array([3.0, 4.0, 1.0])
    seen = []

    def no_miss(rhs, states, pattern):
        seen.extend(states)
        return 0, 0.0

    assert mgr._adjoint_pattern_covers(None, y0_aug, y_solve, None, no_miss) is True
    assert len(seen) == 2 + ColoredJacobianManager._ADJOINT_GUARD_N_PERTURBED
    assert np.array_equal(seen[-1], [3.0, 4.0, 1.0, 5.0])
    assert all(s[-1] == 5.0 and s[2] == 0.0 for s in seen[:-1])

    with pytest.warns(RuntimeWarning, match="misses 2 Jacobian entries"):
        ok = mgr._adjoint_pattern_covers(None, y0_aug, None, None, lambda *a: (2, 0.3))
    assert ok is False


@pytest.mark.slow
def test_bsm2_adjoint_pattern_covers_dense_jacobian():
    """Regression: on BSM2 (the default lumped-TSS settler, heat-balance temperatures,
    influent bypass -- the configuration that exposed it) the stable-adjoint
    pattern missed the settler's couplings to the digester and the reactors and
    the plant-level loops through the TSS-dependent sludge-train flows, so the
    colored backward silently dropped them. It must now cover the dense Jacobian
    at the warm start and at perturbed states, at two times of the influent."""
    from aquakin.plant import HeatBalanceTemperature
    from aquakin.plant.bsm import (
        InfluentBypass,
        bsm2_asm1_model,
        bsm2_warm_start,
        build_bsm2,
        load_bsm2_influent,
    )

    asm1 = bsm2_asm1_model()
    plant = build_bsm2(asm1, aquakin.load_model("adm1"), do_temperature_correction=True,
                       bypass=InfluentBypass(60000.0),
                       temperature_model=HeatBalanceTemperature())
    plant.add_influent("feed", load_bsm2_influent("dry", asm1))
    plant._build_state_layout()
    plant._build_parameter_layout()
    plant._colored.adjoint_jacobian_builder(0.0, 1e-4, 1e-3)
    builder, n_colors, ok, n, rf = plant._colored._adjoint_builder
    assert ok is True and builder is not None
    assert n_colors < n / 2                                 # still well colored

    params = plant.default_parameters()
    P = np.asarray(rf.pattern)[:n, :n] > 0
    y_ws = np.asarray(bsm2_warm_start(plant))
    rng = np.random.default_rng(1)
    states = [y_ws] + [y_ws * 10.0 ** rng.uniform(-0.5, 0.5, n) for _ in range(3)]
    # Evaluated as the builder does, under ``ensure_compile_time_eval``: the plant
    # memoises its per-unit parameter slices for a concrete ``params``, and a slice
    # taken inside a jitted rhs would otherwise be a tracer kept past its trace.
    with jax.ensure_compile_time_eval():
        for t in (0.0, 5.0):
            rhs = lambda y, t=t: plant._rhs(jnp.asarray(t), y, params)
            count, worst = cj.pattern_coverage_misses(rhs, states, P)
            assert count == 0, f"t={t}: {count} missed ({worst:.1e} of its row)"


@pytest.mark.slow
def test_colored_adjoint_guard_falls_back_on_truncated_pattern(bsm1, monkeypatch):
    """A truncated pattern must be caught by the stable_adjoint **backward**
    builder's guard (which validates the colored vs dense Jacobian at the start
    state), warn, and fall back to the dense backward Jacobian -- so the solve is
    still correct (== the dense path). Truncating the probe to the diagonal gates
    off the structural pattern's cross-unit placement, so the cross-unit and
    time-dependence couplings are missing and the guard fires."""
    plant, y0 = bsm1()
    base = plant.default_parameters()
    gidx = plant.parameter_index("asm1.muH")
    theta0 = float(base[gidx])

    def _diag_only(rhs, y0_, **kw):
        n = jnp.asarray(y0_).shape[0]
        return np.eye(n, dtype=bool)
    monkeypatch.setattr(cj, "jacobian_sparsity_pattern", _diag_only)
    # The wiring supplies the couplings a probe misses, so it is blinded too.
    monkeypatch.setattr(plant_colored, "wiring_pattern",
                        lambda p: np.zeros((p._total_state_size,) * 2, dtype=bool))

    def g(theta, colored):
        p = base.at[gidx].set(theta)
        s = plant.solve(t_span=(0.0, 0.3), t_eval=jnp.array([0.15, 0.3]), params=p,
                        y0=y0, diff=aquakin.DifferentiationConfig(method="stable"),
                        rtol=1e-6, atol=1e-3,
                        integrator=aquakin.IntegratorConfig(
                            max_steps=20_000, colored_jacobian=colored))
        return jnp.sum(s.state ** 2)

    # The backward builder is derived (and guarded) under the grad trace, from the
    # plant's default operating point. The truncated (diagonal) pattern fails the
    # guard -> warn + fall back to the dense backward Jacobian.
    g_dense = float(jax.grad(lambda th: g(th, False))(theta0))
    with pytest.warns(RuntimeWarning, match="falling back to dense"):
        g_col = float(jax.grad(lambda th: g(th, True))(theta0))
    builder, _n, ok, _nstates, _rf = plant._colored._adjoint_builder
    assert ok is False and builder is None              # guard failed -> dense
    assert g_col == pytest.approx(g_dense, rel=1e-8)     # dense fallback -> correct


@pytest.mark.slow
def test_colored_steady_guard_falls_back_on_truncated_pattern(bsm1, monkeypatch):
    """A truncated pattern must be caught by the PTC ``steady_state`` colored
    builder's guard, warn, and fall back to dense ``jacfwd`` -- reaching the same
    steady state as dense PTC."""
    plant, y0 = bsm1()
    params = plant.default_parameters()

    def _diag_only(rhs, y0_, **kw):
        n = jnp.asarray(y0_).shape[0]
        return np.eye(n, dtype=bool)
    monkeypatch.setattr(cj, "jacobian_sparsity_pattern", _diag_only)
    # The wiring supplies the couplings a probe misses, so it is blinded too.
    monkeypatch.setattr(plant_colored, "wiring_pattern",
                        lambda p: np.zeros((p._total_state_size,) * 2, dtype=bool))

    dense = plant.steady_state(params, y0=y0)
    with pytest.warns(RuntimeWarning, match="falling back to dense"):
        colored = plant.steady_state(params, y0=y0, colored_jacobian=True)
    builder, _n, ok = plant._colored._steady_builder
    assert ok is False and builder is None
    a, b = np.asarray(dense.state), np.asarray(colored.state)
    assert np.max(np.abs(a - b) / (np.abs(a) + 1e-9)) < 1e-7


# --------------------------------------------------------------------------
# Fast analogues of the slow BSM checks: the pattern across a translator, the
# derived-condition branch of the kinetic pattern, and a full colored solve.
# --------------------------------------------------------------------------


class _SwapTranslator:
    """Sends source A to target B and source B to target A: a cross-model map
    whose coupling the plant pattern can only get from the translator. It
    declares no ``coupling_pattern``, so the pattern is derived by sampling."""

    def __init__(self, source_model, target_model):
        self.source_model, self.target_model = source_model, target_model

    def translate(self, C_source, digester_pH=None):
        return jnp.stack([C_source[1], C_source[0]])


@pytest.fixture(scope="module")
def two_model_chain(simple_model):
    """A tank on the A -> B decay model feeding, through the swap translator, a
    tank on the second-order decay model: two states each, four in all."""
    from aquakin.plant import CSTRUnit, Plant
    from aquakin.plant.influent import InfluentSeries
    from tests.conftest import FIXTURES

    other = aquakin.load_model_from_file(FIXTURES / "second_order_decay.yaml")
    plant = Plant("chain", time_unit="s")
    for name, model, volume in (("first", simple_model, 100.0), ("second", other, 50.0)):
        plant.add_unit(CSTRUnit(name=name, model=model, volume=volume,
                                input_port_names=["inlet"], conditions={"T": 293.15}))
    plant.add_influent("feed", InfluentSeries(
        t=jnp.asarray([0.0, 100.0]), Q=jnp.asarray([10.0, 10.0]),
        C=jnp.asarray([[1.0, 0.0], [1.0, 0.0]]), model=simple_model), to="first.inlet")
    plant.connect("first", "second.inlet", translator=_SwapTranslator(simple_model, other))
    return plant


def test_the_plant_pattern_follows_a_translator(two_model_chain):
    """The assembled structural pattern -- with no operating-point probe --
    covers the dense plant Jacobian, including the cross couplings that exist
    only through the translator (downstream A on upstream B, and B on A)."""
    plant = two_model_chain
    plant._build_state_layout()
    plant._build_parameter_layout()
    params = plant.default_parameters()
    pattern = plant._colored._structural_plant_pattern()
    t0 = jnp.asarray(0.0)
    y0 = plant.initial_state()
    rmap = plant._recycle._maybe_recycle_map(t0, plant._split_state(y0), params)
    jac = jax.jit(jax.jacfwd(lambda z: plant._rhs(t0, z, params, recycle_map=rmap)))
    rng = np.random.default_rng(0)
    for _ in range(4):
        J = np.asarray(jac(jnp.asarray(rng.uniform(0.1, 2.0, y0.shape[0]))))
        assert not np.any((J != 0.0) & ~pattern), "a nonzero outside the pattern"
    # The translator's own couplings: second.A <- first.B and second.B <- first.A.
    assert pattern[2, 1] and pattern[3, 0]


def test_a_colored_solve_of_a_two_model_plant_matches_the_dense_solve(two_model_chain):
    """A forced colored solve passes its setup guard and follows the default
    (dense-Jacobian) trajectory to within the solves' tolerance: the step
    Jacobian it builds column by column is the dense one."""
    plant = two_model_chain
    kw = dict(t_span=(0.0, 20.0), t_eval=jnp.linspace(0.0, 20.0, 5),
              params=plant.default_parameters(), y0=plant.initial_state(),
              rtol=1e-8, atol=1e-10)
    dense = plant.solve(**kw)
    colored = plant.solve(**kw, integrator=aquakin.IntegratorConfig(colored_jacobian=True))
    assert plant._colored._root_finder[2] is True  # guard passed: the colored path ran
    # Two independent adaptive solves at rtol 1e-8 (measured difference 1.2e-7).
    np.testing.assert_allclose(np.asarray(colored.state), np.asarray(dense.state), rtol=0, atol=1e-6)


def test_the_kinetic_pattern_includes_couplings_through_derived_conditions():
    """A rate that reads a derived condition (a saturation index computed from
    the state by speciation) depends on every species the condition does. The
    structural pattern must carry those couplings: it covers the dense
    ``d(dC/dt)/dC`` at states spread over two decades."""
    from aquakin.integrate.colored_jacobian import structural_sparsity_pattern

    net = aquakin.load_model("precipitation_struvite_calcite")
    assert net.derived_fields, "the model must read derived conditions"
    pattern = structural_sparsity_pattern(net)
    p = net.default_parameters()
    cond = net.default_conditions().fields
    jac = jax.jit(jax.jacfwd(lambda c: net.stoich_matrix.T @ net.rates(c, p, cond, 0)))
    base = np.maximum(np.abs(np.asarray(net.default_concentrations())), 1e-3)
    rng = np.random.default_rng(0)
    for _ in range(8):
        J = np.asarray(jac(jnp.asarray(base * 10.0 ** rng.uniform(-1.0, 1.0, base.size))))
        assert not np.any((J != 0.0) & ~pattern), "a nonzero outside the pattern"


def test_the_pattern_includes_couplings_through_an_equilibrium_mineral():
    """An equilibrium-mode mineral relaxes toward ``Xeq_<name>``, the amount an
    algebraic equilibrium solve over its ions and solids gives. That amount is
    flat in its ions wherever the mineral is undersaturated, so a derivative of
    the derived conditions at one state missed ``d(X_FePO4)/d(S_PO4)`` and the
    like, which are full-size at the default state. The pattern must cover the
    dense ``d(dC/dt)/dC`` there and at states spread over two decades, and the
    coloured Jacobian built from it must equal the dense one."""
    from aquakin.integrate.colored_jacobian import (
        StructuredJacobian,
        structural_sparsity_pattern,
    )

    net = aquakin.load_model("precipitation_metal_phosphate_equilibrium")
    pattern = structural_sparsity_pattern(net)
    p = net.default_parameters()
    cond = net.default_conditions().fields

    def f(c):
        return net.dCdt(c, p, cond, 0)

    jac = jax.jit(jax.jacfwd(f))
    structured = StructuredJacobian.from_pattern(pattern)
    colored = jax.jit(lambda c: structured(f, c))
    c0 = np.asarray(net.default_concentrations())
    rng = np.random.default_rng(1)
    states = [c0] + [c0 * np.exp(rng.normal(0.0, 1.0, c0.size)) for _ in range(8)]
    for c in states:
        J = np.asarray(jac(jnp.asarray(c)))
        assert not np.any((J != 0.0) & ~pattern), "a nonzero outside the pattern"
        np.testing.assert_allclose(
            np.asarray(colored(jnp.asarray(c))), J, rtol=0, atol=1e-12 * np.abs(J).max()
        )


def _saturated_do_loop(model):
    """Two tanks in a recycle loop, the first aerated by a PI loop sensing the
    second (gain 200, so the output sits at a limit at the default state and at
    the perturbed states the stable-adjoint pattern is checked at, and leaves it
    during the solve). Five states: two tanks and the controller's integral."""
    from aquakin.plant import Aeration, CSTRUnit, MixerUnit, Plant, RatioSplitter
    from tests.helpers import constant_feed

    plant = Plant("do_loop", time_unit="s")
    plant.add_unit(MixerUnit(name="mix", input_port_names=["a", "b"], model=model))
    aeration = Aeration(do_setpoint=0.8, species="A", do_sat=2.0, Kp=200.0, Ti=5.0, Tt=2.0,
                        kla_offset=0.2, kla_min=0.0, kla_max=1.0, sensor="t2")
    for name, volume, aer in (("t1", 100.0, aeration), ("t2", 50.0, None)):
        plant.add_unit(CSTRUnit(name=name, model=model, volume=volume, input_port_names=["in"],
                                conditions={"T": 293.15}, aeration=aer))
    plant.add_unit(RatioSplitter(name="sp", model=model,
                                 output_port_ratios={"rec": 0.5, "out": 0.5}))
    plant.connect("mix.out", "t1.in")
    plant.connect("t1.out", "t2.in")
    plant.connect("t2.out", "sp.in")
    plant.connect("sp.rec", "mix.b")
    plant.add_influent("feed", constant_feed(model, t_end=1e6), to="mix.a")
    return plant


@pytest.mark.slow  # ~40 s: two uncached stable-adjoint compiles and the coloured build
def test_colored_adjoint_gradient_through_a_saturated_do_loop(simple_model):
    """The coloured stable-adjoint gradient through a DO loop saturated at the
    pattern's probe states equals the dense one and a central finite
    difference (#1314). The controller-to-tank coupling passes through the PI
    output's clip, so a probe-only pattern missed it and the gradient was off
    by about 0.5 %; the signal bus is now in the structural pattern. The fast
    tier checks the pattern itself (``test_signal_couplings_...``)."""
    from aquakin.integrate._common import IntegratorConfig

    plant = _saturated_do_loop(simple_model)
    p0 = plant.default_parameters()
    names = plant.parameter_names()
    idx = [0, names.index("t1_aeration.setpoint"), names.index("sp.rec")]

    def loss(q, colored):
        sol = plant.solve((0.0, 60.0), params=q, rtol=1e-8,
                          integrator=IntegratorConfig(colored_jacobian=colored))
        return sol.state[-1][0]

    colored = np.asarray(jax.grad(lambda q: loss(q, True))(p0))[idx]
    dense = np.asarray(jax.grad(lambda q: loss(q, False))(p0))[idx]
    assert plant._colored._adjoint_builder[2] is True       # the coloured backward ran
    # Two routes through one discrete solve: equal to round-off.
    np.testing.assert_allclose(colored, dense, rtol=1e-7)
    h = 1e-6
    fd = np.array([(float(loss(p0.at[j].add(h), False)) - float(loss(p0.at[j].add(-h), False)))
                   / (2 * h) for j in idx])
    # A central difference of an rtol = 1e-8 solve at step 1e-6: error ~1e-8 / 1e-6.
    np.testing.assert_allclose(colored, fd, rtol=1e-4)


def test_signal_couplings_of_a_do_loop_are_in_the_structural_pattern(simple_model):
    """The structural pattern holds every entry the DO loop creates, whatever
    the state: tank 1 (aerated) depends on the controller's integral and on
    tank 2 (sensed), and no other row gains an entry from the signal. This is
    the entry a probe at a saturated state reads as zero (#1314)."""
    from aquakin.plant.colored import signal_coupling_pattern

    plant = _saturated_do_loop(simple_model)
    plant.initial_state()                                    # builds the layout
    layout = plant._state_layout
    controller = next(n for n, (_, size) in layout.items() if size and n not in ("t1", "t2"))
    expected = np.zeros((5, 5), dtype=bool)
    rows = slice(*_span(layout["t1"]))
    for source in (controller, "t2"):
        expected[rows, slice(*_span(layout[source]))] = True
    np.testing.assert_array_equal(signal_coupling_pattern(plant), expected)
    structural = plant._colored._structural_plant_pattern()
    assert structural[rows, slice(*_span(layout[controller]))].all()


def _span(entry):
    """``(start, stop)`` of a ``(offset, size)`` state-layout entry."""
    offset, size = entry
    return offset, offset + size


@pytest.mark.parametrize("setting", ["persistent_newton", "reuse_jacobian"])
def test_a_persistent_iteration_keeps_the_coloured_jacobian(make_cstr_plant, setting, monkeypatch):
    """The compiled solve builds its solver from the coloured one it is given; it
    used to put a dense root finder in place of a persistent coloured one."""
    used = []
    solve = diffrax.diffeqsolve

    def spy(terms, solver, *args, **kwargs):
        used.append(solver.root_finder)
        return solve(terms, solver, *args, **kwargs)

    monkeypatch.setattr(diffrax, "diffeqsolve", spy)
    make_cstr_plant().solve(
        (0.0, 1.0),
        y0=jnp.array([1.0, 0.0]),
        integrator=aquakin.IntegratorConfig(colored_jacobian=True, **{setting: True}),
    )
    (root_finder,) = used
    assert type(root_finder) is cj.ColoredVeryChord
    assert root_finder.persistent
