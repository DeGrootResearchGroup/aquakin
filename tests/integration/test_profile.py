"""Tests for profile-likelihood identifiability analysis."""

import warnings
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin import LaplaceConfig, OptimizerConfig
from aquakin.integrate._solver import StepBudgetError
from aquakin.integrate.calibration.config import _SweepPoint

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


@pytest.fixture(scope="module")
def growth_setup():
    """Two-parameter growth model (mu, Y) with informative noisy data, so the
    parameters are well identified -- a clean setting for profile-vs-Laplace.

    Module-scoped: no test mutates the model, reactor or data, and sharing the
    one model object lets the tests reuse each other's compiled solves."""
    net = aquakin.load_model_from_file(str(FIXTURES / "dynamic_stoich_model.yaml"))
    reactor = aquakin.BatchReactor(net, aquakin.SpatialConditions.uniform(1, T=293.15))
    C0 = net.default_concentrations()
    true = net.default_parameters()
    t = jnp.linspace(0.02, 2.0, 40)
    sol = reactor.solve(C0, params=true, t_span=(0.0, 2.0), t_eval=t)
    rng = np.random.default_rng(1)
    sig = 0.3
    obs = jnp.stack(
        [
            jnp.asarray(np.asarray(sol.C_named(s)) + sig * rng.standard_normal(t.shape))
            for s in ("S", "X")
        ],
        axis=1,
    )
    return net, reactor, C0, t, obs, sig


# ----- Input validation (fast, raises before any calibrate/solve) ---------


def test_profile_empty_grid_rejected(simple_model):
    reactor = aquakin.BatchReactor(simple_model, aquakin.SpatialConditions.uniform(1, T=293.15))
    with pytest.raises(ValueError, match="non-empty 1-D array"):
        aquakin.profile_likelihood(
            reactor,
            jnp.array([1.0, 0.0]),
            jnp.array([0.0, 0.5]),
            jnp.array([0.0, 1.0]),
            ["A_to_B.k"],
            grid=[],
            profile_ic="A",
            observed_species=["B"],
        )


def test_profile_nonpositive_delta_rejected(simple_model):
    reactor = aquakin.BatchReactor(simple_model, aquakin.SpatialConditions.uniform(1, T=293.15))
    with pytest.raises(ValueError, match="delta must be > 0"):
        aquakin.profile_likelihood(
            reactor,
            jnp.array([1.0, 0.0]),
            jnp.array([0.0, 0.5]),
            jnp.array([0.0, 1.0]),
            ["A_to_B.k"],
            grid=[0.1, 0.2],
            profile_ic="A",
            delta=0.0,
            observed_species=["B"],
        )


def test_profile_param_ci_matches_laplace(growth_setup):
    """On a well-identified, near-Gaussian problem the profile-likelihood 95%
    interval (delta=1.92 crossings) matches the Laplace MAP +/- 1.96 sigma."""
    net, reactor, C0, t, obs, sig = growth_setup
    cal = aquakin.calibrate(
        reactor,
        C0,
        observations=obs,
        t_obs=t,
        free_params=["mu", "Y"],
        observed_species=["S", "X"],
        loss="nll",
        sigma=jnp.asarray(sig),
        laplace=LaplaceConfig(method="gauss_newton"),
    )
    mu_hat = cal.params_named["mu"]
    mu_std = cal.params_named_std["mu"]
    grid = np.linspace(max(0.05, mu_hat - 2.6 * mu_std), mu_hat + 2.6 * mu_std, 21)
    pr = aquakin.profile_likelihood(
        reactor,
        C0,
        obs,
        t,
        ["mu", "Y"],
        grid=grid,
        profile_param="mu",
        observed_species=["S", "X"],
        loss="nll",
        sigma=jnp.asarray(sig),
        optimizer=OptimizerConfig(n_starts=4),
    )
    # Profile minimum == joint MLE.
    assert pr.mle == pytest.approx(mu_hat, rel=2e-2)
    assert np.nanmin(pr.delta_loss) == pytest.approx(0.0, abs=1e-6)
    # Two-sided interval that matches the Laplace 95% bounds.
    lo, hi = pr.ci
    assert lo is not None and hi is not None
    assert lo == pytest.approx(mu_hat - 1.96 * mu_std, abs=0.02)
    assert hi == pytest.approx(mu_hat + 1.96 * mu_std, abs=0.02)
    assert lo < pr.mle < hi


def test_profile_warmstart_matches_independent(growth_setup):
    """Continuation sweep and independent multistart find the same minimum."""
    net, reactor, C0, t, obs, sig = growth_setup
    grid = np.linspace(0.7, 1.3, 13)
    common = dict(
        profile_param="mu",
        observed_species=["S", "X"],
        loss="nll",
        sigma=jnp.asarray(sig),
        optimizer=OptimizerConfig(n_starts=4),
    )
    warm = aquakin.profile_likelihood(
        reactor, C0, obs, t, ["mu", "Y"], grid=grid, sweep=aquakin.SweepConfig(warm_start=True), **common
    )
    indep = aquakin.profile_likelihood(
        reactor, C0, obs, t, ["mu", "Y"], grid=grid, sweep=aquakin.SweepConfig(warm_start=False), **common
    )
    assert warm.mle == pytest.approx(indep.mle, rel=2e-2)
    assert np.allclose(warm.delta_loss, indep.delta_loss, atol=0.05, equal_nan=True)


# ---------- initial-condition profile ----------


@pytest.mark.slow  # heavy: profile_likelihood (many calibrate fits)
def test_profile_ic_recovers_initial_condition(simple_model):
    """Profiling an unmeasured initial A0 (re-optimising the rate at each value)
    locates it at the true value."""
    reactor = aquakin.BatchReactor(simple_model, aquakin.SpatialConditions.uniform(1, T=293.15))
    true_k, true_A0 = 0.25, 1.7
    true_params = simple_model.default_parameters().at[0].set(true_k)
    t = jnp.linspace(0.5, 12.0, 25)
    sol = reactor.solve(
        jnp.asarray([true_A0, 0.0]), params=true_params, t_span=(0.0, 12.0), t_eval=t
    )
    obs = jnp.stack([sol.C_named("A"), sol.C_named("B")], axis=1)
    grid = np.linspace(1.3, 2.1, 17)
    pr = aquakin.profile_likelihood(
        reactor,
        jnp.asarray([1.0, 0.0]),
        obs,
        t,
        ["A_to_B.k"],
        grid=grid,
        profile_ic="A",
        transforms={"A_to_B.k": "positive_log"},
        observed_species=["A", "B"],
        loss="nll",
        sigma=jnp.asarray(0.02),
        optimizer=OptimizerConfig(n_starts=4),
    )
    assert pr.profiled == "A"
    assert pr.mle == pytest.approx(true_A0, abs=0.06)


@pytest.mark.slow  # heavy: profile_likelihood
def test_profile_open_interval_when_unidentifiable(simple_model):
    """Observing only B over an early window, A0 and k are degenerate (only A0*k
    is constrained). Profiling A0 (re-optimising k) leaves the objective flat, so
    the interval is open on at least one side."""
    reactor = aquakin.BatchReactor(simple_model, aquakin.SpatialConditions.uniform(1, T=293.15))
    true_params = simple_model.default_parameters().at[0].set(0.25)
    t = jnp.linspace(0.1, 0.6, 8)  # early: B ~ A0*k*t, only the product is seen
    obs = reactor.solve(
        jnp.asarray([1.5, 0.0]), params=true_params, t_span=(0.0, 0.6), t_eval=t
    ).C_named("B")
    grid = np.linspace(1.0, 2.2, 13)
    pr = aquakin.profile_likelihood(
        reactor,
        jnp.asarray([1.5, 0.0]),
        obs,
        t,
        ["A_to_B.k"],
        grid=grid,
        profile_ic="A",
        transforms={"A_to_B.k": "positive_log"},
        observed_species=["B"],
        loss="nll",
        sigma=jnp.asarray(0.01),
        optimizer=OptimizerConfig(n_starts=4),
    )
    # Flat profile -> at least one bound is open (None).
    assert pr.ci[0] is None or pr.ci[1] is None
    assert float(np.nanmax(pr.delta_loss)) < 1.92


# ---------- validation ----------


def test_profile_requires_exactly_one_target(simple_model):
    reactor = aquakin.BatchReactor(simple_model, aquakin.SpatialConditions.uniform(1, T=293.15))
    args = (
        reactor,
        jnp.asarray([1.0, 0.0]),
        jnp.asarray([0.0, 0.5]),
        jnp.asarray([0.0, 1.0]),
        ["A_to_B.k"],
    )
    # neither
    with pytest.raises(ValueError, match="exactly one of profile_param or profile_ic"):
        aquakin.profile_likelihood(*args, grid=[0.1, 0.2], observed_species=["B"])
    # both
    with pytest.raises(ValueError, match="exactly one of profile_param or profile_ic"):
        aquakin.profile_likelihood(
            *args, grid=[0.1, 0.2], profile_param="A_to_B.k", profile_ic="A", observed_species=["B"]
        )


def test_profile_only_free_param_rejected(simple_model):
    """Profiling the single free parameter leaves nothing to re-optimise."""
    reactor = aquakin.BatchReactor(simple_model, aquakin.SpatialConditions.uniform(1, T=293.15))
    with pytest.raises(ValueError, match="free_params is empty"):
        aquakin.profile_likelihood(
            reactor,
            jnp.asarray([1.0, 0.0]),
            jnp.asarray([0.0, 0.5]),
            jnp.asarray([0.0, 1.0]),
            ["A_to_B.k"],
            grid=[0.1, 0.2, 0.3],
            profile_param="A_to_B.k",
            observed_species=["B"],
        )


def test_profile_unknown_target_rejected(simple_model):
    reactor = aquakin.BatchReactor(simple_model, aquakin.SpatialConditions.uniform(1, T=293.15))
    base = (
        reactor,
        jnp.asarray([1.0, 0.0]),
        jnp.asarray([0.0, 0.5]),
        jnp.asarray([0.0, 1.0]),
        ["A_to_B.k"],
    )
    with pytest.raises(KeyError, match="Unknown profile_param 'nope'"):
        aquakin.profile_likelihood(
            *base, grid=[0.1, 0.2], profile_param="nope", observed_species=["B"]
        )
    with pytest.raises(KeyError, match="Unknown profile_ic 'nope'"):
        aquakin.profile_likelihood(
            *base, grid=[0.1, 0.2], profile_ic="nope", observed_species=["B"]
        )


def test_interp_ci_clean_bowl():
    """A symmetric bowl crossing the threshold on both sides gives a finite CI
    and no warning."""
    from aquakin.integrate.profile import _interp_ci

    grid = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    delta_loss = np.array([4.0, 1.0, 0.0, 1.0, 4.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning fails
        lo, hi = _interp_ci(grid, delta_loss, delta=1.92)
    assert lo is not None and hi is not None
    assert 0.0 < lo < 1.0 and 3.0 < hi < 4.0


@pytest.mark.parametrize("centre", [2.0, 2.3, 1.6])
def test_interp_ci_is_exact_for_a_quadratic_profile_on_a_coarse_grid(centre):
    """A quadratic profile ``(x - centre)^2`` on a grid one unit apart has the
    interval ``centre -/+ sqrt(1.92)``. A straight line between grid points
    crosses inside the convex profile, and measuring from the lowest grid point
    rather than the profile's minimum moves the threshold: both narrowed the
    interval (#1482)."""
    from aquakin.integrate.profile import _interp_ci

    grid = np.arange(0.0, 5.0)
    loss = (grid - centre) ** 2
    lo, hi = _interp_ci(grid, loss - loss.min(), delta=1.92)
    np.testing.assert_allclose([lo, hi], [centre - np.sqrt(1.92), centre + np.sqrt(1.92)], rtol=1e-12)


def test_interp_ci_beside_a_failed_point_interpolates_what_it_can():
    """Next to a failed inner fit (NaN) a crossing further out is still exact; with
    no third point for a parabola it is the straight line between the bracket's
    points; and a minimum next to a NaN is measured from the grid."""
    from aquakin.integrate.profile import _interp_ci

    grid = np.arange(0.0, 5.0)
    # Upper side: the crossing lies between 3 and 4, and 2 is the third point.
    with pytest.warns(UserWarning, match="lower confidence bound is indeterminate"):
        lo, hi = _interp_ci(grid, np.array([np.nan, np.nan, 0.0, 1.0, 4.0]), delta=1.92)
    assert lo is None
    assert hi == pytest.approx(2.0 + np.sqrt(1.92), rel=1e-12)
    # Lower side of a three-point grid: no third point, a straight line.
    with pytest.warns(UserWarning, match="upper confidence bound is indeterminate"):
        lo, hi = _interp_ci(grid[:3], np.array([4.0, 0.0, np.nan]), delta=1.92)
    assert lo == pytest.approx(1.0 - 1.92 / 4.0, rel=1e-12) and hi is None


@pytest.mark.parametrize("centre", [0.09, 0.11, 0.14])
def test_interp_ci_is_exact_on_an_uneven_grid_away_from_zero(centre):
    """The profile of a rate near 0.1 with a standard deviation of 0.02, on a grid
    in ratios: the interval is ``centre -/+ 0.02 sqrt(2 x 1.92)``, whatever the
    spacing and the curvature."""
    from aquakin.integrate.profile import _interp_ci

    grid = 0.03 * 1.3 ** np.arange(9)
    loss = 0.5 * ((grid - centre) / 0.02) ** 2
    lo, hi = _interp_ci(grid, loss - loss.min(), delta=1.92)
    half = 0.02 * np.sqrt(2 * 1.92)
    np.testing.assert_allclose([lo, hi], [centre - half, centre + half], rtol=1e-9)


def test_interp_ci_draws_its_straight_line_at_the_grids_scale():
    """Where only the bracket's two points are finite, a rise of 4 between 0.25 and
    0.2 reaches 1.92 at ``0.25 - 0.05 x 1.92 / 4``."""
    from aquakin.integrate.profile import _interp_ci

    grid = np.array([0.2, 0.25, 0.4])
    with pytest.warns(UserWarning, match="upper confidence bound is indeterminate"):
        lo, _hi = _interp_ci(grid, np.array([4.0, 0.0, np.nan]), delta=1.92)
    assert lo == pytest.approx(0.25 - 0.05 * 1.92 / 4.0, rel=1e-12)


@pytest.mark.parametrize("flip", [False, True])
def test_interp_ci_takes_its_third_point_beyond_the_bracket_beside_a_failed_fit(flip):
    """The crossing lies in the step next to the minimum, on whose other side the
    fit failed: the third point is the one beyond the bracket, and the bound of
    ``4 (x - 1)^2`` is exact at ``1 + sqrt(1.92) / 2`` (mirrored: ``4 - x``)."""
    from aquakin.integrate.profile import _interp_ci

    grid = np.arange(0.0, 5.0)
    delta_loss = np.array([np.nan, 0.0, 4.0, 16.0, 36.0])
    with pytest.warns(UserWarning, match="confidence bound is indeterminate"):
        lo, hi = _interp_ci(grid, delta_loss[::-1] if flip else delta_loss, delta=1.92)
    bound = 1.0 + np.sqrt(1.92) / 2.0
    assert (lo, hi) == ((pytest.approx(4.0 - bound, rel=1e-12), None) if flip else (None, pytest.approx(bound, rel=1e-12)))


@pytest.mark.parametrize("flip", [False, True])
def test_interp_ci_measures_from_a_minimum_at_the_edge_of_the_grid(flip):
    """The profile ``(x + 0.5)^2`` still falls at the edge, 0, so the rise is
    measured from its value there: 0.25 + 1.92 is reached at
    ``sqrt(2.17) - 0.5`` (mirrored: ``4 - x``), and the other side is open."""
    from aquakin.integrate.profile import _interp_ci

    grid = np.arange(0.0, 5.0)
    delta_loss = (grid + 0.5) ** 2 - 0.25
    lo, hi = _interp_ci(grid, delta_loss[::-1] if flip else delta_loss, delta=1.92)
    bound = np.sqrt(2.17) - 0.5
    assert (lo, hi) == ((pytest.approx(4.0 - bound, rel=1e-12), None) if flip else (None, pytest.approx(bound, rel=1e-12)))


def test_interp_ci_measures_from_the_grid_when_the_vertex_is_a_threshold_below():
    """A grid so coarse that the parabola through the lowest point puts the
    minimum more than the threshold below it cannot place the minimum: the
    threshold is then measured from the grid minimum, so the interval does not
    collapse to open."""
    from aquakin.integrate.profile import _interp_ci

    grid = np.arange(0.0, 3.0)
    delta_loss = np.array([100.0, 0.0, 1e-4])  # vertex 12.5 below the middle point
    lo, hi = _interp_ci(grid, delta_loss, delta=1.92)
    assert hi is None  # never crosses on the upper side
    # The crossing on the parabola through all three points, at level 1.92.
    a, b, c = np.polyfit(grid, delta_loss, 2)
    assert lo == pytest.approx((-b - np.sqrt(b * b - 4 * a * (c - 1.92))) / (2 * a), rel=1e-10)


def test_interp_ci_nan_in_crossing_region_warns_and_is_open():
    """A failed inner fit (NaN) between the minimum and the lower edge blocks
    that side: it returns None but WARNS, so it is not silently read as
    non-identifiability."""
    from aquakin.integrate.profile import _interp_ci

    grid = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    delta_loss = np.array([4.0, np.nan, 0.0, 1.0, 4.0])  # NaN on the lower side
    with pytest.warns(UserWarning, match="lower confidence bound is indeterminate"):
        lo, hi = _interp_ci(grid, delta_loss, delta=1.92)
    assert lo is None  # blocked by the NaN
    assert hi is not None  # upper side is clean


def test_interp_ci_genuinely_open_does_not_warn():
    """A flat profile that never crosses the threshold is genuinely open and
    must NOT warn (no NaNs in the way)."""
    from aquakin.integrate.profile import _interp_ci

    grid = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    delta_loss = np.array([0.0, 0.0, 0.0, 0.0, 0.0])  # below delta everywhere
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lo, hi = _interp_ci(grid, delta_loss, delta=1.92)
    assert lo is None and hi is None


def test_profile_all_failed_returns_unidentified(simple_model, monkeypatch):
    """If every inner fit fails, the profile is all-NaN: return a clean
    'unidentified' result (mle=nan, open CI) rather than raising on nanmin/
    nanargmin of an all-NaN array. Each failure must also surface as a warning
    carrying the exception type."""
    from aquakin.integrate import profile as profile_mod

    def _always_fail(*args, **kwargs):
        raise StepBudgetError("inner fit blew up")

    monkeypatch.setattr(profile_mod, "calibrate", _always_fail)
    reactor = aquakin.BatchReactor(simple_model, aquakin.SpatialConditions.uniform(1, T=293.15))
    grid = np.linspace(0.1, 0.4, 5)
    with pytest.warns(UserWarning, match="inner fit failed.*StepBudgetError"):
        pr = aquakin.profile_likelihood(
            reactor,
            jnp.asarray([1.0, 0.0]),
            jnp.asarray([0.0, 0.5]),
            jnp.asarray([0.0, 1.0]),
            ["A_to_B.k"],
            grid=grid,
            profile_ic="A",
            observed_species=["B"],
            optimizer=OptimizerConfig(n_starts=2),
        )
    assert np.isnan(pr.mle)
    assert pr.ci == (None, None)
    assert np.all(np.isnan(pr.loss))
    assert np.all(np.isnan(pr.delta_loss))
    assert all(f is None for f in pr.fits)


def test_profile_multibatch_rejected(simple_model):
    reactor = aquakin.BatchReactor(simple_model, aquakin.SpatialConditions.uniform(1, T=293.15))
    C0 = jnp.asarray([1.0, 0.0])
    with pytest.raises(NotImplementedError, match="single batch"):
        aquakin.profile_likelihood(
            reactor,
            [C0, C0],
            [jnp.asarray([0.0, 0.5])] * 2,
            [jnp.asarray([0.0, 1.0])] * 2,
            ["A_to_B.k"],
            grid=[0.1, 0.2],
            profile_ic="A",
            observed_species=["B"],
        )


def test_profile_compiled_cache_matches_uncached(growth_setup):
    """The grid sweep shares one compiled objective across points (calibrate's
    ``_SweepPoint.compiled_cache``, with the pinned value / warm start threaded as runtime
    arguments). The cached sweep must give bit-identical losses to calling
    ``calibrate`` per point with no shared cache, and the shared cache must be
    *reused* -- a second structurally identical fit adds no new compiled entry.
    """
    net, reactor, C0, t, obs, sig = growth_setup
    grid = np.linspace(0.4, 1.6, 3)
    common = dict(
        observed_species=["S", "X"], loss="mse", optimizer=OptimizerConfig(method="gauss_newton")
    )

    pr = aquakin.profile_likelihood(
        reactor,
        C0,
        obs,
        t,
        ["mu", "Y"],
        grid=grid,
        profile_param="Y",
        sweep=aquakin.SweepConfig(warm_start=False, polish=False),
        **common,
    )

    # Uncached reference: one calibrate per grid point, each compiling fresh.
    ref = []
    for v in grid:
        init_p = net.default_parameters().at[net.param_index["Y"]].set(v)
        c = aquakin.calibrate(
            reactor,
            C0,
            obs,
            t,
            ["mu"],
            initial_params=init_p,
            laplace=False,
            **common,
        )
        ref.append(c.loss)
    # Bit-identical: the cache only reuses the compiled program, not the maths.
    assert np.array_equal(pr.loss, np.asarray(ref))

    # A shared cache is reused: the second fit (different pinned value) must not
    # grow the entry count -- it hits the compiled program the first one built.
    shared: dict = {}
    p0 = net.default_parameters().at[net.param_index["Y"]].set(0.5)
    p1 = net.default_parameters().at[net.param_index["Y"]].set(1.5)
    aquakin.calibrate(
        reactor,
        C0,
        obs,
        t,
        ["mu"],
        initial_params=p0,
        laplace=False,
        _sweep_point=_SweepPoint(shared),
        **common,
    )
    n_after_first = len(shared)
    aquakin.calibrate(
        reactor,
        C0,
        obs,
        t,
        ["mu"],
        initial_params=p1,
        laplace=False,
        _sweep_point=_SweepPoint(shared),
        **common,
    )
    assert n_after_first > 0
    assert len(shared) == n_after_first


@pytest.mark.parametrize(
    "opt, msg",
    [
        (OptimizerConfig(starts=[{"A_to_B.k": 0.2}], n_starts=3), "not both"),
        (OptimizerConfig(starts=[]), "at least one start"),
        (OptimizerConfig(n_starts=0), r"n_starts must be >= 1; got 0"),
    ],
)
def test_profile_rejects_bad_start_list_up_front(simple_model, opt, msg):
    """An invalid start list raises before any grid point is fitted, instead
    of failing every inner fit and returning a profile of gaps."""
    reactor = aquakin.BatchReactor(simple_model, aquakin.SpatialConditions.uniform(1, T=293.15))
    with pytest.raises(ValueError, match=msg):
        aquakin.profile_likelihood(
            reactor,
            jnp.array([1.0, 0.0]),
            jnp.array([0.0, 0.5]),
            jnp.array([0.0, 1.0]),
            ["A_to_B.k"],
            grid=[0.1, 0.2],
            profile_ic="A",
            observed_species=["B"],
            optimizer=opt,
        )


def test_profile_vector_start_list_is_reproducible(growth_setup):
    """Full-vector starts seed the cold fits with their profiled entry ignored
    (the grid value is pinned), so they give the same profile as the matching
    dict starts, and a repeat run gives an identical profile. The dict starts
    name the profiled parameter too: it is dropped (pinned), instead of
    failing every inner fit."""
    net, reactor, C0, t, obs, sig = growth_setup
    p = net.default_parameters()
    i_mu, i_y = net.param_index["mu"], net.param_index["Y"]
    vec = [p.at[i_mu].set(50.0).at[i_y].set(y) for y in (0.4, 0.6)]
    dicts = [{"mu": 50.0, "Y": y} for y in (0.4, 0.6)]

    def run(starts):
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)  # an inner-fit failure warns
            return aquakin.profile_likelihood(
                reactor,
                C0,
                obs,
                t,
                ["mu", "Y"],
                grid=np.linspace(0.9, 1.1, 3),
                profile_param="mu",
                observed_species=["S", "X"],
                loss="nll",
                sigma=jnp.asarray(sig),
                optimizer=OptimizerConfig(method="gauss_newton", starts=starts),
                sweep=aquakin.SweepConfig(polish=False),
            )

    a, b, d = run(vec), run(vec), run(dicts)
    assert np.all(np.isfinite(a.loss))
    np.testing.assert_array_equal(a.loss, b.loss)
    np.testing.assert_allclose(a.loss, d.loss, rtol=1e-8)


def test_profile_warm_start_keeps_free_ic_prior_centre(simple_model):
    """A warm-started point starts its free pools from the neighbour's fit but
    keeps the measured C0 as the prior centre, so its loss matches an
    independent (cold) fit at the same grid value."""
    reactor = aquakin.BatchReactor(simple_model, aquakin.SpatialConditions.uniform(1, T=293.15))
    t = jnp.linspace(0.5, 10.0, 20)
    params = simple_model.default_parameters().at[0].set(0.25)
    obs = reactor.solve(jnp.asarray([1.3, 0.0]), params=params, t_span=(0.0, 10.0), t_eval=t)
    kw = dict(
        grid=np.array([0.001, 0.002, 0.004]),
        profile_ic="B",
        observed_species=["B"],
        loss="nll",
        sigma=0.01,
        # A tight prior on A0, centred on the measured (wrong) value 1.0.
        free_ic=aquakin.FreeICConfig(["A"], prior_log_std=0.05),
        optimizer=OptimizerConfig(n_starts=1),
    )
    args = (reactor, jnp.asarray([1.0, 0.0]), obs.C_named("B"), t, ["A_to_B.k"])
    warm = aquakin.profile_likelihood(
        *args, sweep=aquakin.SweepConfig(warm_start=True, anchor=0.004, polish=False), **kw
    )
    cold = aquakin.profile_likelihood(
        *args, sweep=aquakin.SweepConfig(warm_start=False, polish=False), **kw
    )
    np.testing.assert_allclose(warm.loss, cold.loss, rtol=1e-6)


@pytest.mark.parametrize("with_starts", [False, True], ids=["one_start", "start_list"])
def test_profile_ic_with_and_without_start_list(simple_model, with_starts):
    """An initial-condition profile finds the truth from the default start or
    from a start list of dict and full-vector starts seeding the cold fit
    (fast-gate coverage of both paths; the growth-model tests above run only in
    the slow suite). Dict starts keep all their entries, since only a profiled
    *parameter* is dropped from them."""
    reactor = aquakin.BatchReactor(simple_model, aquakin.SpatialConditions.uniform(1, T=293.15))
    C0 = jnp.array([1.0, 0.0])
    t = jnp.linspace(0.5, 10.0, 10)
    truth = simple_model.default_parameters().at[0].set(0.25)
    obs = reactor.solve(C0, params=truth, t_span=(0.0, 10.0), t_eval=t).C_named("B")
    vec = simple_model.default_parameters().at[0].set(0.05)
    opt = OptimizerConfig(starts=[{"A_to_B.k": 2.0}, vec]) if with_starts else OptimizerConfig()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # an inner-fit failure warns
        pr = aquakin.profile_likelihood(
            reactor,
            C0,
            obs,
            t,
            ["A_to_B.k"],
            grid=[0.9, 1.0, 1.1],
            profile_ic="A",
            observed_species=["B"],
            loss="nll",
            sigma=0.01,
            optimizer=opt,
            sweep=aquakin.SweepConfig(polish=False),
        )
    assert all(f is not None for f in pr.fits)
    assert np.all(np.isfinite(pr.loss))
    # The profile bottoms out at the true initial A with the true rate.
    i_min = int(np.argmin(pr.loss))
    assert pr.grid[i_min] == pytest.approx(1.0)
    assert pr.fits[i_min].params_named["A_to_B.k"] == pytest.approx(0.25, rel=1e-3)


def test_profile_forwards_the_calibrate_options(simple_model, monkeypatch):
    """``time_unit`` and ``diff`` (which carries ``check_finite``) reach every
    inner ``calibrate``, as they reach ``Plant.calibrate`` from the plant
    profile; ``laplace`` is refused, the inner fits running without one."""
    import aquakin.integrate.profile as profile_mod

    seen = []

    def _stub(*args, **kw):
        seen.append(kw)
        raise StepBudgetError("stub")  # a failed solve: every grid point is fitted

    monkeypatch.setattr(profile_mod, "calibrate", _stub)
    reactor = aquakin.BatchReactor(simple_model, aquakin.SpatialConditions.uniform(1, T=293.15))
    args = (jnp.array([1.0, 0.0]), jnp.array([0.0, 0.5]), jnp.array([0.0, 1.0]), ["A_to_B.k"])
    kw = dict(grid=[0.1, 0.2], profile_ic="A", observed_species=["B"])
    diff = aquakin.DifferentiationConfig(method="stable", check_finite=False)
    with pytest.warns(UserWarning, match="inner fit failed"):
        aquakin.profile_likelihood(reactor, *args, time_unit="h", diff=diff, **kw)
    assert len(seen) == 2
    assert all(c["time_unit"] == "h" and c["diff"] is diff for c in seen)
    with pytest.raises(TypeError, match="laplace=False"):
        aquakin.profile_likelihood(reactor, *args, laplace=True, **kw)
    # A keyword no inner fit takes is refused before any fit runs, naming it
    # with the closest real keyword, rather than failing every grid point.
    seen.clear()
    with pytest.raises(TypeError, match=r"'time_units'.*Did you mean: time_unit\?"):
        aquakin.profile_likelihood(reactor, *args, time_units="h", **kw)
    with pytest.raises(TypeError, match=r"'_sweep_point'"):
        aquakin.profile_likelihood(reactor, *args, _sweep_point=_SweepPoint({}), **kw)
    assert seen == []


def test_profile_sweep_settings_moved_into_sweep_config(simple_model, monkeypatch):
    """A sweep setting passed as a keyword is refused up front, pointing at
    ``sweep=SweepConfig(...)``; following that advice runs the sweep it names.
    The default sweep warm-starts every point but the anchor from a
    neighbour's fit; ``SweepConfig(warm_start=False)`` fits every point cold."""
    from types import SimpleNamespace

    import aquakin.integrate.profile as profile_mod

    seen = []

    def _stub(*args, **kw):
        seen.append(kw)
        # A fit whose pools, when it warm-starts a neighbour, mark that start.
        return SimpleNamespace(loss=0.0, params=kw["initial_params"], C0_fitted=["neighbour"])

    monkeypatch.setattr(profile_mod, "calibrate", _stub)
    reactor = aquakin.BatchReactor(simple_model, aquakin.SpatialConditions.uniform(1, T=293.15))
    args = (jnp.array([1.0, 0.0]), jnp.array([0.0, 0.5]), jnp.array([0.0, 1.0]), ["A_to_B.k"])
    kw = dict(grid=[0.1, 0.2, 0.3], profile_ic="A", observed_species=["B"])
    with pytest.raises(TypeError, match=r"sweep=aquakin\.SweepConfig\(warm_start=\.\.\., polish"):
        aquakin.profile_likelihood(reactor, *args, warm_start=False, polish=False, **kw)
    assert seen == []

    aquakin.profile_likelihood(reactor, *args, **kw)
    assert [c["_sweep_point"].ic_start for c in seen] == [None, ["neighbour"], ["neighbour"]]
    seen.clear()
    aquakin.profile_likelihood(
        reactor, *args, sweep=aquakin.SweepConfig(warm_start=False, polish=False), **kw
    )
    assert [c["_sweep_point"].ic_start for c in seen] == [None, None, None]


def test_profile_progress_counts_points_and_a_cancel_is_not_a_gap(simple_model, monkeypatch):
    """The reactor profile reports each grid point and forwards each inner fit's
    reports under its label; a Cancelled raised at a point ends the sweep instead
    of becoming a gap."""
    from types import SimpleNamespace

    import aquakin.integrate.profile as profile_mod

    def _stub(*args, **kw):
        kw["progress"](aquakin.Progress("fit", 1, None, "start 1 of 1, evaluation 1"))
        return SimpleNamespace(loss=0.0, params=kw["initial_params"], C0_fitted=None)

    monkeypatch.setattr(profile_mod, "calibrate", _stub)
    reactor = aquakin.BatchReactor(simple_model, aquakin.SpatialConditions.uniform(1, T=293.15))
    args = (jnp.array([1.0, 0.0]), jnp.array([0.0, 0.5]), jnp.array([0.0, 1.0]), ["A_to_B.k"])
    kw = dict(
        grid=[0.1, 0.2, 0.3],
        profile_ic="A",
        observed_species=["B"],
        sweep=aquakin.SweepConfig(polish=False),
    )
    seen = []
    aquakin.profile_likelihood(reactor, *args, progress=seen.append, **kw)
    assert [(p.stage, p.done, p.total) for p in seen] == [
        ("profile", i, 3) for i in (0, 0, 1, 1, 2, 2)
    ]
    # The sweep starts at the anchor (the middle point) and walks outward.
    assert [p.message for p in seen[::2]] == [f"A = {v:g}" for v in (0.2, 0.3, 0.1)]
    assert seen[1].message == "A = 0.2: start 1 of 1, evaluation 1"

    def cancel_second(p):
        if p.done == 1:
            raise aquakin.Cancelled()

    with pytest.raises(aquakin.Cancelled, match=r"^$"):  # Cancelled carries no message
        aquakin.profile_likelihood(reactor, *args, progress=cancel_second, **kw)
