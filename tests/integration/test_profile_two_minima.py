"""A profile likelihood on a fit with two separate minima (#2259).

Two pools, one fast and one slow, form one measured product. Exchanging their
roles gives a second fit, as good as the first, that never merges with it. The
profile of the initial pool ``S`` is the lower of the two at each value; its
reference is the closed form, fitted by SciPy from starts on both sides.
"""

import re
import warnings
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import least_squares

import aquakin
from aquakin import FreeICConfig, OptimizerConfig
from aquakin.integrate.profile import SweepConfig, _beyond_interval, _interp_ci

MODEL = """
model: {name: pools, version: "1.0", description: "Two pools form one measured product."}
species:
  - {name: S, units: g/m3, default_concentration: 0.5}
  - {name: X, units: g/m3, default_concentration: 0.5}
  - {name: P, units: g/m3, default_concentration: 0.0}
reactions:
  - name: one
    rate: "kS * [S]"
    parameters: {kS: {value: 0.5, units: "1/d", bounds: [0.005, 20.0], transform: positive_log}}
    stoichiometry: {S: -1, P: 1}
  - name: two
    rate: "kX * [X]"
    parameters: {kX: {value: 0.1, units: "1/d", bounds: [0.005, 20.0], transform: positive_log}}
    stoichiometry: {X: -1, P: 1}
"""
SIGMA = 0.02
T_OBS = np.array([0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 18.0, 26.0, 36.0])
GRID = np.linspace(0.1, 0.85, 11)
BOTH = [{"one.kS": 0.5, "two.kX": 0.1}, {"one.kS": 0.1, "two.kX": 0.5}]


def _product(s, x, ks, kx):
    return s * (1.0 - np.exp(-ks * T_OBS)) + x * (1.0 - np.exp(-kx * T_OBS))


OBS = _product(0.4, 0.6, 0.6, 0.12) + SIGMA * np.random.default_rng(1).normal(size=T_OBS.size)


def _lowest(s):
    """The lowest misfit with ``S`` held at ``s``, from a start on either side."""
    low, high = np.log([0.005, 0.005, 0.01]), np.log([20.0, 20.0, 10.0])

    def residual(q):
        ks, kx, x = np.exp(q)
        return (_product(s, x, ks, kx) - OBS) / SIGMA

    starts = ((1.0, 0.1, 0.5), (0.1, 1.0, 0.5), (3.0, 0.05, 0.7), (0.05, 3.0, 0.3))
    return min(least_squares(residual, np.log(q), bounds=(low, high)).cost for q in starts)


@pytest.fixture(scope="module")
def reactor(tmp_path_factory):
    path = tmp_path_factory.mktemp("models") / "pools.yaml"
    path.write_text(MODEL)
    return aquakin.BatchReactor(
        aquakin.load_model_from_file(path), aquakin.SpatialConditions.uniform(1)
    )


@pytest.mark.parametrize("warm_start", [True, False])
def test_the_starts_given_are_tried_at_every_grid_point(reactor, warm_start):
    """With a start for each solution the profile is the lower of the two at every
    point, and its interval holds both, whichever way the grid is swept."""
    prof = aquakin.profile_likelihood(
        reactor, jnp.array([0.5, 0.5, 0.0]), jnp.array(OBS), T_OBS, ["one.kS", "two.kX"],
        grid=GRID, profile_ic="S", free_ic=FreeICConfig(["X"], bounds=(0.01, 10.0)),
        observed_species=["P"], loss="nll", sigma=SIGMA, priors=None,
        optimizer=OptimizerConfig(starts=BOTH), sweep=SweepConfig(warm_start=warm_start),
    )  # fmt: skip
    rise = np.array([_lowest(s) for s in GRID])
    rise -= rise.min()
    np.testing.assert_allclose(prof.delta_loss, rise, atol=0.02)
    assert prof.ci == pytest.approx(_interp_ci(GRID, rise, 1.92), rel=1e-2)
    assert prof.ci[0] < 0.4 < 0.65 < 0.75 < prof.ci[1]


# --- Two separate ranges of values that fit (#2267) ----------------------------


def _fits(converged):
    return [SimpleNamespace(converged=bool(c)) for c in converged]


def _beyond(rise, converged=None, grid=None):
    rise = np.array(rise, dtype=float)
    grid = np.arange(1.0, len(rise) + 1.0) if grid is None else grid
    fits = _fits(np.ones(len(rise)) if converged is None else converged)
    fits = [None if np.isnan(d) else fit for d, fit in zip(rise, fits, strict=True)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # a failed fit's own warning is not under test
        ci = _interp_ci(grid, rise, 1.92)
    return ci, *_beyond_interval(grid, rise, 1.92, ci, fits)


@pytest.mark.parametrize("flip", [False, True])
def test_the_regions_outside_the_interval_are_found_on_either_side(flip):
    rise = [1.0, 0.1, 4.0, 5.0, 1.0, 0.0, 1.0, 5.0, 1.5, 6.0]
    ci, regions, cuts = _beyond(rise[::-1] if flip else rise)
    assert cuts == []
    assert ci[0] is not None and ci[1] is not None
    assert regions == ([(2.0, 2.0), (9.0, 10.0)] if flip else [(1.0, 2.0), (9.0, 9.0)])


def test_one_region_has_no_others():
    assert _beyond([5.0, 2.0, 0.5, 0.0, 0.5, 2.0, 5.0])[1:] == ([], [])
    assert _beyond([1.0, 0.5, 0.0, 0.5, 1.0]) == ((None, None), [], [])


def test_the_regions_are_measured_from_the_minimum_between_the_grid_points():
    """The vertex of the lowest cell lies 0.125 below the grid, so a point 1.85 above the
    lowest grid point is over the threshold and is no region of its own."""
    ci, regions, _ = _beyond([1.85, 6.0, 1.0, 0.0, 0.0, 1.0, 6.0])
    assert ci[0] is not None
    assert regions == []


@pytest.mark.parametrize("flip", [False, True])
def test_an_unfinished_fit_cuts_a_region_and_does_not_make_a_second(flip):
    """A fit that stopped early is too high, and can cut one region in two; the same
    rise from a fit that converged is a real one."""
    way = -1 if flip else 1
    grid = np.arange(1.0, 9.0)[::way]
    rise = [5.0, 1.0, 0.0, 0.5, 4.0, 1.0, 5.0, 5.0]
    unfinished = [True, True, True, True, False, True, True, True]
    assert _beyond(rise[::way], unfinished[::way])[1:] == ([], [grid[4]])
    assert _beyond(rise[::way])[1:] == ([(grid[5], grid[5])], [])
    # A converged rise further out separates what lies past it.
    assert _beyond([*rise[:7], 1.0][::way], unfinished[::way])[1:] == (
        [(grid[7], grid[7])],
        [grid[4]],
    )
    # An unfinished fit with nothing below the threshold beyond it cuts nothing.
    assert _beyond(rise[::way], [*unfinished[:7], False][::way])[1:] == ([], [grid[4]])


def test_a_failed_fit_does_not_make_a_second_region():
    """A gap hides whether the profile rises there: that side of the interval is open."""
    ci, regions, cuts = _beyond([5.0, 1.0, 0.0, np.nan, 5.0, 1.0])
    assert ci[1] is None and regions == cuts == []
    # Past a bound, a gap leaves what the converged rise before it decided.
    assert _beyond([5.0, 1.0, 0.0, 1.0, 5.0, np.nan, 1.0])[1] == [(7.0, 7.0)]


def _lowest_at_rate(ks):
    """The lowest misfit with the rate ``kS`` held at ``ks``, from starts on both sides."""
    low, high = np.log([0.005, 0.01, 0.01]), np.log([20.0, 10.0, 10.0])

    def residual(q):
        kx, s, x = np.exp(q)
        return (_product(s, x, ks, kx) - OBS) / SIGMA

    starts = ((0.1, 0.4, 0.6), (0.7, 0.6, 0.4), (1.0, 0.2, 0.8), (0.05, 0.8, 0.2), (3.0, 0.9, 0.1))
    return min(least_squares(residual, np.log(q), bounds=(low, high)).cost for q in starts)


@pytest.mark.parametrize(
    "grid, covers", [(np.geomspace(0.06, 2.0, 9), "fast"), (np.geomspace(0.08, 3.0, 9), "slow")]
)
def test_a_profile_with_two_ranges_warns_once_and_names_the_other(reactor, grid, covers):
    """Exchanging the pools makes the rate ``kS`` the fast one or the slow one. Both
    fit, and which of the two the interval covers depends on the grid."""
    rise = np.array([_lowest_at_rate(ks) for ks in grid])
    rise -= rise.min()
    slow, fast = grid < 0.25, grid > 0.25
    other = grid[(slow if covers == "fast" else fast) & (rise < 1.92)]
    pools = FreeICConfig(["S", "X"], bounds=(0.01, 10.0))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        prof = aquakin.profile_likelihood(
            reactor, jnp.array([0.5, 0.5, 0.0]), jnp.array(OBS), T_OBS, ["one.kS", "two.kX"],
            grid=grid, profile_param="one.kS", free_ic=pools,
            observed_species=["P"], loss="nll", sigma=SIGMA, priors=None,
            optimizer=OptimizerConfig(starts=BOTH),
        )  # fmt: skip
    np.testing.assert_allclose(prof.delta_loss, rise, atol=0.02)
    ours = [w for w in caught if "also fit" in str(w.message)]
    assert len(ours) == 1 and ours[0].category is RuntimeWarning
    assert ours[0].filename == __file__
    assert f"grid values {other[0]:.6g} to {other[-1]:.6g} too" in str(ours[0].message)
    # The bounds of the region the interval does cover, on that profile.
    assert (prof.ci[0] or 0.0, prof.ci[1]) == (
        pytest.approx(0.40, abs=0.01) if covers == "fast" else 0.0,
        pytest.approx(1.91 if covers == "fast" else 0.18, abs=0.02),
    )


def test_a_profile_cut_short_by_unfinished_fits_names_them(reactor):
    """Fits stopped after a few iterations leave a rise inside the one region of a
    profile. The warning names them, and following it gives the whole interval."""
    grid = np.geomspace(0.3, 3.0, 25)

    def profile(max_iter):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            prof = aquakin.profile_likelihood(
                reactor, jnp.array([0.5, 0.5, 0.0]), jnp.array(OBS), T_OBS, ["one.kS", "two.kX"],
                grid=grid, profile_param="one.kS",
                free_ic=FreeICConfig(["S", "X"], bounds=(0.01, 10.0)),
                observed_species=["P"], loss="nll", sigma=SIGMA, priors=None,
                optimizer=OptimizerConfig(max_iter=max_iter), sweep=SweepConfig(polish=False),
            )  # fmt: skip
        return prof, [w for w in caught if "too narrow" in str(w.message)]

    whole, quiet = profile(500)
    cut, said = profile(4)
    assert not quiet and len(said) == 1
    assert said[0].category is RuntimeWarning and said[0].filename == __file__
    named = re.search(r"grid values (.*), and the", str(said[0].message)).group(1)
    points = [int(np.argmin(np.abs(grid - float(value)))) for value in named.split(", ")]
    assert points and not any(cut.fits[i].converged for i in points)
    assert all(cut.delta_loss[i] > 1.92 for i in points)
    assert all(whole.delta_loss[i] < 1.92 for i in points)
    assert "max_iter" in str(said[0].message) and "gauss_newton" in str(said[0].message)
    assert (cut.ci[1] or 9.0) - (cut.ci[0] or 0.0) < (whole.ci[1] or 9.0) - (whole.ci[0] or 0.0)
