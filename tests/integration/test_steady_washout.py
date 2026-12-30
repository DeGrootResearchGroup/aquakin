"""The steady-state kernel finds a growing population's operating point, and
never reports the unstable washout root as converged.

The chemostat ``dS/dt = D (S0 - S) - mu X / Y``, ``dX/dt = (mu - D) X`` with
``mu = mumax S / (Ks + S)`` has the stable operating point
``S* = Ks D / (mumax - D)``, ``X* = Y (S0 - S*)`` and the unstable washout root
``S = S0``, ``X = 0``, whose growth rate is ``mu(S0) - D > 0``. The
pseudo-transient iteration once took a time step in proportion to each state's
size, in the state's own unit, so a small biomass, or the same biomass in
kg/m3, had its growth reversed by the backward-Euler step and landed on
washout, reported converged.
"""
import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.integrate.steady import ptc_forward, solve_steady_state
from tests.conftest import FIXTURES

D, S0, MUMAX, KS, Y = 0.5, 100.0, 2.0, 10.0, 0.5  # g/m3 and 1/d
S_STAR = KS * D / (MUMAX - D)  # 3.333 g/m3
X_STAR = Y * (S0 - S_STAR)  # 48.333 g/m3
WASHOUT_GROWTH = MUMAX * S0 / (KS + S0) - D  # 1.318 /d


def _chemostat(scale):
    """The chemostat with concentrations in (g/m3) * ``scale``."""

    def rhs(y, p):
        S, X = y[0] / scale, y[1] / scale
        mu = MUMAX * S / (KS + S)
        return jnp.array([D * (S0 - S) - mu * X / Y, (mu - D) * X]) * scale

    return rhs


@pytest.mark.parametrize("scale", [1.0, 1e-3, 1e3], ids=["g_m3", "kg_m3", "mg_m3"])
@pytest.mark.parametrize("x0", [10.0, 0.01, 0.001])
def test_chemostat_reaches_its_operating_point_in_any_unit(scale, x0):
    """From a seeded biomass 20% to 2e-5 of the steady one, in g/m3, kg/m3 and
    mg/m3, the solve converges to the closed-form operating point (it returned
    washout for g/m3 at 0.01 and below, and for kg/m3 from every start)."""
    y0 = jnp.array([S0, x0]) * scale
    res = solve_steady_state(_chemostat(scale), None, y0)
    assert bool(res.converged)
    # The scaled residual is at most tol = 1e-6 (1/d) and the slowest decay
    # rate at the root is D = 0.5 /d, so each state is within ~2e-6 relative.
    np.testing.assert_allclose(np.asarray(res.state) / scale, [S_STAR, X_STAR], rtol=1e-5)


def test_root_growth_rate_is_the_washout_eigenvalue():
    """At washout the Jacobian is upper triangular, ``[[-D, -mu(S0)/Y], [0,
    mu(S0) - D]]``, so its largest eigenvalue is ``mu(S0) - D``; at the
    operating point every eigenvalue is negative."""
    from aquakin.integrate.steady import root_growth_rate

    rhs = _chemostat(1.0)
    washout = jnp.array([S0, 1e-9])
    J = jax.jacfwd(lambda y: rhs(y, None))(washout)
    growth = float(root_growth_rate(J, washout, 1e-4))
    assert growth == pytest.approx(WASHOUT_GROWTH, rel=1e-6)
    star = jnp.array([S_STAR, X_STAR])
    J = jax.jacfwd(lambda y: rhs(y, None))(star)
    assert float(root_growth_rate(J, star, 1e-4)) < 0.0


def test_a_start_at_washout_is_not_reported_converged():
    """A start on the washout root meets the residual test at once (the
    biomass's rate, ~1e-11, over its floor of 1e-6 of the substrate's 100 is
    ~1e-7); the root is unstable, so it is not a steady state the dynamics
    reach and ``converged`` is False."""
    res = ptc_forward(_chemostat(1.0), None, jnp.array([S0, 1e-11]))
    _, residual, iterations, converged = res
    assert float(residual) <= 1e-6
    assert int(iterations) == 0
    assert not bool(converged)


@pytest.mark.parametrize("x", [0.0, 1e-37])
def test_an_absent_biomass_is_a_converged_steady_state(x):
    """A biomass that is zero, or numerically zero (below the rounding error
    of its floor, 1e-6 of the substrate's 100), stays absent, so ``S = S0`` is
    the steady state from that start: the rate at which an absent biomass
    would grow if seeded does not make it unstable. 1e-11, far above that
    rounding error, is present, and the same root is then unstable."""
    from aquakin.integrate.steady import root_growth_rate

    rhs = _chemostat(1.0)
    root = jnp.array([S0, x])
    _, _, _, converged = ptc_forward(rhs, None, root)
    assert bool(converged)
    J = jax.jacfwd(lambda y: rhs(y, None))(root)
    # Only the substrate's eigenvalue -D is left.
    assert float(root_growth_rate(J, root, 1e-4)) == pytest.approx(-D, rel=1e-12)
    present = jnp.array([S0, 1e-11])
    J = jax.jacfwd(lambda y: rhs(y, None))(present)
    assert float(root_growth_rate(J, present, 1e-4)) == pytest.approx(WASHOUT_GROWTH, rel=1e-6)


def _two_cells(y, p):
    """The chemostat as two well-mixed cells in series with an exchange flow
    ``E = 5`` between them: each cell's biomass diagonal is ``mu - D - E < 0``,
    while the pair's washout mode still grows."""
    E = 5.0
    S1, X1, S2, X2 = y
    g1, g2 = MUMAX * S1 / (KS + S1), MUMAX * S2 / (KS + S2)
    return jnp.array([
        D * (S0 - S1) + E * (S2 - S1) - g1 * X1 / Y,
        -D * X1 + E * (X2 - X1) + g1 * X1,
        (D + E) * (S1 - S2) - g2 * X2 / Y,
        (D + E) * (X1 - X2) + g2 * X2,
    ])


def _in_time(rhs, y0, t1):
    """Where the dynamics are after ``t1`` days, from a tight implicit solve."""
    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(lambda t, y, args: rhs(y, None)), diffrax.Kvaerno5(), 0.0, t1, 1e-3, y0,
        stepsize_controller=diffrax.PIDController(rtol=1e-9, atol=1e-12), max_steps=100_000)
    return np.asarray(sol.ys[-1])


@pytest.mark.parametrize("seed", [10.0, 0.01])
def test_a_growth_spread_over_cells_is_followed_to_the_operating_point(seed):
    """Where the growth is a collective mode, not a diagonal entry, the search still
    follows it: from a large and from a small seed it ends where the dynamics do, with
    about 49 g/m3 of biomass (from the small one it used to land on washout)."""
    y0 = jnp.array([S0, seed, S0, seed])
    y, _, _, converged = ptc_forward(_two_cells, None, y0)
    assert bool(converged)
    np.testing.assert_allclose(np.asarray(y), _in_time(_two_cells, y0, 200.0), rtol=1e-6)
    assert float(y[1]) > 40.0


@pytest.mark.parametrize("cin", [1e-5, 1e-6, 1e-7])
def test_default_floor_is_relative_for_a_small_state(cin):
    """``dy/dt = D (cin - y) - k y`` with ``D = k = 1`` has ``y* = cin / 2``.
    The default floor is the start's own scale, so a state near 1e-6 is solved
    to the relative tolerance (a floor of 1 returned the start, or a value 4%
    off, as converged)."""

    def rhs(y, p):
        return 1.0 * (p - y) - 1.0 * y

    for y0 in (jnp.array([0.0]), jnp.array([cin])):
        res = solve_steady_state(rhs, jnp.asarray(cin), y0)
        assert bool(res.converged)
        # A scaled residual below tol = 1e-6 at decay rate 2 bounds the
        # relative error by 5e-7.
        np.testing.assert_allclose(float(res.state[0]), cin / 2, rtol=1e-6)


def test_continuation_default_floor_is_relative_for_a_small_state():
    """Natural-parameter continuation's corrector takes the known state's own
    scale as its floor. On ``dy/dt = p - y (1 + y / c)``, ``c = 1e-7``, whose
    root is ``c (sqrt(1 + 4 p / c) - 1) / 2``, continuing from ``p = 1e-7`` to
    ``1e-6`` lands on the root (a floor of 1 accepted the Euler predictor, 11%
    off, as converged)."""
    from aquakin.integrate.steady import continuation_solve

    c = 1e-7

    def rhs(y, p):
        return p - y * (1.0 + y / c)

    def root(p):
        return c * (np.sqrt(1.0 + 4.0 * p / c) - 1.0) / 2.0

    start = (rhs, jnp.array([1e-7]), jnp.array([root(1e-7)]), jnp.array([1e-6]))
    res = continuation_solve(*start)
    assert bool(res.converged)
    # A scaled residual below tol = 1e-6 at decay rate 1 + 2 y/c ~ 6 bounds
    # the relative error by ~2e-7.
    np.testing.assert_allclose(float(res.state[0]), root(1e-6), rtol=1e-6)
    # An explicit floor is honoured: with 1 the test is absolute, so the
    # corrector accepts each Euler predictor and the path ends ~11% off.
    absolute = continuation_solve(*start, scale_floor=1.0)
    assert abs(float(absolute.state[0]) / root(1e-6) - 1.0) > 0.05


@pytest.fixture(scope="module")
def chemostat_kg():
    """The Monod chemostat model with concentrations in kg/m3."""
    return aquakin.load_model_from_file(FIXTURES / "monod_chemostat_kg.yaml")


@pytest.mark.parametrize("x0", [10.0, 0.01])
def test_plant_chemostat_in_kg_m3_reaches_its_operating_point(chemostat_kg, x0):
    """``Plant.steady_state`` of a 100 m3 tank fed 50 m3/d (D = 0.5 /d) of
    S = 0.1 kg/m3, from a seeded biomass of 10 and 0.01 g/m3, reaches the
    operating point by PTC itself (it returned washout as converged)."""
    from aquakin.plant import CSTRUnit, Plant
    from aquakin.plant.influent import InfluentSeries

    plant = Plant("chemostat", time_unit="d")
    plant.add_unit(CSTRUnit(name="tank", model=chemostat_kg, volume=100.0,
                            input_port_names=["inlet"], conditions={"T": 293.15}))
    plant.add_influent("feed", InfluentSeries(
        t=jnp.asarray([0.0, 100.0]), Q=jnp.asarray([50.0, 50.0]),
        C=jnp.asarray([[0.1, 0.0], [0.1, 0.0]]), model=chemostat_kg), to="tank.inlet")
    ss = plant.steady_state(y0=jnp.asarray([0.1, x0 * 1e-3]))
    assert bool(ss.converged)
    assert ss.method == "ptc"
    np.testing.assert_allclose(np.asarray(ss.state) * 1e3, [S_STAR, X_STAR], rtol=1e-5)


def _two_cells_and_a_slow_state(y, p):
    """:func:`_two_cells` beside an uncoupled state ``z`` relaxing to 1 at
    0.01 /d, which keeps the iteration going after the biomass has washed out,
    as a plant's slow states do."""
    return jnp.concatenate([_two_cells(y[:4], p), jnp.array([0.01 * (1.0 - y[4])])])


def test_a_small_seed_beside_a_slow_state_is_followed_to_the_operating_point():
    """The search ends where the dynamics do, though ``z`` is still settling long after
    the biomass has grown (the step used to cut the biomass by a fixed factor each
    iteration meanwhile, to about 1e-24)."""
    y0 = jnp.array([S0, 0.01, S0, 0.01, 10.0])
    y, _, _, converged = ptc_forward(_two_cells_and_a_slow_state, None, y0)
    assert bool(converged)
    in_time = _in_time(_two_cells_and_a_slow_state, y0, 3000.0)
    np.testing.assert_allclose(np.asarray(y), in_time, rtol=1e-6)


def test_a_washed_out_population_is_left_above_zero():
    """Fed too fast (``D`` above ``mu(S0)``), the chemostat washes out. The biomass returned
    is far below the substrate but not exactly zero, from where it could not grow back in
    a search started from this state with a lower ``D``."""

    def rhs(y, D):
        S, X = y
        mu = 2.0 * S / (10.0 + S)
        return jnp.array([D * (S0 - S) - mu * X / 0.5, (mu - D) * X])

    y, _, _, converged = ptc_forward(rhs, 4.0, jnp.array([10.0, 40.0]))
    assert bool(converged)
    assert 0.0 < float(y[1]) < 1e-3
    back, _, _, converged = ptc_forward(rhs, 1.0, y)
    assert bool(converged)
    # S* = Ks D / (mumax - D) = 10 and X* = Y (S0 - S*) = 45.
    np.testing.assert_allclose(np.asarray(back), [10.0, 45.0], rtol=1e-6)


@pytest.mark.parametrize("scale", [1.0, 1e-3, 1e-6], ids=["g_m3", "kg_m3", "t_m3"])
def test_a_population_washed_out_many_times_is_still_present(scale):
    """Twelve searches at washout conditions, each from the last answer, in g/m3 and in
    units a thousand and a million times larger. The biomass was lowered further by each,
    until it counted as absent: back at conditions where it grows, washout was then
    reported converged. It is kept above that, and washout is refused."""

    def rhs(y, D):
        S, X = y / scale
        mu = MUMAX * S / (KS + S)
        return jnp.array([D * (S0 - S) - mu * X / Y, (mu - D) * X]) * scale

    y = jnp.array([10.0, 40.0]) * scale
    for _ in range(12):
        y, _, _, converged = ptc_forward(rhs, 4.0, y)
        assert bool(converged)
    assert 0.0 < float(y[1]) < 1e-12 * float(y[0])
    _, _, _, converged = ptc_forward(rhs, D, y)
    assert not bool(converged)
    # One that is exactly zero is absent, and stays so.
    y, _, _, converged = ptc_forward(rhs, D, y.at[1].set(0.0))
    assert bool(converged) and float(y[1]) == 0.0


def test_only_a_state_that_nothing_supplies_is_put_back_at_a_trace():
    """Two tanks that exchange water. The biomass of both washes out: each tank supplies the
    other, but only with what is left, so both are put back at a trace. Oxygen
    is used up as fast as it comes along three cells, below that trace in the last two, but
    each is supplied from upstream: it can always return, and keeps its own balance."""
    uptake = 1e12

    def rhs(y, _):
        S1, S2, X1, X2, O1, O2, O3 = y
        mu1, mu2 = (MUMAX * S / (KS + S) for S in (S1, S2))
        return jnp.array([
            4.0 * (S0 - S1) + (S2 - S1) - mu1 * X1 / Y,
            4.0 * (S0 - S2) + (S1 - S2) - mu2 * X2 / Y,
            (mu1 - 5.0) * X1 + X2,
            (mu2 - 5.0) * X2 + X1,
            1.0 - uptake * O1,
            O1 - uptake * O2,
            O2 - uptake * O3,
        ])

    y0 = jnp.array([10.0, 10.0, 40.0, 40.0, 1.0, 1.0, 1.0])
    y = y0
    for _ in range(6):
        y, _, _, converged = ptc_forward(rhs, None, y)
        assert bool(converged)
    trace = 1e3 * np.finfo(float).eps
    np.testing.assert_allclose(y[2:4], trace * 1e-6 * y[0], rtol=1e-6)
    np.testing.assert_allclose(y[4], 1.0 / uptake, rtol=1e-6)
    assert 0.0 < float(y[6]) <= float(y[5]) < 0.01 * float(y[2])


@pytest.mark.parametrize("ends_at, converged", [(1e-6, True), (0.0, False)])
def test_a_root_beside_a_switch_is_judged_on_both_sides_of_it(ends_at, converged):
    """``z`` stays at 1 while ``s`` dies out, and a displacement of ``z`` grows while ``s``
    is above ``ends_at``. The search stops where ``s`` is still about 1e-4. Where the growth
    ends just before the root, the root is stable, though the Jacobian at the stop shows it
    (it was reported not converged). Where the growth goes on at the root, the root is
    unstable."""

    def rhs(y, _):
        s, z = y
        return jnp.array([-0.01 * s, (z - 1.0) * jnp.where(s >= ends_at, 1.0, -1.0)])

    y, residual, _, found = ptc_forward(rhs, None, jnp.array([1.0, 1.0]))
    assert float(residual) <= 1e-6
    np.testing.assert_allclose(np.asarray(y), [0.0, 1.0], atol=1e-3)
    assert bool(found) is converged


def test_a_population_the_start_held_is_kept_in_the_stability_of_a_root_without_it():
    """At washout with the biomass below the rounding error of its floor, a population
    absent from the start too is left out of the stability test, and the largest eigenvalue
    left is ``z``'s ``-0.01``. One that the start held is kept, and the root's washout mode
    (its positive eigenvalue, in closed form below) shows that the dynamics do not settle
    there."""
    from aquakin.integrate.steady import root_growth_rate, steady_scale_floor

    y0 = jnp.array([S0, 0.01, S0, 0.01, 10.0])
    floor = steady_scale_floor(y0)
    y = jnp.array([S0, 1e-24, S0, 1e-24, 1.0])
    assert float(jnp.finfo(y.dtype).eps * floor[1]) >= 1e-24
    J = jax.jacfwd(lambda v: _two_cells_and_a_slow_state(v, None))(y)
    # The washout eigenvalue in closed form: at S = S0 the biomass block is
    # [[g - D - E, E], [D + E, g - D - E]] with g = mu(S0), whose larger
    # eigenvalue is g - D - E + sqrt(E (D + E)).
    E, g = 5.0, MUMAX * S0 / (KS + S0)
    washout = g - D - E + np.sqrt(E * (D + E))
    assert float(root_growth_rate(J, y, floor, start=y0)) == pytest.approx(washout, rel=1e-6)
    assert float(root_growth_rate(J, y, floor)) == pytest.approx(-0.01, rel=1e-6)
