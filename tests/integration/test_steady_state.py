"""Algebraic plant steady state via pseudo-transient continuation (PTC).

The fast tests exercise the solver core (:mod:`aquakin.plant.steady`) on a small
analytic system -- convergence to the known root and the exact
implicit-function-theorem parameter gradient. The slow tests run the full
``Plant.steady_state`` against the forward integrate-to-steady-state reference on
the BSM plants (including the stiff BSM2 digester).
"""
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant.steady import ptc_forward, solve_steady_state
from tests.conftest import FIXTURES
from tests.helpers import reject_colored_pattern

# --- solver core, no plant (fast) --------------------------------------------

@pytest.fixture(scope="module")
def substrate_inhibition():
    """The substrate-inhibited uptake model of the fold tests, once per module."""
    return aquakin.load_model_from_file(FIXTURES / "substrate_inhibition.yaml")


def test_ptc_converges_to_linear_root():
    # dy/dt = -k*y + b has the steady state y* = b/k. PTC must find it from a
    # cold start across a stiff range of rate constants (here ~5 orders, the
    # span a real plant shows between fast aeration and slow biomass).
    k = jnp.array([1.0e-2, 1.0, 50.0, 1.0e3])
    y_target = jnp.array([12.0, 8.0, 4.0, 1.5])    # comparable magnitudes
    b = k * y_target
    def rhs(y, p):
        return -k * y + p
    y0 = jnp.ones_like(b)
    res = solve_steady_state(rhs, b, y0, tol=1e-10)
    assert bool(res.converged)
    np.testing.assert_allclose(np.asarray(res.state), np.asarray(y_target), rtol=1e-6)


def test_ptc_nonnegativity():
    # With nonneg=True the iterate never leaves the physical cone even when the
    # transient would dip a species below zero.
    def rhs(y, p):
        return p - y          # steady state y* = p
    res = solve_steady_state(rhs, jnp.array([5.0, 5.0]), jnp.array([0.0, 0.0]),
                             nonneg=True, tol=1e-10)
    assert np.all(np.asarray(res.state) >= 0.0)
    np.testing.assert_allclose(np.asarray(res.state), [5.0, 5.0], rtol=1e-6)


def test_ptc_ift_gradient_matches_analytic():
    # For dy/dt = -k*y + p, y* = p/k, so dy*_i/dp_j = delta_ij / k_i. The IFT
    # gradient the solver attaches must reproduce this exactly.
    k = jnp.array([0.5, 2.0, 10.0])
    def rhs(y, p):
        return -k * y + p
    y0 = jnp.zeros(3)
    p = jnp.array([1.0, 4.0, 7.0])
    # d(sum y*)/dp_j = 1/k_j
    g = jax.grad(lambda pp: jnp.sum(solve_steady_state(rhs, pp, y0, tol=1e-11).state))(p)
    np.testing.assert_allclose(np.asarray(g), np.asarray(1.0 / k), rtol=1e-6)
    # full Jacobian dy*/dp = diag(1/k)
    J = jax.jacrev(lambda pp: solve_steady_state(rhs, pp, y0, tol=1e-11).state)(p)
    np.testing.assert_allclose(np.asarray(J), np.diag(np.asarray(1.0 / k)), atol=1e-6)


def test_ptc_ift_second_derivatives_match_analytic():
    # dy/dt = p - k*y^2 has y* = sqrt(p/k), whose second derivatives depend on
    # the state, so they test that the IFT rule differentiates through y*
    # itself and not only through the explicit parameter dependence (a linear
    # root, as above, has zero second derivatives and cannot tell). Checked in
    # both nestings: forward-over-reverse (jax.hessian) and reverse-over-reverse.
    def rhs(y, theta):
        p, k = theta
        return p - k * y**2

    def y_star(theta):
        return solve_steady_state(rhs, theta, jnp.ones(1), tol=1e-12).state[0]

    p, k = 2.0, 0.5
    theta = jnp.array([p, k])
    y = np.sqrt(p / k)
    exact = np.array([
        [-y / (4 * p**2), -y / (4 * p * k)],
        [-y / (4 * p * k), 3 * y / (4 * k**2)],
    ])
    np.testing.assert_allclose(np.asarray(jax.hessian(y_star)(theta)), exact, rtol=1e-8)
    np.testing.assert_allclose(
        np.asarray(jax.jacrev(jax.grad(y_star))(theta)), exact, rtol=1e-8
    )


def test_plant_steady_state_second_derivatives_match_closed_form(make_cstr_plant):
    # The one-tank plant fed A = 1 at dilution d = Q/V has the steady state
    # A = d / (d + k). Its second derivatives in the rate constant k (a kinetic
    # parameter) and in the feed flow Q (a design input) need the state's own
    # dependence on the parameter, which a gradient of the gradient through
    # Plant.steady_state must carry. The root is converged well below the
    # 1e-6 tolerance, since a second derivative amplifies its error.
    plant = make_cstr_plant()
    base = plant.default_parameters()
    ik = plant.parameter_index("simple_decay.A_to_B.k")
    k = float(base[ik])
    V = 100.0

    def a_of_k(kk):
        return plant.steady_state(base.at[ik].set(kk), tol=1e-13).state[0]

    def a_of_q(q):
        design = {"influent": {"feed": {"Q": q, "C": jnp.asarray([1.0, 0.0])}}}
        return plant.steady_state(design=design, tol=1e-13).state[0]

    d = 10.0 / V
    assert float(jax.grad(jax.grad(a_of_k))(k)) == pytest.approx(
        2 * d / (d + k) ** 3, rel=1e-6
    )
    # A(Q) = Q / (Q + k V), so d2A/dQ2 = -2 k V / (Q + k V)^3.
    q = 10.0
    assert float(jax.grad(jax.grad(a_of_q))(q)) == pytest.approx(
        -2 * k * V / (q + k * V) ** 3, rel=1e-6
    )


def test_ptc_reports_non_convergence():
    # A one-iteration budget cannot converge; the flag says so (and the eager
    # diagnostics are concrete).
    def rhs(y, p):
        return -y + p
    res = solve_steady_state(rhs, jnp.array([3.0]), jnp.array([0.0]),
                             max_iter=1, tol=1e-12)
    assert not bool(res.converged)
    assert int(res.iterations) == 1


def test_ptc_step_guard_keeps_overshoot_finite():
    # A large initial pseudo-timestep makes the first Newton step overshoot into a
    # region where the field is non-finite (exp blows up). The accept-always
    # iteration would propagate the resulting NaN; the step-acceptance guard
    # rejects the step, hard-shrinks dt, and still converges to the root y*=log(p).
    def rhs(y, p):
        return p - jnp.exp(y)
    res = solve_steady_state(rhs, jnp.array([1.0]), jnp.array([-50.0]),
                             dt0=1e4, scale_floor=1.0, nonneg=False, tol=1e-10)
    assert bool(jnp.all(jnp.isfinite(res.state)))
    assert bool(res.converged)
    np.testing.assert_allclose(np.asarray(res.state), [0.0], atol=1e-6)  # log(1)=0


def test_arclength_solves_reachable_and_detects_past_fold():
    # Saddle-node test: F(y, lambda) = lambda - y^2, steady state y = sqrt(lambda),
    # with a fold at lambda = 0 (the upper branch y=+sqrt and the lower y=-sqrt
    # meet and annihilate). Continue from the known (lambda=1, y=1).
    from aquakin.plant.steady import arclength_continuation_solve

    def rhs(y, p):
        return jnp.array([p[0] - y[0] ** 2])

    pk, yk = jnp.array([1.0]), jnp.array([1.0])
    kw = dict(scale=jnp.array([1.0]), ptc_kwargs=dict(scale_floor=jnp.array([1.0])))

    # Reachable: lambda 1 -> 4 stays on the branch; the augmented corrector tracks
    # it to y = 2 (no fold crossed).
    r_ok = arclength_continuation_solve(rhs, pk, yk, jnp.array([4.0]), **kw)
    assert r_ok.status == "converged"
    np.testing.assert_allclose(np.asarray(r_ok.state), [2.0], atol=1e-4)

    # Past the fold: lambda 1 -> -1 drives the parameter through the fold at
    # lambda=0 (arc s=0.5), where the operating branch ceases to exist; the
    # tangent's s-velocity reverses and the solve reports it does not exist.
    r_fold = arclength_continuation_solve(rhs, pk, yk, jnp.array([-1.0]), **kw)
    assert r_fold.status == "past_fold"
    assert float(r_fold.s_max) < 1.0
    # The fold of this system is at s=0.5 (lambda crosses 0 halfway).
    assert 0.4 < float(r_fold.s_max) < 0.65
    # Default records no branch.
    assert r_fold.branch is None


def test_arclength_does_not_jump_branches_across_a_fold():
    """A bistable field: F(y, k) = 0.1 (10 - y) - k y / (1 + y^2). Along the
    steady states k(y) = 0.1 (10 - y)(1 + y^2) / y, whose high arm ends in a fold
    at the local maximum k ~ 2.604 (y ~ 4.78) and whose low arm continues past it.
    From the high arm at k = 2, continuing to k = 3 must report the fold, not the
    low arm's steady state at k = 3 (y ~ 0.364); at the default step cap a step's
    hyperplane cuts the low arm, and the corrector used to converge there. A
    reachable target on the high arm still converges to its root."""
    from scipy.optimize import brentq

    from aquakin.plant.steady import arclength_continuation_solve

    def rhs(y, p):
        return jnp.array([0.1 * (10.0 - y[0]) - p[0] * y[0] / (1.0 + y[0] ** 2)])

    def high_root(k):
        return brentq(lambda a: 0.1 * (10.0 - a) - k * a / (1.0 + a * a), 4.79, 10.0)

    pk, yk = jnp.array([2.0]), jnp.array([high_root(2.0)])
    kw = dict(ptc_kwargs=dict(scale_floor=jnp.asarray(1.0)))
    past = arclength_continuation_solve(rhs, pk, yk, jnp.array([3.0]), **kw)
    assert past.status == "past_fold"
    a = float(past.state[0])
    k_of_a = 0.1 * (10.0 - a) * (1.0 + a * a) / a
    assert 4.0 < a < float(yk[0]) and 2.5 < k_of_a <= 2.6044  # the high arm, near the nose

    reach = arclength_continuation_solve(rhs, pk, yk, jnp.array([2.4]), **kw)
    assert reach.status == "converged"
    np.testing.assert_allclose(np.asarray(reach.state), [high_root(2.4)], rtol=1e-6)


def test_arclength_reports_failed_when_no_step_converges():
    # With no corrector iterations allowed no step converges, so the step shrinks
    # below dsigma_min and the solve reports "failed" from the known point (no
    # fold was seen, so it is not "past_fold").
    from aquakin.plant.steady import arclength_continuation_solve

    def rhs(y, p):
        return jnp.array([p[0] - y[0] ** 2])

    r = arclength_continuation_solve(rhs, jnp.array([1.0]), jnp.array([1.0]), jnp.array([4.0]),
                                     scale=jnp.array([1.0]), corrector_iters=0,
                                     ptc_kwargs=dict(scale_floor=jnp.array([1.0])))
    assert r.status == "failed"
    assert float(r.s_max) == 0.0
    np.testing.assert_allclose(np.asarray(r.state), [1.0], rtol=1e-12)


def test_arclength_record_branch_traces_the_curve():
    """``record_branch=True`` returns the traced ``(s, y)`` path and still reports
    the fold; every recorded point lies on the branch ``y**2 = p``."""
    from aquakin.plant.steady import arclength_continuation_solve

    def rhs(y, p):
        return jnp.array([p[0] - y[0] ** 2])

    pk, yk = jnp.array([1.0]), jnp.array([1.0])
    kw = dict(scale=jnp.array([1.0]), ptc_kwargs=dict(scale_floor=jnp.array([1.0])))
    r = arclength_continuation_solve(rhs, pk, yk, jnp.array([-1.0]),
                                     record_branch=True, max_steps=300, **kw)
    assert r.status == "past_fold" and 0.4 < float(r.s_max) < 0.65
    s, ys = r.branch
    assert s.shape[0] == ys.shape[0] >= 3
    p = 1.0 - 2.0 * np.asarray(s)                    # p = pk + s*(target - pk)
    y = np.asarray(ys)[:, 0]
    np.testing.assert_allclose(y ** 2, p, atol=1e-4)  # each point solves F=0
    assert float(y[0]) == pytest.approx(1.0, abs=1e-3) and p.min() < 0.05  # traced to the nose


# --- natural-parameter continuation (fast) -----------------------------------

def test_continuation_solve_reaches_far_root():
    # Natural-parameter predictor-corrector continuation from a known steady
    # state to a far parameter set. For the nonlinear dy/dt = p - y**3 the branch
    # is y*(p) = p**(1/3), so the tangent predictor is only first-order and the PTC
    # corrector does genuine work at each step. Exercises the internally-built
    # (predict, correct) kernels (kernels=None branch) end to end.
    from aquakin.plant.steady import continuation_solve

    def rhs(y, p):
        return p - y ** 3
    pk = jnp.array([1.0, 8.0])
    yk = pk ** (1.0 / 3.0)                        # a known steady state (rhs ~ 0)
    pt = jnp.array([27.0, 64.0])                  # far target -> y* = [3.0, 4.0]
    res = continuation_solve(rhs, pk, yk, pt, tol=1e-10)
    assert bool(res.converged)
    np.testing.assert_allclose(np.asarray(res.state), [3.0, 4.0], rtol=1e-6)
    # It took real work along the path and the (inexact) predictor made the
    # corrector iterate.
    assert res.continuation_steps > 0
    assert res.corrector_iterations > 0


def test_continuation_solve_reuses_prebuilt_kernels():
    # make_continuation_kernels builds the jitted (predict, correct) once so a
    # sweep over several targets reuses one compilation. Pass them via kernels=
    # (the kernels-provided branch) and check two different targets both land on
    # their analytic roots with the same kernels.
    from aquakin.plant.steady import continuation_solve, make_continuation_kernels

    k = jnp.array([2.0, 0.5])
    def rhs(y, p):
        return -k * y + p
    pk = jnp.array([2.0, 0.5])
    yk = pk / k                                  # = [1.0, 1.0]
    kernels = make_continuation_kernels(rhs)
    assert len(kernels) == 2                     # (predict, correct)

    for pt in (jnp.array([8.0, 2.0]), jnp.array([4.0, 4.0])):
        res = continuation_solve(rhs, pk, yk, pt, kernels=kernels, tol=1e-10)
        assert bool(res.converged)
        np.testing.assert_allclose(np.asarray(res.state), np.asarray(pt / k), rtol=1e-6)


def test_continuation_solve_reports_incomplete_path():
    # A one-step budget cannot span s: 0 -> 1 in a single ds0=0.25 move, so the
    # path stops short and reports non-convergence -- while still having taken and
    # accepted that one continuation step (the loop-exhaustion return).
    from aquakin.plant.steady import continuation_solve

    def rhs(y, p):
        return -y + p                            # y* = p, easy corrector
    pk, yk = jnp.array([1.0]), jnp.array([1.0])
    pt = jnp.array([5.0])
    res = continuation_solve(rhs, pk, yk, pt, ds0=0.25, max_continuation_steps=1)
    assert not bool(res.converged)
    assert res.continuation_steps == 1           # one step accepted, then budget spent


def test_continuation_solve_shrinks_and_stops_on_corrector_failure():
    # When every corrector fails (here starved to a single PTC iteration against a
    # tight tolerance on a nonlinear branch), the adaptive step ds is shrunk on
    # each failure and the solve stops once ds falls below ds_min -- reporting
    # non-convergence with no step accepted. Exercises the corrector-failure
    # branch of the continuation loop.
    from aquakin.plant.steady import continuation_solve

    def rhs(y, p):
        return p - y ** 3
    pk = jnp.array([1.0])
    yk = pk ** (1.0 / 3.0)
    pt = jnp.array([27.0])                        # far enough that one PTC step misses
    res = continuation_solve(rhs, pk, yk, pt, ds0=0.25, ds_min=1e-3,
                             max_continuation_steps=200, max_iter=1, tol=1e-12)
    assert not bool(res.converged)
    assert res.continuation_steps == 0           # no step ever accepted


# --- pseudo-arclength continuation: auto-scale and prebuilt kernels (fast) ----

def test_arclength_auto_scale_reaches_root():
    # With no scale= given, the solver auto-scales by max(|y_known|, 1e-3). On the
    # saddle-node F = p - y^2 the reachable leg (lambda 1 -> 4) must still track the
    # branch to y = 2. Covers the scale-None default and the converged property.
    from aquakin.plant.steady import arclength_continuation_solve

    def rhs(y, p):
        return jnp.array([p[0] - y[0] ** 2])
    pk, yk = jnp.array([1.0]), jnp.array([1.0])
    r = arclength_continuation_solve(rhs, pk, yk, jnp.array([4.0]))   # scale=None
    assert r.status == "converged"
    assert bool(r.converged)                     # the converged property
    np.testing.assert_allclose(np.asarray(r.state), [2.0], atol=1e-4)


def test_arclength_reuses_prebuilt_kernels():
    # make_arclength_kernels builds the jitted (corrector, tangent, init_tangent)
    # for a fixed scale; pass them via kernels= (the kernels-provided branch) with
    # the matching scale and confirm the reachable leg still converges to y = 2.
    from aquakin.plant.steady import arclength_continuation_solve, make_arclength_kernels

    def rhs(y, p):
        return jnp.array([p[0] - y[0] ** 2])
    scale = jnp.array([1.0])
    ptc_kwargs = dict(scale_floor=jnp.array([1.0]))
    kernels = make_arclength_kernels(rhs, scale, ptc_kwargs)
    assert len(kernels) == 3                     # (corrector, tangent, init_tangent)

    pk, yk = jnp.array([1.0]), jnp.array([1.0])
    r = arclength_continuation_solve(rhs, pk, yk, jnp.array([4.0]),
                                     kernels=kernels, scale=scale,
                                     ptc_kwargs=ptc_kwargs)
    assert r.status == "converged"
    np.testing.assert_allclose(np.asarray(r.state), [2.0], atol=1e-4)


def test_branch_recorder_enabled_and_disabled():
    """The branch-recording bookkeeping factored out of the arclength loop: when
    disabled every method is a no-op and result() is None; when enabled it seeds
    with the known start and accumulates (s, y) points into (s, ys) arrays."""
    from aquakin.integrate.steady import _BranchRecorder

    off = _BranchRecorder(False, jnp.array([1.0, 2.0]))
    off.record(0.5, jnp.array([9.0, 9.0]))       # no-op
    assert off.result() is None

    on = _BranchRecorder(True, jnp.array([1.0, 2.0]))
    on.record(0.5, jnp.array([1.5, 2.5]))
    on.record(1.0, jnp.array([2.0, 3.0]))
    s, ys = on.result()
    np.testing.assert_allclose(np.asarray(s), [0.0, 0.5, 1.0])   # seeded with s=0
    assert ys.shape == (3, 2)
    np.testing.assert_allclose(np.asarray(ys[0]), [1.0, 2.0])    # the known start
    np.testing.assert_allclose(np.asarray(ys[-1]), [2.0, 3.0])


# --- full plant: BSM1 / BSM2 (slow) ------------------------------------------

def _bsm1():
    from aquakin.plant.bsm import bsm1_warm_start, build_bsm1
    from aquakin.plant.bsm.bsm1 import BSM1_Q_AVG
    from aquakin.plant.influent import InfluentSeries
    asm1 = aquakin.load_model("asm1")
    C0 = asm1.concentrations({
        "SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17,
        "XB_A": 0.0, "XP": 0.0, "SO": 0.0, "SNO": 0.0, "SNH": 31.56,
        "SND": 6.95, "XND": 10.59, "SALK": 7.0})
    feed = InfluentSeries(t=jnp.asarray([0.0, 100.0]), Q=jnp.full((2,), BSM1_Q_AVG),
                          C=jnp.tile(C0, (2, 1)), model=asm1)
    # The ideal clarifier: these tests are about the steady-state solver on a
    # recycle plant, not the settler, and its smaller state keeps them fast.
    plant = build_bsm1(model=asm1, use_takacs=False)
    plant.add_influent("feed", feed, to="inlet_mix.fresh")
    return plant, asm1, bsm1_warm_start(plant)


@pytest.fixture(scope="module")
def bsm1():
    """The BSM1 plant built once and shared across the steady-state tests that
    only READ it -- ``steady_state`` / ``run_to_steady_state`` / ``jax.grad`` do
    not mutate the plant, so its per-instance compiled-solve cache amortises the
    PTC compile across these tests instead of rebuilding + recompiling per test."""
    return _bsm1()


@pytest.mark.slow
def test_bsm1_steady_state_matches_forward(bsm1):
    plant, _asm1, y0 = bsm1
    ss = plant.steady_state(y0=y0)
    assert ss.method == "ptc" and bool(ss.converged)
    assert float(ss.residual) < 1e-5
    # The forward reference stops on the criterion PTC converges on, held 1e-8
    # tight. The default norm test stops while the slow states still move (its
    # scaled residual is ~1e-2 here, tank-5 SNH ~7% off), so it is not a
    # reference for the root.
    fwd = plant.run_to_steady_state(y0=y0, criterion="scaled_residual", tol=1e-8,
                                    max_time=1000.0)
    assert bool(fwd.converged) and float(fwd.residual) <= 1e-8
    # The two independent steady-state routes agree on the operating point. The
    # scaled residuals here (PTC ~1e-7, forward ~4e-9) put the two states ~2e-8
    # apart, relative, over every state above 1e-3; 1e-6 leaves a wide margin.
    a, b = np.asarray(ss.state), np.asarray(fwd.state)
    big = np.abs(a) > 1e-3
    assert np.max(np.abs(b[big] - a[big]) / np.abs(a[big])) < 1e-6


@pytest.mark.slow
def test_bsm1_steady_state_differentiable(bsm1):
    # The steady state carries the IFT parameter gradient; check it against a
    # central finite difference in the heterotroph max-growth rate.
    plant, asm1, y0 = bsm1
    start, _ = plant._state_layout["tank5"]
    idx = start + asm1.species_index["XB_H"]
    params = plant.default_parameters()

    def loss(p):
        return plant.steady_state(p, y0=y0, tol=1e-9).state[idx]

    g = jax.grad(loss)(params)
    assert bool(jnp.all(jnp.isfinite(g)))
    k = plant._parameter_layout.model_param_blocks["asm1"][0] + asm1.param_index["muH"]
    h = 1e-3 * float(params[k])
    fd = (float(loss(params.at[k].add(h))) - float(loss(params.at[k].add(-h)))) / (2 * h)
    assert abs(float(g[k]) - fd) <= 1e-4 * abs(fd) + 1e-6


@pytest.mark.slow
def test_bsm1_steady_state_differentiable_wrt_influent_load(bsm1):
    # A design sweep: the steady state is differentiable w.r.t. the influent load
    # (passed via design={"influent": ...}), not just the kinetic parameters.
    # Check d(effluent ammonia)/d(influent ammonia) against a finite difference.
    plant, asm1, y0 = bsm1
    from aquakin.plant.bsm.bsm1 import BSM1_Q_AVG
    start, _ = plant._state_layout["tank5"]
    eff = start + asm1.species_index["SNH"]
    j = asm1.species_index["SNH"]
    C_in = asm1.concentrations({
        "SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17,
        "SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0})

    def eff_snh(influent_snh):
        C = C_in.at[j].set(influent_snh)
        design = {"influent": {"feed": {"Q": jnp.asarray(BSM1_Q_AVG), "C": C}}}
        return plant.steady_state(y0=y0, design=design, tol=1e-9).state[eff]

    x0 = float(C_in[j])
    g = jax.grad(eff_snh)(x0)
    assert np.isfinite(float(g)) and float(g) > 0.0   # more load -> more residual
    h = 1e-2 * x0
    fd = (float(eff_snh(x0 + h)) - float(eff_snh(x0 - h))) / (2 * h)
    assert abs(float(g) - fd) <= 1e-2 * abs(fd) + 1e-5


@pytest.mark.slow
def test_bsm1_steady_state_differentiable_wrt_recycle_flow(bsm1):
    # The SRT / recycle design knob: the steady state is differentiable w.r.t. a
    # flow setpoint (the RAS pump flow), now a first-class plant parameter
    # addressed "<unit>.<setpoint>". Check d(effluent ammonia)/d(RAS flow) vs FD.
    plant, asm1, y0 = bsm1
    p = plant.default_parameters()
    ras = plant.parameter_index("underflow_split.ras")
    assert "clarifier.underflow_Q" in plant.parameter_names()   # clarifier knob too
    start, _ = plant._state_layout["tank5"]
    eff = start + asm1.species_index["SNH"]

    def eff_snh(params):
        return plant.steady_state(params, y0=y0, tol=1e-9).state[eff]

    g = jax.grad(eff_snh)(p)
    assert bool(jnp.all(jnp.isfinite(g)))
    h = 1e-3 * float(p[ras])
    fd = (float(eff_snh(p.at[ras].add(h))) - float(eff_snh(p.at[ras].add(-h)))) / (2 * h)
    assert abs(float(g[ras]) - fd) <= 1e-2 * abs(fd) + 1e-6
    # more RAS recycle retains more biomass -> lower effluent ammonia
    assert float(g[ras]) < 0.0


def _design_cstr(make_cstr_plant):
    """The conftest single CSTR (A -> B, k = 0.1, V/Q = 10, fed 1 g/m3 of A),
    plus a design override that raises the feed to 5 g/m3 (steady state
    A = B = 2.5)."""
    design = {"influent": {"feed": {"Q": jnp.asarray(10.0), "C": jnp.asarray([5.0, 0.0])}}}
    return make_cstr_plant(), design


@pytest.mark.parametrize("extra", [{}, {"atol": 1e-10}], ids=["default_atol", "atol"])
def test_steady_state_forward_fallback_honours_design(extra, make_cstr_plant):
    # A starved PTC falls back to forward integration; that fallback must
    # integrate the design-override feed, not the recorded influent (which
    # would give A = B = 0.5 and still report converged). An explicit solver
    # ``atol`` reaches the design rung too. The fallback is held to ``tol``, so
    # it sits above the ~1e-12 round-off floor of the scaled residual.
    plant, design = _design_cstr(make_cstr_plant)
    ss = plant.steady_state(design=design, max_iter=1, tol=1e-10, arclength=False,
                            fallback_kwargs={"ss_rtol": 1e-8, "ss_atol": 1e-8, **extra})
    assert ss.method == "ptc->forward"
    assert bool(ss.converged)
    np.testing.assert_allclose(np.asarray(ss.state), [2.5, 2.5], rtol=1e-4)


@pytest.mark.parametrize("criterion", ["norm", "scaled_residual"])
def test_steady_state_design_forward_fallback_takes_criterion(criterion, make_cstr_plant):
    # The design-override forward rung takes run_to_steady_state's criterion /
    # tol / scale_floor and returns the scaled residual (issue #628). With the
    # design feed equal to the recorded one it matches the plain fallback.
    plant, _ = _design_cstr(make_cstr_plant)
    same = {"influent": {"feed": {"Q": jnp.asarray(10.0), "C": jnp.asarray([1.0, 0.0])}}}
    kw = {"criterion": criterion, "tol": 1e-9, "scale_floor": 1e-6,
          "ss_rtol": 1e-10, "ss_atol": 1e-10}
    common = dict(max_iter=1, tol=1e-12, arclength=False, fallback_kwargs=kw)
    ss_d = plant.steady_state(design=same, **common)
    ss_p = plant.steady_state(**common)
    for ss in (ss_d, ss_p):
        assert ss.method == "ptc->forward"
        assert bool(ss.converged)
        assert ss.residual is not None and np.isfinite(ss.residual)
    if criterion == "scaled_residual":
        assert ss_d.residual <= 1e-9
    np.testing.assert_allclose(np.asarray(ss_d.state), np.asarray(ss_p.state), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(ss_d.state), [0.5, 0.5], rtol=1e-6)
    assert ss_d.residual == pytest.approx(ss_p.residual, rel=1e-3, abs=1e-9)


@pytest.mark.parametrize("use_design", [False, True], ids=["plain", "design"])
def test_steady_state_forward_fallback_holds_caller_tol(use_design, make_cstr_plant):
    # A starved PTC falls back to a forward run, which must stop on the scaled
    # residual at the caller's ``tol`` / ``scale_floor`` (issue #741). On the
    # default norm test the run stops at a residual near ss_rtol=1e-3, orders
    # above ``tol``, and was still reported converged. The steady state is
    # A = B = 0.5 for the recorded feed (2.5 for the design feed).
    plant, design = _design_cstr(make_cstr_plant)
    tol = 1e-10
    ss = plant.steady_state(design=design if use_design else None, max_iter=1, tol=tol,
                            scale_floor=1e-6, arclength=False)
    assert ss.method == "ptc->forward"
    assert bool(ss.converged)
    assert ss.residual <= tol
    expected = 2.5 if use_design else 0.5
    np.testing.assert_allclose(np.asarray(ss.state), [expected, expected], rtol=1e-8)


@pytest.mark.parametrize("use_design", [False, True], ids=["plain", "design"])
def test_steady_state_forward_fallback_not_converged_above_tol(use_design, make_cstr_plant):
    # An explicit ``criterion="norm"`` in fallback_kwargs is honoured, but the
    # result is reported converged only if its scaled residual meets ``tol``:
    # the norm test stops near ss_rtol=1e-3, far above 1e-10 (issue #741).
    plant, design = _design_cstr(make_cstr_plant)
    tol = 1e-10
    ss = plant.steady_state(design=design if use_design else None, max_iter=1, tol=tol,
                            arclength=False, fallback_kwargs={"criterion": "norm"})
    assert ss.method == "ptc->forward"
    assert ss.residual > tol
    assert not bool(ss.converged)


def test_steady_state_design_forward_fallback_rejects_bad_criterion(make_cstr_plant):
    plant, design = _design_cstr(make_cstr_plant)
    with pytest.raises(ValueError, match="criterion"):
        plant.steady_state(design=design, max_iter=1, tol=1e-12, arclength=False,
                           fallback_kwargs={"criterion": "bogus"})


def _step_feed_cstr(simple_model):
    """The conftest single CSTR, but fed A = 1 g/m3 until t = 5 s and A = 5 from
    t = 10 s on: the steady state at ``influent_time=2`` is A = B = 0.5, and the
    one under the later feed A = B = 2.5."""
    from aquakin.plant import CSTRUnit, Plant
    from aquakin.plant.influent import InfluentSeries

    plant = Plant("step_feed_cstr", time_unit="s")
    plant.add_unit(CSTRUnit(name="tank", model=simple_model, volume=100.0,
                            input_port_names=["inlet"], conditions={"T": 293.15}))
    feed = InfluentSeries(
        t=jnp.asarray([0.0, 5.0, 10.0, 1e6]),
        Q=jnp.full((4,), 10.0),
        C=jnp.asarray([[1.0, 0.0], [1.0, 0.0], [5.0, 0.0], [5.0, 0.0]]),
        model=simple_model,
    )
    plant.add_influent("feed", feed, to="tank.inlet")
    return plant


def test_steady_state_forward_fallback_freezes_influent_at_influent_time(simple_model):
    # PTC seeks the root with the influent read at ``influent_time``; the
    # forward fallback must integrate that same frozen feed. Integrating the
    # recorded, time-varying influent from t = 0 instead settled under the
    # later feed (A = B = 2.5) and reported it converged.
    plant = _step_feed_cstr(simple_model)
    tol = 1e-10
    root = plant.steady_state(influent_time=2.0, tol=tol, max_iter=200, fallback=False)
    assert root.method == "ptc" and bool(root.converged)
    np.testing.assert_allclose(np.asarray(root.state), [0.5, 0.5], rtol=1e-8)
    fb = plant.steady_state(influent_time=2.0, tol=tol, max_iter=1, arclength=False)
    assert fb.method == "ptc->forward"
    assert bool(fb.converged) and fb.residual <= tol
    # A scaled residual of at most tol puts each state within about
    # tol / k = 1e-9 of the root, relative to its size.
    np.testing.assert_allclose(np.asarray(fb.state), np.asarray(root.state), rtol=1e-8)


@pytest.mark.parametrize("use_design", [False, True], ids=["plain", "design"])
def test_steady_state_forward_fallback_matches_tight_ptc_root(use_design, make_cstr_plant):
    # With and without design overrides the forward rung lands on the root a
    # tightly converged PTC finds for the same feed, within the caller's tol.
    plant, design = _design_cstr(make_cstr_plant)
    d = design if use_design else None
    tol = 1e-9
    root = plant.steady_state(design=d, tol=1e-13, max_iter=400, fallback=False)
    assert root.method == "ptc" and bool(root.converged)
    fb = plant.steady_state(design=d, tol=tol, max_iter=1, arclength=False)
    assert fb.method == "ptc->forward" and bool(fb.converged)
    # The slowest decay rate is the washout Q/V = 0.1 /s, so a scaled residual of
    # at most tol bounds each state's relative distance from the root by tol / 0.1.
    rel = np.abs(np.asarray(fb.state) - np.asarray(root.state)) / np.abs(np.asarray(root.state))
    assert rel.max() <= 10 * tol
    np.testing.assert_allclose(np.asarray(root.state), [2.5, 2.5] if use_design else [0.5, 0.5],
                               rtol=1e-10)


@pytest.mark.parametrize("arclength, named", [
    (True, "continuation_from and arclength"),
    (False, "continuation_from fallback"),
], ids=["arclength", "no_arclength"])
def test_steady_state_design_skips_parameter_continuation(arclength, named, make_cstr_plant):
    # The continuation rungs deform in params alone; with a design override
    # they are skipped (rather than crashing on the (params, design) pytree),
    # and the explicit request is reported rather than dropped silently.
    plant, design = _design_cstr(make_cstr_plant)
    p = plant.default_parameters()
    with pytest.warns(UserWarning, match=named):
        ss = plant.steady_state(design=design, max_iter=1, tol=1e-12, fallback=False,
                                continuation_from=(p, jnp.asarray([0.5, 0.5])),
                                arclength=arclength)
    assert ss.method == "ptc"
    assert not bool(ss.converged)


def test_steady_state_design_no_skip_warning_without_continuation(make_cstr_plant):
    # A caller who did not ask for continuation is not warned, even with the
    # default arclength=True (that rung needs continuation_from anyway).
    import warnings
    plant, design = _design_cstr(make_cstr_plant)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=r"steady_state\(design=")
        ss = plant.steady_state(design=design, max_iter=1, tol=1e-12, fallback=False)
    assert ss.method == "ptc"


# --- the continuation rungs of Plant.steady_state's fallback ladder -----------
#
# The single-CSTR plant (conftest ``make_cstr_plant``: A -> B at rate k[A],
# Q/V = 0.1, feed A = 1) has the closed-form steady state A = 0.1/(0.1 + k),
# B = 10 k A. The direct PTC solve is made to fail by starting it far from that
# state on a small iteration budget; continuation starts from the known solution
# instead of the warm start, so it is what reaches the target.

def _cstr_steady(k):
    a = 0.1 / (0.1 + k)
    return np.array([a, 10.0 * k * a])


def _cstr_continuation_case(plant):
    p_known = plant.default_parameters()
    p_target = p_known.at[0].multiply(4.0)
    y_known = jnp.asarray(_cstr_steady(float(p_known[0])))
    # ``scale_floor`` is explicit: by default it is |y0|, which this far warm
    # start would turn into a 1e-2 absolute tolerance.
    kw = dict(y0=jnp.asarray([1.0e4, 1.0e4]), max_iter=8, dt0=1.0, scale_floor=1.0,
              tol=1e-6, fallback=False)
    return p_known, p_target, y_known, kw


def test_plant_steady_state_continuation_rung_reaches_closed_form(make_cstr_plant):
    plant = make_cstr_plant()
    p_known, p_target, y_known, kw = _cstr_continuation_case(plant)
    direct = plant.steady_state(p_target, arclength=False, **kw)
    assert direct.method == "ptc" and not bool(direct.converged)

    ss = plant.steady_state(p_target, arclength=False,
                            continuation_from=(p_known, y_known), **kw)
    assert ss.method == "continuation"
    assert bool(ss.converged) and ss.residual <= 1e-6
    # A scaled residual of 1e-6 bounds the state error by about tol*|y|/(Q/V + k),
    # under 1e-5 here.
    np.testing.assert_allclose(np.asarray(ss.state), _cstr_steady(float(p_target[0])),
                               atol=1e-5)
    # The jitted continuation kernels are cached per settings: a second target
    # from the same known point reuses them.
    assert len(plant._solve_cache.continuation_kernels) == 1
    p_second = p_known.at[0].multiply(3.0)
    ss2 = plant.steady_state(p_second, arclength=False,
                             continuation_from=(p_known, y_known), **kw)
    assert ss2.method == "continuation"
    np.testing.assert_allclose(np.asarray(ss2.state), _cstr_steady(float(p_second[0])),
                               atol=1e-5)
    assert len(plant._solve_cache.continuation_kernels) == 1


def test_plant_steady_state_arclength_rung_reaches_closed_form(make_cstr_plant):
    # Natural-parameter continuation is held to one step, so it does not reach
    # the target and the ladder moves on to pseudo-arclength continuation.
    plant = make_cstr_plant()
    p_known, p_target, y_known, kw = _cstr_continuation_case(plant)
    ss = plant.steady_state(p_target, continuation_from=(p_known, y_known),
                            continuation_kwargs={"max_continuation_steps": 1}, **kw)
    assert ss.method == "arclength"
    assert bool(ss.converged) and ss.operating_point_exists is True
    np.testing.assert_allclose(np.asarray(ss.state), _cstr_steady(float(p_target[0])),
                               atol=1e-5)
    assert len(plant._solve_cache.arclength_kernels) == 1
    # A second target from the same known point reuses the cached kernels.
    p_second = p_known.at[0].multiply(3.0)
    ss2 = plant.steady_state(p_second, continuation_from=(p_known, y_known),
                             continuation_kwargs={"max_continuation_steps": 1}, **kw)
    assert ss2.method == "arclength"
    np.testing.assert_allclose(np.asarray(ss2.state), _cstr_steady(float(p_second[0])),
                               atol=1e-5)
    assert len(plant._solve_cache.arclength_kernels) == 1


def _second_fallback(make_cstr_plant, first, second, **extra):
    """Run a continuation fallback with the ``first`` overrides, then one with
    ``second`` on the same plant, and the ``second`` on a fresh plant. Each
    override dict may set ``known`` (the factor on ``k`` at the known point)
    and ``scale_floor``. Returns the shared plant, both second results and the
    target's closed form."""

    def run(plant, known=1.0, scale_floor=1.0):
        p_known, p_target, _, kw = _cstr_continuation_case(plant)
        p_known = p_known.at[0].multiply(known)
        y_known = jnp.asarray(_cstr_steady(float(p_known[0])))
        kw["scale_floor"] = scale_floor
        return plant.steady_state(p_target, continuation_from=(p_known, y_known), **extra, **kw)

    plant = make_cstr_plant()
    run(plant, **first)
    shared = run(plant, **second)
    fresh = run(make_cstr_plant(), **second)
    p_target = plant.default_parameters().at[0].multiply(4.0)
    return plant, shared, fresh, _cstr_steady(float(p_target[0]))


def test_continuation_kernels_are_not_reused_for_another_scale_floor(make_cstr_plant):
    # The continuation kernels close over the PTC ``scale_floor``: a second
    # fallback on the same plant with another floor compiles its own and gives
    # a fresh plant's result bit for bit, not the first floor's.
    plant, shared, fresh, expected = _second_fallback(
        make_cstr_plant, {"scale_floor": 1.0}, {"scale_floor": 1e-8}, arclength=False
    )
    assert shared.method == fresh.method == "continuation"
    np.testing.assert_array_equal(np.asarray(shared.state), np.asarray(fresh.state))
    assert shared.iterations == fresh.iterations
    np.testing.assert_allclose(np.asarray(shared.state), expected, atol=1e-5)
    assert len(plant._solve_cache.continuation_kernels) == 2


def test_arclength_kernels_are_not_reused_from_another_known_point(make_cstr_plant):
    # The arclength kernels close over the scale of the known point: a second
    # fallback on the same plant from a known point of another scale compiles
    # its own kernels and reaches the target as a fresh plant does, bit for bit.
    plant, shared, fresh, expected = _second_fallback(
        make_cstr_plant, {"known": 1.0}, {"known": 100.0},
        continuation_kwargs={"max_continuation_steps": 1},
    )
    assert shared.method == fresh.method == "arclength"
    np.testing.assert_array_equal(np.asarray(shared.state), np.asarray(fresh.state))
    # The landing on the target is accepted within s_tol = 1e-4 of s = 1, a
    # k error of 1e-4 * 9.6 and so an A error of about 4e-4 here.
    np.testing.assert_allclose(np.asarray(shared.state), expected, atol=1e-3)
    assert len(plant._solve_cache.arclength_kernels) == 2


def test_plant_steady_state_ladder_falls_through_to_forward(make_cstr_plant):
    # Both continuation rungs are starved (one natural-parameter step, one
    # arclength step), so neither reaches the target and the ladder ends on the
    # forward integration, which does.
    plant = make_cstr_plant()
    p_known, p_target, y_known, kw = _cstr_continuation_case(plant)
    kw["fallback"] = True
    ss = plant.steady_state(p_target, continuation_from=(p_known, y_known),
                            continuation_kwargs={"max_continuation_steps": 1},
                            arclength_kwargs={"max_steps": 1},
                            fallback_kwargs={"criterion": "scaled_residual", "tol": 1e-10,
                                             "scale_floor": 1.0, "max_time": 1e4}, **kw)
    assert ss.method == "ptc->forward"
    assert bool(ss.converged) and ss.residual <= 1e-10
    np.testing.assert_allclose(np.asarray(ss.state), _cstr_steady(float(p_target[0])),
                               rtol=1e-8)


def test_plant_steady_state_arclength_rung_needs_a_known_point(make_cstr_plant):
    # The arclength rung is on by default but continues from continuation_from;
    # without one it declines, and with the forward rung off the starved PTC
    # result comes back as it is.
    plant = make_cstr_plant()
    ss = plant.steady_state(y0=jnp.asarray([1.0e4, 1.0e4]), max_iter=2, scale_floor=1.0,
                            fallback=False)
    assert ss.method == "ptc"
    assert not bool(ss.converged) and ss.iterations == 2
    assert not plant._solve_cache.arclength_kernels


def test_colored_steady_state_without_a_recycle_map_uses_the_dense_solve(make_cstr_plant):
    # The colored PTC is built on the cached recycle map; a plant with no recycle
    # has none, so colored_jacobian=True falls back to the dense solve.
    plant = make_cstr_plant()
    ss = plant.steady_state(tol=1e-10, colored_jacobian=True)
    assert bool(ss.converged)
    np.testing.assert_allclose(np.asarray(ss.state), _cstr_steady(0.1), rtol=1e-8)


def test_run_to_steady_state_with_explicit_atol_reaches_closed_form(make_cstr_plant):
    plant = make_cstr_plant()
    fwd = plant.run_to_steady_state(atol=1e-12, criterion="scaled_residual", tol=1e-10,
                                    max_time=1000.0)
    assert fwd.method == "forward"
    assert bool(fwd.converged) and fwd.residual <= 1e-10
    np.testing.assert_allclose(np.asarray(fwd.state), _cstr_steady(0.1), rtol=1e-8)


def test_plant_steady_state_gradient_matches_closed_form(make_cstr_plant):
    # Under jax.grad the steady state takes the traced solve_steady_state path
    # and its implicit-function-theorem tangent: dA*/dk = -(Q/V) / (Q/V + k)^2.
    plant = make_cstr_plant()
    params = plant.default_parameters()
    k = float(params[0])
    g = jax.grad(lambda p: plant.steady_state(p, tol=1e-10).state[0])(params)
    assert float(g[0]) == pytest.approx(-0.1 / (0.1 + k) ** 2, rel=1e-8)


def test_steady_state_solve_is_cached(make_cstr_plant):
    # The eager PTC while_loop recompiles on every call; a persisted jitted solver
    # makes a repeated concrete steady_state reuse the compile. Pin the behaviour
    # (not the wall time): one cache entry, reused across params, bit-identical
    # re-call, and the gradient path bypasses the cache. Nothing here depends on
    # the plant's size, so it runs on the single CSTR, whose IFT gradient has the
    # closed form dA*/dk = -(Q/V) / (Q/V + k)^2.
    plant = make_cstr_plant()
    params = plant.default_parameters()
    assert not plant._steady_jit_cache                 # empty before first solve
    r1 = plant.steady_state(params, tol=1e-10)
    assert bool(r1.converged)
    np.testing.assert_allclose(np.asarray(r1.state), _cstr_steady(float(params[0])),
                               rtol=1e-8)
    assert len(plant._steady_jit_cache) == 1           # compiled + cached once
    # A swept-params call reuses the SAME compiled solver (rhs reads params as an
    # argument), so no new entry is added.
    r2 = plant.steady_state(params.at[0].multiply(1.001), tol=1e-10)
    assert bool(r2.converged) and len(plant._steady_jit_cache) == 1
    # Same-params re-call is bit-identical (the cached compiled solve).
    r3 = plant.steady_state(params, tol=1e-10)
    assert float(jnp.max(jnp.abs(r1.state - r3.state))) == 0.0
    # Under a gradient the call is traced, so it takes the IFT path, NOT the
    # concrete cache -- no concrete entry is added.
    g = jax.grad(lambda p: plant.steady_state(p, tol=1e-10).state[0])(params)
    k = float(params[0])
    assert float(g[0]) == pytest.approx(-0.1 / (0.1 + k) ** 2, rel=1e-8)
    assert len(plant._steady_jit_cache) == 1


def _recycle_loop_plant(net):
    """A mixer -> CSTR -> 50/50 splitter loop on the A -> B model (V = 100),
    fed Q = 10 of A = 1; the splitter's other half recycles to the mixer."""
    from aquakin.plant import CSTRUnit, MixerUnit, Plant, RatioSplitter
    from aquakin.plant.influent import InfluentSeries

    plant = Plant("loop", time_unit="s")
    plant.add_unit(MixerUnit(name="mix", input_port_names=["fresh", "recycle"], model=net))
    plant.add_unit(CSTRUnit(name="tank", model=net, volume=100.0,
                            input_port_names=["inlet"], conditions={"T": 293.15}))
    plant.add_unit(RatioSplitter(name="split", model=net,
                                 output_port_ratios={"out_product": 0.5,
                                                     "out_recycle": 0.5}))
    plant.add_influent("feed", InfluentSeries(
        t=jnp.asarray([0.0, 100.0]), Q=jnp.asarray([10.0, 10.0]),
        C=jnp.asarray([[1.0, 0.0], [1.0, 0.0]]), model=net), to="mix.fresh")
    plant.connect("mix", "tank")
    plant.connect("tank", "split")
    plant.connect("split.out_recycle", "mix.recycle")
    return plant


def test_colored_steady_state_on_a_recycle_loop_matches_closed_form(simple_model):
    # A mixer -> CSTR -> 50/50 splitter loop (simple A -> B model, V = 100,
    # fresh feed Q = 10 of A = 1). The recycle only raises the flow through the
    # tank; the overall balance gives A = Q / (Q + k V) = 0.5, B = 0.5. The
    # colored PTC needs the cached recycle map, which this loop has.
    plant = _recycle_loop_plant(simple_model)
    colored = plant.steady_state(tol=1e-10, colored_jacobian=True)
    assert plant._recycle._recycle_map_constant is True  # the colored path ran
    assert bool(colored.converged)
    np.testing.assert_allclose(np.asarray(colored.state), [0.5, 0.5], rtol=1e-8)
    dense = _recycle_loop_plant(simple_model).steady_state(tol=1e-10)
    np.testing.assert_allclose(np.asarray(colored.state), np.asarray(dense.state),
                               rtol=1e-10)


def test_colored_steady_state_gradient_is_the_dense_gradient(simple_model):
    # The coloured PTC is built from concrete arrays; under jax.grad the solve is
    # traced, so on the recycle loop colored_jacobian=True builds nothing and
    # takes the dense path and its implicit-function-theorem tangent. The
    # overall balance A = Q / (Q + k V) gives dA/dk = -Q V / (Q + k V)^2.
    plant = _recycle_loop_plant(simple_model)
    params = plant.default_parameters()
    k = float(params[0])

    def steady_A(p, colored):
        return plant.steady_state(p, tol=1e-10, colored_jacobian=colored).state[0]

    g_colored = jax.grad(steady_A)(params, True)
    assert plant._colored._steady_builder is None
    assert plant._recycle._recycle_map_constant is None  # no concrete probe ran
    assert float(g_colored[0]) == pytest.approx(-1000.0 / (10.0 + 100.0 * k) ** 2, rel=1e-8)
    assert float(g_colored[0]) == float(jax.grad(steady_A)(params, False)[0])


def test_colored_steady_state_rejected_by_its_guard_is_the_dense_solve(simple_model, monkeypatch):
    # With the sparsity pattern cut to the diagonal, the coloured Jacobian misses
    # the tank's A -> B coupling, the guard against the dense Jacobian rejects
    # it, and colored_jacobian=True solves exactly as the dense PTC does: through
    # the plant's cached compiled solve.
    dense = _recycle_loop_plant(simple_model).steady_state(tol=1e-10)

    reject_colored_pattern(monkeypatch)
    plant = _recycle_loop_plant(simple_model)
    with pytest.warns(RuntimeWarning, match="falling back to dense"):
        colored = plant.steady_state(tol=1e-10, colored_jacobian=True)
    builder, _n, ok = plant._colored._steady_builder
    assert ok is False and builder is None
    assert bool(dense.converged) and bool(colored.converged)
    np.testing.assert_array_equal(np.asarray(colored.state), np.asarray(dense.state))
    assert colored.iterations == dense.iterations
    assert len(plant._steady_jit_cache) == 1


def _fold_cstr_plant(net):
    """A CSTR (Q/V = 0.1, feed A = 10) with substrate-inhibited uptake
    k[A]/(1 + [A]^2). Steady states solve 0.1 (10 - A) = k A / (1 + A^2), so
    k(A) = 0.1 (10 - A)(1 + A^2) / A along the branch; its high-A arm ends in a
    fold at the local maximum k ~ 2.604 (A ~ 4.78)."""
    from aquakin.plant import CSTRUnit, Plant
    from aquakin.plant.influent import InfluentSeries

    plant = Plant("fold", time_unit="s")
    plant.add_unit(CSTRUnit(name="tank", model=net, volume=100.0,
                            input_port_names=["inlet"], conditions={"T": 293.15}))
    plant.add_influent("feed", InfluentSeries(t=jnp.asarray([0.0, 100.0]),
                                              Q=jnp.asarray([10.0, 10.0]),
                                              C=jnp.asarray([[10.0], [10.0]]), model=net),
                       to="tank.inlet")
    return plant


def test_plant_steady_state_arclength_rung_reports_past_fold(substrate_inhibition):
    # From the high branch at k = 2 (A = 7.3166, the root above the fold) toward
    # k = 3, past the fold: the operating branch does not reach the target, so the
    # ladder reports it as not existing and returns the last point before the nose.
    from scipy.optimize import brentq

    plant = _fold_cstr_plant(substrate_inhibition)
    p_known = plant.default_parameters()
    assert float(p_known[0]) == 2.0
    a_known = brentq(lambda a: 0.1 * (10.0 - a) - 2.0 * a / (1.0 + a * a), 4.79, 10.0)
    ss = plant.steady_state(p_known.at[0].set(3.0), y0=jnp.asarray([1.0e4]), max_iter=8,
                            dt0=1.0, scale_floor=1.0, fallback=False,
                            continuation_from=(p_known, jnp.asarray([a_known])),
                            continuation_kwargs={"max_continuation_steps": 1})
    assert ss.method == "past_fold"
    assert not bool(ss.converged) and ss.operating_point_exists is False
    # The returned state is a steady state on the high arm short of the nose: the
    # k it solves for lies between the known k = 2 and the fold's k ~ 2.604.
    a = float(ss.state[0])
    k_of_a = 0.1 * (10.0 - a) * (1.0 + a * a) / a
    assert 1.14 < a < a_known
    assert 2.5 < k_of_a <= 2.6044


@pytest.mark.slow
def test_bsm2_steady_state_matches_forward():
    # BSM2 -- the 167-state plant with the long-SRT anaerobic digester, the stiff
    # case a plain Newton root-find stalls on. PTC reaches it and agrees with the
    # forward reference.
    from aquakin.plant.bsm import bsm2_warm_start
    from aquakin.plant.bsm.bsm2 import bsm2_constant_influent, bsm2_parameters, build_bsm2
    asm1 = aquakin.load_model("asm1")
    adm1 = aquakin.load_model("adm1")
    # The default settler (lumped TSS + soluble holdup). With the Takács
    # interface flux, before the per-state positivity limit, healthy-step dt
    # growth and stall restart (issue #627) PTC needed ~100 iterations here,
    # erratically, and ran past 400 on Linux CI; it then took ~37, so the cap
    # below has a wide margin.
    plant = build_bsm2(asm1_model=asm1, adm1_model=adm1)
    plant.add_influent("feed", bsm2_constant_influent(asm1))
    y0 = bsm2_warm_start(plant)
    params = bsm2_parameters(asm1, adm1)
    ss = plant.steady_state(params, y0=y0)
    assert ss.method == "ptc" and bool(ss.converged)
    assert int(ss.iterations) <= 150
    assert float(ss.residual) < 1e-5
    # The forward reference stops on PTC's own criterion, held 1e-8 tight (the
    # default norm test stops while the digester's slow states still move).
    fwd = plant.run_to_steady_state(params, y0=y0, criterion="scaled_residual", tol=1e-8,
                                    max_time=2000.0, max_steps=800_000)
    assert bool(fwd.converged) and float(fwd.residual) <= 1e-8
    # The scaled residuals here (PTC ~3e-10, forward ~4e-9) put the two states
    # ~1e-7 apart, relative, over every state above 1e-3; 1e-6 leaves a margin.
    a, b = np.asarray(ss.state), np.asarray(fwd.state)
    big = np.abs(a) > 1e-3
    assert np.max(np.abs(b[big] - a[big]) / np.abs(a[big])) < 1e-6


def test_ptc_line_search_bounds_finite_blowup():
    # A step whose residual blows up by a large but *finite* factor (a Newton
    # overshoot from a flat region) must be bounded, not only a non-finite one.
    # Cubic dy/dt = p - y^3 (root y*=1): from y0=0.01 the Jacobian -3y^2 is ~0, so a
    # large dt0 makes the full step overshoot to y~3e3 where the residual is ~1e7x
    # the start. With the default divergence_factor the backtracking line search
    # shrinks the step until its residual is within divergence_factor times the best
    # residual so far, so the iterate stays bounded (here y~26); with
    # divergence_factor=inf (no bound) the full overshoot is taken. Deterministic:
    # it checks the step-bounding logic, not a convergence count.
    def rhs(y, p):
        return p - y ** 3
    y0 = jnp.array([0.01])
    p = jnp.array([1.0])
    kw = dict(dt0=1e6, scale_floor=1.0, nonneg=False)
    bounded, *_ = ptc_forward(rhs, p, y0, max_iter=1, divergence_factor=1000.0, **kw)
    jumped, *_ = ptc_forward(rhs, p, y0, max_iter=1, divergence_factor=jnp.inf, **kw)
    assert jnp.isfinite(bounded[0])
    assert abs(float(bounded[0])) < 100.0      # overshoot backtracked to within bound
    assert float(jumped[0]) > 1e3              # full overshoot taken without the bound
    # The bounding does not break convergence: the guarded solve still finds y*=1.
    res = solve_steady_state(rhs, p, y0, dt0=1e6, scale_floor=1.0, nonneg=False,
                             tol=1e-10)
    assert bool(res.converged)
    np.testing.assert_allclose(np.asarray(res.state), [1.0], atol=1e-6)


def test_ptc_positivity_limit_is_per_state():
    # A near-zero state driven hard negative must not throttle the rest of the
    # step (issue #627). Here state 0 sits at 1e-6 with a constant sink, state 1
    # is one Newton step from its root 2. A common fraction-to-boundary step
    # length (0.95 * 1e-6 / |dy_0|) would leave state 1 essentially unmoved; the
    # per-state limit cuts only state 0, to 5% of its value, and state 1 takes
    # its full step.
    def rhs(y, p):
        return jnp.array([-1.0 + 0.0 * y[0], 2.0 - y[1]])

    y, _, k, _ = ptc_forward(rhs, None, jnp.array([1e-6, 1.0]), dt0=1e8, max_iter=1,
                             scale_floor=1.0)
    assert int(k) == 1
    np.testing.assert_allclose(float(y[0]), 0.05e-6, rtol=1e-6)
    np.testing.assert_allclose(float(y[1]), 2.0, rtol=1e-6)


def test_ptc_growth_floor_escapes_slow_plateau():
    # dy/dt = 1 - y from y=0 with a tiny dt0: every step is a clean full step but
    # the residual falls only by the fraction dt/(1+dt), so pure SER
    # (growth_floor=1) grows dt just as slowly and is still far from the root
    # at the cap. The healthy-step growth floor doubles dt per clean step.
    def rhs(y, p):
        return 1.0 - y

    kw = dict(dt0=1e-3, scale_floor=1.0, tol=1e-10)
    *_, k_ser, conv_ser = ptc_forward(rhs, None, jnp.array([0.0]), growth_floor=1.0, **kw)
    y, _, k, conv = ptc_forward(rhs, None, jnp.array([0.0]), **kw)
    assert not bool(conv_ser) and int(k_ser) == 400
    assert bool(conv) and int(k) < 30
    np.testing.assert_allclose(float(y[0]), 1.0, atol=1e-8)


@pytest.mark.parametrize("ser_norm", ["mean", "max"])
def test_ptc_ser_norm_choices_converge(ser_norm):
    def rhs(y, p):
        return 1.0 - y

    y, _, _, conv = ptc_forward(rhs, None, jnp.array([0.0]), dt0=1e-3, scale_floor=1.0,
                                tol=1e-10, ser_norm=ser_norm)
    assert bool(conv)
    np.testing.assert_allclose(float(y[0]), 1.0, atol=1e-8)


def test_ptc_rejects_unknown_ser_norm():
    with pytest.raises(ValueError, match="ser_norm"):
        ptc_forward(lambda y, p: -y, None, jnp.array([1.0]), ser_norm="l2")


def test_ptc_stall_restart_returns_to_best_iterate():
    # With the line-search bound off, the first step of the cubic (see
    # test_ptc_line_search_bounds_finite_blowup) overshoots to y~3e3, a worse
    # residual. With stall_patience=1 that non-improving step triggers a restart
    # from the best iterate (the start) at a tenth of dt, and the solve then
    # converges in fewer iterations than riding out the overshoot.
    def rhs(y, p):
        return 1.0 - y ** 3

    kw = dict(dt0=1e6, scale_floor=1.0, nonneg=False, divergence_factor=jnp.inf)
    held, *_ = ptc_forward(rhs, None, jnp.array([0.01]), max_iter=1, stall_patience=1, **kw)
    jumped, *_ = ptc_forward(rhs, None, jnp.array([0.01]), max_iter=1, stall_patience=0, **kw)
    assert float(held[0]) == pytest.approx(0.01)
    assert float(jumped[0]) > 1e3
    y, _, k_restart, conv = ptc_forward(rhs, None, jnp.array([0.01]), stall_patience=1,
                                        tol=1e-10, **kw)
    *_, k_ride, conv_ride = ptc_forward(rhs, None, jnp.array([0.01]), stall_patience=0,
                                        tol=1e-10, **kw)
    assert bool(conv) and bool(conv_ride)
    assert int(k_restart) < int(k_ride)
    np.testing.assert_allclose(float(y[0]), 1.0, atol=1e-8)


@pytest.mark.slow
def test_bsm2_steady_state_per_state_scaling_converges_competitively():
    # The default per-state pseudo-time / residual floor (max(|y0|, 1e-6)) gives
    # every state a magnitude-consistent scale, so the SER ramp is not throttled by
    # the over-damped small-magnitude states. With the old simple step-acceptance
    # guard this roughly halved the PTC iteration count vs the flat scalar floor;
    # the backtracking line-search PTC now does much of that step-size control
    # itself, so the per-state advantage is real but narrow (and the exact count is
    # platform-sensitive at the few-iteration level, since the line search's
    # accept/reject hinges on floating-point residual comparisons). So this guards
    # the two STABLE invariants -- both floors converge, to the SAME operating
    # point -- and that per-state scaling is not a material iteration regression,
    # rather than asserting a brittle strict iteration win.
    from aquakin.plant.bsm import bsm2_warm_start
    from aquakin.plant.bsm.bsm2 import bsm2_constant_influent, bsm2_parameters, build_bsm2
    asm1 = aquakin.load_model("asm1")
    adm1 = aquakin.load_model("adm1")
    # Pinned to the per-species settler without soluble holdup: this compares the
    # two scale floors, and needs a plant on which the flat floor converges. With
    # the lumped-TSS + holdup settler and the Takács interface flux the flat floor
    # stalls near the root on many starts (issue #627): the layers below the feed
    # all reach the same TSS, which puts the steady state on a kink of the Takacs
    # min(flux) between equal neighbours, and an unscaled Newton step chatters
    # across it. The per-state default converges there (see
    # test_bsm2_steady_state_matches_forward).
    plant = build_bsm2(asm1_model=asm1, adm1_model=adm1,
                       settler_composition_mode="per_species",
                       settler_soluble_holdup=False)
    plant.add_influent("feed", bsm2_constant_influent(asm1))
    y0 = bsm2_warm_start(plant)
    params = bsm2_parameters(asm1, adm1)

    default = plant.steady_state(params, y0=y0)                # per-state floor
    flat = plant.steady_state(params, y0=y0, scale_floor=1.0)  # old behaviour
    assert bool(default.converged) and bool(flat.converged)
    # Competitive, not a regression: per-state scaling does not take materially
    # more iterations than the flat floor. The generous band tolerates the
    # few-iteration platform jitter while still failing loudly if a future change
    # makes per-state scaling pathological (e.g. doubling the count).
    assert int(default.iterations) <= int(flat.iterations) * 1.3 + 5
    # ... and the same operating point (scaling changes the path, not the root).
    rel = float(jnp.max(jnp.abs(default.state - flat.state)
                        / (jnp.abs(flat.state) + 1e-9)))
    assert rel < 1e-4


@pytest.mark.slow
def test_steady_state_sensitivity_helper(bsm1):
    """``plant.steady_state_sensitivity`` returns the exact IFT output sensitivity
    in either AD direction from a single steady-state solve. Forward and reverse
    give the same result; it matches a ``jax.grad`` and a ``jax.jacfwd`` through
    ``steady_state`` (the IFT tangent is a ``custom_jvp``, so both AD directions
    flow through it) and finite differences; the elasticity option is finite."""
    plant, asm1, y0 = bsm1
    base = plant.default_parameters()
    si = asm1.species_index

    def out_fn(y):
        sb = plant.states_by_unit(y)
        return jnp.array([sb["tank5"][si["SNH"]], sb["tank5"][si["SNO"]]])

    Sf = np.asarray(plant.steady_state_sensitivity(
        base, y0=y0, output_fn=out_fn, mode="forward"))
    Sr = np.asarray(plant.steady_state_sensitivity(
        base, y0=y0, output_fn=out_fn, mode="reverse"))
    assert Sf.shape == (2, base.shape[0])
    # forward and reverse are the same exact sensitivity
    assert np.allclose(Sf, Sr, rtol=1e-7, atol=1e-12)

    # matches a gradient through the solve, and finite differences
    i = plant.parameter_index("asm1.muA")
    th = float(base[i])

    def scalar(theta):
        s = plant.steady_state(base.at[i].set(theta), y0=y0).state
        return plant.states_by_unit(s)["tank5"][si["SNO"]]

    g = float(jax.grad(scalar)(th))
    fwd = float(jax.jacfwd(scalar)(th))
    h = th * 1e-4
    fd = (scalar(th + h) - scalar(th - h)) / (2.0 * h)
    assert fwd == pytest.approx(g, rel=1e-7)          # both IFT, same root
    assert float(Sf[1, i]) == pytest.approx(g, rel=1e-7)
    assert float(Sf[1, i]) == pytest.approx(float(fd), rel=1e-4)  # FD floor

    # a parameter subset (wrt) equals the full computation's selected columns
    wrt = ["asm1.muH", "asm1.muA", "asm1.etag"]
    widx = [plant.parameter_index(w) for w in wrt]
    Sw = np.asarray(plant.steady_state_sensitivity(
        base, y0=y0, output_fn=out_fn, wrt=wrt, mode="forward"))
    assert Sw.shape == (2, len(wrt))
    assert np.allclose(Sw, Sf[:, widx], rtol=1e-7, atol=1e-12)

    # state= (a pre-solved steady state) skips the internal solve, same result
    ss = plant.steady_state(base, y0=y0).state
    Ss = np.asarray(plant.steady_state_sensitivity(
        base, state=ss, output_fn=out_fn, mode="forward"))
    assert np.allclose(Ss, Sf, rtol=1e-7, atol=1e-12)

    E = plant.steady_state_sensitivity(base, y0=y0, output_fn=out_fn,
                                       elasticity=True)
    assert bool(jnp.all(jnp.isfinite(E)))


@pytest.mark.slow
def test_steady_state_dgsm_matches_dgsm(bsm1):
    """plant.steady_state_dgsm screens the steady state globally (DGSM) by reusing
    the IFT helper per sample. With the same Sobol seed it draws the same points
    and applies the same Sobol total-index formula as the generic aquakin.dgsm, so
    the bounds are identical -- just computed more cheaply (one dF/dy factorisation
    per sample). The convergence() sample-size study runs from the retained
    per-sample data."""
    plant, asm1, y0 = bsm1
    base = plant.default_parameters()
    si = asm1.species_index
    screen = ["asm1.muH", "asm1.muA", "asm1.etag", "asm1.bA"]
    idx = [plant.parameter_index(s) for s in screen]
    val = np.array([float(base[i]) for i in idx])
    ranges = np.array([[v * 0.75, v * 1.25] for v in val])

    def out_fn(y):
        sb = plant.states_by_unit(y)
        return jnp.array([sb["tank5"][si["SNH"]], sb["tank5"][si["SNO"]]])

    res = plant.steady_state_dgsm(
        ranges, output_fn=out_fn, output_names=["SNH", "SNO"],
        wrt=screen, n_samples=32, seed=0, y0=y0)
    assert res.sobol_total_bound.shape == (2, 4)
    assert res.n_samples == 32

    # same Sobol points + DGSM formula as aquakin.dgsm => identical bounds
    def fn_snh(x):
        pp = base.at[jnp.asarray(idx)].set(jnp.asarray(x))
        s = plant.steady_state(pp, y0=y0).state
        return plant.states_by_unit(s)["tank5"][si["SNH"]]

    d = aquakin.dgsm(fn_snh, ranges, input_names=screen, n_samples=32, seed=0,
                     diff=aquakin.DifferentiationConfig(mode="reverse"))
    mine, theirs = dict(res.ranked("SNH")), dict(d.ranked())
    for s in screen:
        assert mine[s] == pytest.approx(theirs[s], rel=1e-6, abs=1e-12)

    # convergence (sample-size study): running bound + MC std error vs sample count
    counts, bound, se = res.convergence()
    assert bound.shape == (len(counts), 2, 4)
    assert se.shape == bound.shape
    j = res.input_names.index("asm1.muA")               # dominant input
    assert float(se[-1, 0, j]) < float(se[0, 0, j])     # std error shrinks with N


def test_steady_state_dgsm_normal_input(bsm1):
    """The Gaussian-prior input path (``InputDistribution("normal")``) samples each
    parameter in its calibration-transform space (log-normal for a rate) and
    bounds the Sobol index with the sigma^2 Poincare constant in place of the
    uniform (b-a)^2/pi^2. It runs end-to-end, records the per-parameter Poincare
    constant on the result, and convergence() re-aggregates on it consistently."""
    plant, asm1, y0 = bsm1
    base = plant.default_parameters()
    si = asm1.species_index
    screen = ["asm1.muH", "asm1.muA", "asm1.bA"]
    idx = [plant.parameter_index(s) for s in screen]
    val = np.array([float(base[i]) for i in idx])
    ranges = np.array([[v * 0.7, v * 1.4] for v in val])     # read as a +-2sigma band
    transforms = [asm1.parameter_transforms.get(s.split(".")[1], "none")
                  for s in screen]

    def out_fn(y):
        return jnp.array([plant.states_by_unit(y)["tank5"][si["SNO"]]])

    res = plant.steady_state_dgsm(
        ranges, output_fn=out_fn, output_names=["SNO"], wrt=screen,
        n_samples=16, seed=0, y0=y0,
        inputs=aquakin.InputDistribution("normal", transforms=transforms))
    assert res.poincare is not None and res.poincare.shape == (3,)
    # the band [lo,hi] is +-2sigma in transform space => sigma_z = (t(hi)-t(lo))/4,
    # so for a positive_log rate the Poincare constant is (log(1.4/0.7)/4)^2.
    expected = (np.log(1.4 / 0.7) / 4.0) ** 2
    assert np.allclose(np.asarray(res.poincare), expected, rtol=1e-6)
    assert np.all(np.isfinite(np.asarray(res.sobol_total_bound)))

    # convergence() recomputes the bound from the retained per-sample data using
    # the SAME Poincare constant, so its last prefix matches the headline bound.
    counts, bound, se = res.convergence()
    assert np.allclose(np.asarray(bound[-1]),
                       np.asarray(res.sobol_total_bound), rtol=1e-6, equal_nan=True)

    # A Gaussian screen needs one transform per screened parameter
    with pytest.raises(ValueError, match="has 2 transforms for 3 screened inputs"):
        plant.steady_state_dgsm(
            ranges, output_fn=out_fn, wrt=screen, n_samples=8, seed=0, y0=y0,
            inputs=aquakin.InputDistribution("normal", transforms=transforms[:2]))


def test_dgsm_cond_filter_and_with_cond_factor():
    """The near-singular-Jacobian filter (the heavy-tail robustification) drops the
    samples it should and re-aggregation reuses the retained per-sample data. Fast
    and deterministic -- exercises the aggregation directly, no plant solve."""
    from aquakin.plant.sensitivity import SteadyStateDGSMResult, _cond_mask, _dgsm_aggregate
    rng = np.random.default_rng(0)
    N, m, k = 200, 1, 3
    grad = rng.normal(size=(N, m, k))
    grad[0] = 1.0e6                       # one near-singular sample: huge sensitivity
    grad_sq = grad ** 2
    outputs = rng.normal(size=(N, m))
    cond = np.full(N, 1.0e10)
    cond[0] = 1.0e20                      # ... at a near-singular Jacobian
    rng2 = np.ones(k)

    mask = _cond_mask(cond, cond_factor=100.0)
    assert not bool(mask[0]) and bool(mask[1:].all())
    assert bool(_cond_mask(cond, None).all())          # None keeps everything

    b_filt, *_ = _dgsm_aggregate(grad_sq, outputs, rng2, sample_mask=mask)
    b_all, *_ = _dgsm_aggregate(grad_sq, outputs, rng2)   # includes the huge sample
    assert np.all(b_filt < b_all)                      # the outlier inflates the mean

    res = SteadyStateDGSMResult(
        input_names=["a", "b", "c"], output_names=["o"],
        sobol_total_bound=jnp.asarray(b_all), std_error=jnp.zeros((m, k)),
        nu=jnp.zeros((m, k)), output_variance=jnp.zeros(m),
        ranges=jnp.asarray(np.tile([0.0, 1.0], (k, 1))),
        n_samples=N, seed=0, grad_sq=jnp.asarray(grad_sq),
        outputs=jnp.asarray(outputs), n_valid=jnp.full(m, N),
        cond=jnp.asarray(cond), cond_factor=None)
    res2 = res.with_cond_factor(100.0)                 # re-aggregate, no re-solve
    assert int(res2.n_valid[0]) == N - 1
    np.testing.assert_allclose(np.asarray(res2.sobol_total_bound),
                               np.asarray(b_filt), rtol=1e-12)


@pytest.mark.slow
def test_bsm2_digester_forward_scaled_residual_matches_ptc():
    """On the BSM2 anaerobic digester (ADM1, 3400 m3, 35 C, the published feed),
    run_to_steady_state(criterion="scaled_residual") meets the PTC tolerance on
    the PTC criterion and lands on the PTC root. The default norm test, started
    from the published steady state, stops almost at once with a scaled residual
    many orders above it, which is what made the two look inconsistent."""
    from aquakin.plant import InfluentSeries, Plant
    from aquakin.plant.digester import ADM1DigesterUnit

    # The published BSM2 digester feed and steady state (Gernaey et al. 2014).
    q_feed, v_liq = 178.4674, 3400.0
    feed = {
        "S_aa": 0.04388, "S_IC": 0.0079326, "S_IN": 0.0019721, "S_I": 0.028067,
        "X_ch": 3.7236, "X_pr": 15.9235, "X_li": 8.047, "X_I": 17.0106,
        "S_an": 0.0052101,
    }
    ref_ss = {
        "S_su": 0.012394, "S_aa": 0.0055432, "S_fa": 0.10741, "S_va": 0.012333,
        "S_bu": 0.014003, "S_pro": 0.017584, "S_ac": 0.089315, "S_ch4": 0.05549,
        "S_IC": 0.095149, "S_IN": 0.094468, "S_I": 0.13087, "X_c": 0.10792,
        "X_ch": 0.020517, "X_pr": 0.08422, "X_li": 0.043629, "X_su": 0.31222,
        "X_aa": 0.93167, "X_fa": 0.33839, "X_c4": 0.33577, "X_pro": 0.10112,
        "X_ac": 0.67724, "X_h2": 0.28484, "X_I": 17.2162, "S_gas_ch4": 1.6535,
        "S_gas_co2": 0.01354,
    }
    adm1 = aquakin.load_model("adm1")
    si = adm1.species_index
    plant = Plant("digester", time_unit="d")
    plant.add_unit(ADM1DigesterUnit(name="digester", model=adm1, volume=v_liq,
                                    conditions={"T": 308.15}, input_port_names=["feed"]))
    plant.add_influent("feed", InfluentSeries.constant(adm1, Q=q_feed, **feed),
                       to="digester.feed")
    C0 = np.asarray(adm1.default_concentrations()).copy()
    for k, v in ref_ss.items():
        C0[si[k]] = v
    y0 = plant.initial_state(overrides={"digester": jnp.asarray(C0)})

    tol, floor = 1e-8, 1e-6
    ptc = plant.steady_state(y0=y0, tol=tol, scale_floor=floor)
    assert ptc.method == "ptc" and ptc.converged and ptc.residual <= tol

    fwd = plant.run_to_steady_state(y0=y0, criterion="scaled_residual", tol=tol,
                                    scale_floor=floor)
    assert fwd.converged and fwd.residual <= tol
    a, b = np.asarray(ptc.state), np.asarray(fwd.state)
    big = np.abs(a) > 1e-3
    assert np.max(np.abs(b[big] - a[big]) / np.abs(a[big])) < 1e-6

    norm = plant.run_to_steady_state(y0=y0, scale_floor=floor, criterion="norm")
    assert norm.converged and norm.residual > 1e3 * tol  # the gap the option closes


def test_steady_state_default_floor_is_per_unit(simple_model):
    """The default steady-state scale floor is each state's warm-start
    magnitude, floored at a millionth of the largest warm-start value of its
    own unit, so a state that starts at zero is scaled in its unit's units:
    here a tank at 1000 floors its empty species at 1e-3 and a tank at 2 at
    2e-6, where a fixed absolute floor would give both 1e-6. An explicit
    ``scale_floor`` is returned as given."""
    from aquakin.plant import CSTRUnit, Plant

    plant = Plant("two_tanks", time_unit="s")
    for name in ("big", "small"):
        plant.add_unit(
            CSTRUnit(name=name, model=simple_model, volume=100.0, input_port_names=["inlet"],
                     conditions={"T": 293.15})
        )  # fmt: skip
    plant.connect("big.out", "small.inlet")
    y0 = plant.initial_state(
        overrides={"big": jnp.asarray([1000.0, 0.0]), "small": jnp.asarray([2.0, 0.0])}
    )
    floor = plant.states_by_unit(plant._steady_scale_floor(y0, None))
    np.testing.assert_allclose(floor["big"], [1000.0, 1e-3], rtol=1e-12)
    np.testing.assert_allclose(floor["small"], [2.0, 2e-6], rtol=1e-12)
    assert plant._steady_scale_floor(y0, 0.5) == 0.5


# --- what "converged" means: a root, unique, of the clamped states only -------


def test_ptc_does_not_call_a_state_growing_without_bound_a_steady_state():
    """``dy/dt = p`` has no root, yet its residual relative to ``|y|`` falls below
    any ``tol`` once ``y`` is large enough; the Newton-step check refuses it. The
    same rate with a slow sink, ``dy/dt = p - 1e-3 y``, has the root ``1000 p``,
    which the check accepts."""
    grows = solve_steady_state(lambda y, p: p + 0.0 * y, jnp.array([2.0]), jnp.array([1.0]))
    assert float(grows.residual) <= 1e-6
    assert not bool(grows.converged)

    settles = solve_steady_state(
        lambda y, p: p - 1e-3 * y, jnp.array([2.0]), jnp.array([1.0]), tol=1e-12
    )
    assert bool(settles.converged)
    np.testing.assert_allclose(np.asarray(settles.state), [2000.0], rtol=1e-9)


def _conserving(y, k):
    """``A -> B`` with no flow: ``A + B`` is conserved, so ``dF/dy`` is singular."""
    return jnp.array([-k * y[0], k * y[0]])


def test_ptc_on_a_singular_jacobian_is_not_converged():
    """Every ``(0, c)`` is a root of :func:`_conserving`, so a returned point
    is not the steady state of anything in particular: not converged."""
    res = solve_steady_state(_conserving, 0.1, jnp.array([1.0, 0.0]))
    assert not bool(res.converged)


@pytest.mark.parametrize(
    "derivative",
    [jax.grad, jax.jacfwd, lambda f: jax.jit(jax.grad(f))],
    ids=["grad", "jacfwd", "jit-grad"],
)
def test_the_gradient_of_a_steady_state_with_a_singular_jacobian_is_refused(derivative):
    """The implicit-function derivative does not exist on a continuum of roots:
    it raises, in either AD direction and under ``jit``, instead of returning NaN."""
    import equinox as eqx

    def loss(k):
        return solve_steady_state(_conserving, k, jnp.array([1.0, 0.0])).state[1]

    with pytest.raises((eqx.EquinoxRuntimeError, jax.errors.JaxRuntimeError), match="singular"):
        jax.block_until_ready(derivative(loss)(0.1))


def test_ptc_nonneg_mask_leaves_the_unmasked_states_free():
    """``dy/dt = p - y`` has the root ``p = (1, -2)``: a mask clamping only the
    first state reaches it exactly, a full clamp cannot reach the second."""
    p = jnp.array([1.0, -2.0])
    y0 = jnp.array([0.5, 0.5])
    masked = solve_steady_state(lambda y, q: q - y, p, y0, nonneg=jnp.array([True, False]), tol=1e-12)
    assert bool(masked.converged)
    np.testing.assert_allclose(np.asarray(masked.state), [1.0, -2.0], rtol=1e-10)
    clamped = solve_steady_state(lambda y, q: q - y, p, y0, nonneg=True, tol=1e-12)
    assert not bool(clamped.converged)
    assert float(clamped.state[1]) >= 0.0


def test_ptc_nonneg_mask_must_have_one_entry_per_state():
    with pytest.raises(ValueError, match=r"a \(2,\) boolean mask; got shape \(3,\)"):
        ptc_forward(lambda y, q: q - y, jnp.ones(2), jnp.ones(2), nonneg=jnp.ones(3, bool))


def test_arclength_lands_on_the_target_parameters():
    """The chemostat's operating point at the target is ``S = K D / (mu - D)``,
    ``X = Y (S_in - S)`` = (30, 81). The branch is landed within ``s_tol`` of the
    target and then moved onto it, so the state agrees to the corrector's
    tolerance, not to ``s_tol``'s 1e-4 (it returned 30.003 before)."""
    from aquakin.integrate.steady import arclength_continuation_solve

    def rhs(y, p):
        S, X = y
        mu, K, Y, D, S_in = p
        g = mu * S / (K + S)
        return jnp.array([D * (S_in - S) - g * X / Y, (g - D) * X])

    def exact(p):
        mu, K, Y, D, S_in = p
        S = K * D / (mu - D)
        return jnp.array([S, Y * (S_in - S)])

    known = jnp.array([2.0, 5.0, 0.5, 0.5, 100.0])
    target = jnp.array([1.0, 20.0, 0.3, 0.6, 300.0])
    res = arclength_continuation_solve(rhs, known, exact(known), target)
    assert res.status == "converged"
    # The corrector stops at a scaled residual below 1e-6 (1/time) on rates of
    # order 0.1-1, so the state is within ~1e-6 relative of the root.
    np.testing.assert_allclose(np.asarray(res.state), [30.0, 81.0], rtol=1e-6)


def _pi_cstr(make_cstr_plant):
    """The single CSTR with a PI loop holding ``A`` at 0.8. At steady state
    ``0.1 (1 - A) - 0.1 A + kLa (2 - A) = 0`` gives ``kLa = 0.05``, so the
    integral (``kLa - offset``) is ``-0.15``, and ``B = k A / 0.1 = 0.8``."""
    from aquakin.plant import Aeration

    return make_cstr_plant(
        aeration=Aeration(
            do_setpoint=0.8, species="A", do_sat=2.0, Kp=2.0, Ti=5.0, Tt=2.0,
            kla_offset=0.2, kla_min=0.0, kla_max=1.0,
        )
    )


def test_plant_steady_state_reaches_a_negative_controller_integral_under_jit(make_cstr_plant):
    """The non-negativity clamp is for concentrations: the PI integral, signed,
    reaches its negative root under ``jit`` (where there is no forward fallback to
    rescue it), and the implicit-function gradient there is the closed form's,
    ``dA/dsetpoint = 1`` and ``dA/dk = 0``."""
    plant = _pi_cstr(make_cstr_plant)
    p0 = plant.default_parameters()

    def run(q):
        res = plant.steady_state(params=q, tol=1e-10)
        return res.state, res.converged

    state, converged = jax.jit(run)(p0)
    assert bool(converged)
    np.testing.assert_allclose(np.asarray(state), [0.8, 0.8, -0.15], rtol=1e-8)
    unclamped = plant.steady_state(tol=1e-10, fallback=False, nonneg=False)
    np.testing.assert_allclose(np.asarray(unclamped.state), [0.8, 0.8, -0.15], rtol=1e-8)

    jac = jax.jacfwd(lambda q: plant.steady_state(params=q, tol=1e-10).state)(p0)
    sp = plant.parameter_index("tank_aeration.setpoint")
    k = plant.parameter_index("simple_decay.A_to_B.k")
    assert float(jac[0, sp]) == pytest.approx(1.0, rel=1e-6)
    assert float(jac[0, k]) == pytest.approx(0.0, abs=1e-8)


def _zero_flow_cstr(simple_model):
    """The single CSTR with no flow through it: a batch ``A -> B`` from ``(1, 0)``."""
    from aquakin.plant import CSTRUnit, Plant
    from tests.helpers import constant_feed

    plant = Plant("batch", time_unit="s")
    plant.add_unit(CSTRUnit(name="tank", model=simple_model, volume=100.0,
                            input_port_names=["inlet"], conditions={"T": 293.15}))
    plant.add_influent("feed", constant_feed(simple_model, Q=0.0), to="tank.inlet")
    return plant


def test_plant_steady_state_of_a_tank_with_no_flow_keeps_its_mass(simple_model):
    """With no flow ``A + B`` is conserved and every ``(0, c)`` is a root. PTC
    once reported ``(8e-6, 999)`` as converged; it is now not converged, and the
    forward fallback runs the batch to ``A -> 0`` with ``A + B = 1``."""
    plant = _zero_flow_cstr(simple_model)
    with pytest.warns(RuntimeWarning, match="not determined .a tank with no flow through it"):
        direct = plant.steady_state(fallback=False)
    assert not direct.converged
    res = plant.steady_state()
    assert res.method == "ptc->forward"
    assert res.converged
    A, B = (float(v) for v in res.state)
    total = A + B
    assert total == pytest.approx(1.0, rel=1e-8)
    assert A < 1e-4


def test_plant_steady_state_gradient_with_no_flow_is_refused(simple_model):
    """The implicit-function gradient of a non-unique steady state raises
    instead of returning NaN for every state."""
    import equinox as eqx

    plant = _zero_flow_cstr(simple_model)
    with pytest.raises((eqx.EquinoxRuntimeError, jax.errors.JaxRuntimeError), match="singular"):
        jax.jacfwd(lambda q: plant.steady_state(params=q).state)(plant.default_parameters())


def test_a_held_heat_balance_temperature_keeps_a_unique_steady_state(simple_model):
    """With no inflow carrying a temperature, the heat-balance tank's ``T`` is
    held (its Jacobian row and rate are exactly 0): the steady state is unique
    given it, so PTC converges, and the gradient is the closed form
    ``dA/dk = -0.1 / (0.1 + k)^2 = -2.5`` (it was NaN)."""
    from aquakin.plant import HeatBalanceTemperature
    from tests.helpers import single_cstr_plant

    plant = single_cstr_plant(simple_model)
    plant.set_temperature_model(HeatBalanceTemperature())
    res = plant.steady_state(fallback=False, tol=1e-10)
    assert res.converged
    np.testing.assert_allclose(np.asarray(res.state), [0.5, 0.5, 293.15], rtol=1e-8)
    k = plant.parameter_index("simple_decay.A_to_B.k")
    g = jax.grad(lambda q: plant.steady_state(q, tol=1e-10).state[0])(plant.default_parameters())
    assert float(g[k]) == pytest.approx(-2.5, rel=1e-6)


def _chemostat_rhs(y, p):
    S, X = y
    mu, K, Y, D, S_in = p
    g = mu * S / (K + S)
    return jnp.array([D * (S_in - S) - g * X / Y, (g - D) * X])


def _chemostat_exact(p):
    mu, K, Y, D, S_in = p
    S = K * D / (mu - D)
    return jnp.array([S, Y * (S_in - S)])


def test_arclength_state_is_differentiable_through_the_call():
    """``jax.jacfwd`` and ``jax.grad`` taken through ``arclength_continuation_solve``
    give the chemostat's closed-form sensitivity ``d(S, X)/dp``, which a central
    finite difference of the call and natural-parameter continuation's gradient
    agree with. The loop runs on the parameters' values, so it no longer reads
    a traced ``float``; the implicit-function rule supplies the derivative."""
    from aquakin.integrate.steady import arclength_continuation_solve, continuation_solve

    known = jnp.array([2.0, 5.0, 0.5, 0.5, 100.0])
    target = jnp.array([1.0, 20.0, 0.3, 0.6, 300.0])

    def arclength(p):
        return arclength_continuation_solve(
            _chemostat_rhs, known, _chemostat_exact(known), p
        ).state

    exact = np.asarray(jax.jacfwd(_chemostat_exact)(target))
    forward = np.asarray(jax.jacfwd(arclength)(target))
    # The root is within ~1e-6 relative of the closed form (the corrector's
    # tolerance), and the derivative is the IFT's at that root, so the entries
    # that are exactly zero in closed form (dS/dY, dS/dS_in) come out of order
    # 1e-6 against derivatives of order 1-100.
    np.testing.assert_allclose(forward, exact, rtol=1e-5, atol=1e-5)
    reverse = np.asarray(jax.grad(lambda p: arclength(p)[1])(target))
    np.testing.assert_allclose(reverse, exact[1], rtol=1e-5, atol=1e-5)

    # Central difference of the call itself, step 1e-4 relative: truncation
    # O(h^2) ~ 1e-8 and the corrector's 1e-6-relative root over 2h ~ 1e-2
    # relative at worst, so 2e-2.
    h = 1e-4 * np.abs(np.asarray(target))
    for j in range(target.shape[0]):
        e = jnp.zeros_like(target).at[j].set(h[j])
        fd = (np.asarray(arclength(target + e)) - np.asarray(arclength(target - e))) / (2 * h[j])
        np.testing.assert_allclose(forward[:, j], fd, rtol=2e-2, atol=1e-3)

    def natural(p):
        return continuation_solve(_chemostat_rhs, known, _chemostat_exact(known), p, tol=1e-10).state

    # As against the closed form: the zero entries are of order 1e-6.
    np.testing.assert_allclose(
        forward, np.asarray(jax.jacfwd(natural)(target)), rtol=1e-5, atol=1e-5
    )


# --- What an unconverged steady state says ------------------------------------


def _held_film_plant(n_layers=2, **film):
    """One asm1 tank with a held film too coarse to stay aerobic: its deepest
    layer's hydrolysable solids build up without limit."""
    from aquakin import Aeration
    from aquakin.plant.ifas import IFASUnit

    model = aquakin.load_model("asm1")
    plant = aquakin.Plant("film", time_unit="d")
    plant.add_unit(IFASUnit(
        "tank", model, volume=1000.0, input_port_names=["in"], conditions={"T": 293.15},
        aeration=Aeration(do_setpoint=2.0), specific_surface_area=500.0, fill_fraction=0.4,
        biofilm_thickness=5e-4, n_layers=n_layers, **film,
    ))
    feed = {"SI": 30.0, "SS": 69.5, "XS": 202.0, "XB_H": 28.0, "SNH": 31.0, "SALK": 7.0}
    plant.add_influent("f", model.influent(feed, Q=2000.0), to="tank.in")
    return plant


def _steady_warnings(run):
    """``run()`` and the text of each steady-state warning it gives."""
    from aquakin.plant.steady_report import SteadyStateWarning

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = run()
    return result, [w for w in caught if issubclass(w.category, SteadyStateWarning)]


def test_a_held_film_that_never_settles_names_its_deepest_layer():
    plant = _held_film_plant()
    result, caught = _steady_warnings(lambda: plant.steady_state(fallback_kwargs={"max_time": 200.0}))
    assert not result.converged
    assert len(caught) == 1  # one for the solve, not one per fallback
    text = str(caught[0].message)
    assert text.startswith("Plant.steady_state did not converge. Still changing, by up to 0.00")
    assert "tank.film2.XS" in text and "rising by" in text and "per d" in text
    assert "use more than 2 layers (n_layers), or give the film's own solids as biofilm_initial" in text
    assert caught[0].filename == __file__  # points at the caller's line


def test_run_to_steady_state_names_what_is_still_changing():
    plant = _held_film_plant()
    result, caught = _steady_warnings(
        lambda: plant.run_to_steady_state(max_time=200.0, criterion="scaled_residual"))
    assert not result.converged
    assert len(caught) == 1
    assert str(caught[0].message).startswith("Plant.run_to_steady_state did not converge. Still changing")
    assert "tank.film2.XS" in str(caught[0].message)
    assert caught[0].filename == __file__


def test_a_converged_steady_state_says_nothing():
    result, caught = _steady_warnings(lambda: _held_film_plant(8).steady_state())
    assert result.converged and not caught


def test_a_past_fold_result_says_there_is_no_steady_state(substrate_inhibition):
    from scipy.optimize import brentq

    plant = _fold_cstr_plant(substrate_inhibition)
    known = plant.default_parameters()
    a_known = brentq(lambda a: 0.1 * (10.0 - a) - 2.0 * a / (1.0 + a * a), 4.79, 10.0)
    result, caught = _steady_warnings(lambda: plant.steady_state(
        known.at[0].set(3.0), y0=jnp.asarray([1.0e4]), max_iter=8, dt0=1.0, scale_floor=1.0,
        fallback=False, continuation_from=(known, jnp.asarray([a_known])),
        continuation_kwargs={"max_continuation_steps": 1}))
    assert result.method == "past_fold"
    assert len(caught) == 1 and "turns back before it reaches them" in str(caught[0].message)
    assert "Still changing" not in str(caught[0].message)


def test_a_gradient_through_an_unconverged_steady_state_still_runs(make_cstr_plant):
    """The warning reads the state outside the derivative, which stays the
    implicit one at the returned state: dA/dk = -A / (Q/V + k) there."""
    plant = make_cstr_plant()
    params = plant.default_parameters()

    def outlet(p):
        return plant.steady_state(p, y0=jnp.array([3.0, 1.0]), max_iter=1, fallback=False).state[0]

    (a, grad), caught = _steady_warnings(lambda: jax.value_and_grad(outlet)(params))
    k = float(params[0])
    assert abs(float(a) - 0.1 / (0.1 + k)) > 1e-3  # not the steady state
    assert float(grad[0]) == pytest.approx(-float(a) / (0.1 + k), rel=1e-9)
    assert len(caught) == 1


def test_the_states_named_are_those_changing_fastest_for_their_size(substrate_inhibition):
    from aquakin.plant.steady_report import still_changing

    plant = _held_film_plant()
    names = [f"tank.{n}" for n in plant.state_names()["tank"]]
    state, rate = np.ones(len(names)), np.zeros(len(names))
    state[names.index("tank.SI")] = 1e6
    rate[names.index("tank.SI")] = 100.0  # the largest rate, the smallest change for its size
    rate[names.index("tank.SS")] = -2.0
    rate[names.index("tank.SNH")] = 0.5  # a quarter of the fastest: not named
    text = still_changing(plant, state, rate, 1e-6)
    assert text == "Still changing, by up to 2 of its own value per d: tank.SS (at 1, falling by 2 per d)."
    state[names.index("tank.SNO")] = np.nan
    assert still_changing(plant, state, rate, 1e-6) == (
        "Not finite, or changing at a rate that is not: tank.SNO.")


@pytest.mark.parametrize("film, entry, rate, advice", [
    ({}, "film2.XS", 1.0, "give the film's own solids as biofilm_initial"),
    ({"seeded": True}, "film2.XS", 1.0, "check the solids in biofilm_initial"),
    ({}, "film2.XS", -1.0, None),
    ({}, "XS", 1.0, None),
    ({"dynamic_thickness": True, "biofilm_density": 1e4}, "film2.XS", 1.0, None),
])
def test_a_held_film_advises_only_on_solids_that_build_up_in_it(film, entry, rate, advice):
    if film.pop("seeded", False):
        film["biofilm_initial"] = aquakin.load_model("asm1").default_concentrations()
    said = _held_film_plant(**film).units["tank"].steady_state_advice(entry, rate)
    assert said is None if advice is None else advice in said


def test_only_a_biomass_is_named_as_washed_out():
    """Nitrate gone with the nitrifiers is not a population, and a plant state that
    belongs to no unit has none."""
    from aquakin.plant.steady_report import _is_population

    plant = _held_film_plant()
    names = ["tank.XB_A", "tank.film2.XB_H", "tank.SNO", "elsewhere.XB_A"]
    assert [_is_population(plant, n) for n in names] == [True, True, False, False]
