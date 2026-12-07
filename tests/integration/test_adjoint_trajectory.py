"""Tests for the adjoint trajectory of the stable discrete adjoint.

``esdirk_adjoint_trajectory`` records the state cotangent ``lam(t) = dg/dy(t)``
of an output at the end of a solve, as the discrete-adjoint backward sweep
crosses each requested time. Checked against the closed form of a linear system
(``lam(t) = expm(A^T (T - t)) w``), against the gradients of the same discrete
solve from ``esdirk_adjoint_solve``, and against the segment-chained adjoint of
a time-forced system.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aquakin import AdjointTrajectory, esdirk_adjoint_solve, esdirk_adjoint_trajectory

# A non-stiff linear system: dy/dt = (p0 * A) y, with A coupling three states.
_A = jnp.array([[-1.0, 0.3, 0.0], [0.2, -0.5, 0.1], [0.0, 0.4, -0.8]])
_Y0 = jnp.array([1.0, 0.5, 0.2])
_P = jnp.array([1.0])
_T = 2.0
_TEVAL = jnp.array([0.0, 0.5, 1.2, _T])
_W = jnp.array([0.3, 1.0, -2.0])
_TIGHT = dict(rtol=1e-10, atol=1e-12)


def _linear_rhs(t, y, p):
    return p[0] * (_A @ y)


def _forced_rhs(t, y, p):
    # A time-forced, non-stiff field: the forcing makes the adjoint depend on t.
    return jnp.array([-p[0] * y[0] + jnp.sin(t), p[0] * y[0] - p[1] * y[1]])


def test_linear_adjoint_matches_matrix_exponential():
    """lam(t) = expm(A^T (T - t)) w for a linear system, to a decade above rtol,
    and lam(T) is the output's cotangent itself."""
    out = esdirk_adjoint_trajectory(_linear_rhs, _Y0, _P, (0.0, _T), _TEVAL, _W, **_TIGHT)
    assert isinstance(out, AdjointTrajectory)
    expected = np.stack(
        [np.asarray(jax.scipy.linalg.expm(_A.T * (_T - t))) @ np.asarray(_W) for t in _TEVAL]
    )
    np.testing.assert_allclose(out.lam, expected, rtol=1e-8, atol=1e-10)
    np.testing.assert_array_equal(out.lam[-1], _W)
    np.testing.assert_allclose(out.t, _TEVAL, rtol=0, atol=0)
    states = np.stack([np.asarray(jax.scipy.linalg.expm(_A * t)) @ np.asarray(_Y0) for t in _TEVAL])
    np.testing.assert_allclose(out.states, states, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("time_dependent", [False, True])
def test_gradients_equal_the_stable_adjoint_of_the_same_solve(time_dependent):
    """lam(t0), y0_grad and params_grad equal jax.grad through esdirk_adjoint_solve
    (the same forward solve and backward sweep), so they agree to round-off."""
    kw = dict(time_dependent=time_dependent, order=3, **_TIGHT)
    y0 = jnp.array([1.0, 0.2])
    p = jnp.array([0.7, 0.3])
    w = jnp.array([1.0, -0.5])
    te = jnp.array([0.0, 1.0, 3.0])
    out = esdirk_adjoint_trajectory(_forced_rhs, y0, p, (0.0, 3.0), te, w, **kw)

    def g(y0_, p_):
        return esdirk_adjoint_solve(_forced_rhs, y0_, p_, (0.0, 3.0), te, **kw)[-1] @ w

    gy0, gp = jax.grad(g, argnums=(0, 1))(y0, p)
    np.testing.assert_allclose(out.y0_grad, gy0, rtol=1e-12, atol=0)
    np.testing.assert_allclose(out.lam[0], gy0, rtol=1e-12, atol=0)
    np.testing.assert_allclose(out.params_grad, gp, rtol=1e-12, atol=0)


def test_intermediate_adjoint_matches_segment_chaining():
    """lam at an intermediate time equals the y0-gradient of a fresh solve over
    the rest of the span started at the trajectory's own state there, to a
    decade or two above the solve tolerance (the step sequences differ)."""
    p = jnp.array([0.7, 0.3])
    w = jnp.array([1.0, -0.5])
    te = jnp.array([0.0, 1.0, 3.0])
    kw = dict(time_dependent=True, **_TIGHT)
    out = esdirk_adjoint_trajectory(_forced_rhs, jnp.array([1.0, 0.2]), p, (0.0, 3.0), te, w, **kw)
    seg = jax.grad(lambda ya: esdirk_adjoint_solve(_forced_rhs, ya, p, (1.0, 3.0), **kw) @ w)(
        out.states[1]
    )
    np.testing.assert_allclose(out.lam[1], seg, rtol=1e-8, atol=1e-10)


def test_several_outputs_share_one_forward_solve():
    """Rows of an (m, n) cotangent give the same lam as one call per row, and a
    callable output gives the same as its gradient passed as an array."""
    rows = jnp.stack([_W, jnp.array([1.0, 0.0, 0.0])])
    both = esdirk_adjoint_trajectory(_linear_rhs, _Y0, _P, (0.0, _T), _TEVAL, rows, **_TIGHT)
    assert both.lam.shape == (2, 4, 3)
    for i in range(2):
        one = esdirk_adjoint_trajectory(_linear_rhs, _Y0, _P, (0.0, _T), _TEVAL, rows[i], **_TIGHT)
        np.testing.assert_allclose(both.lam[i], one.lam, rtol=1e-13, atol=0)
        np.testing.assert_allclose(both.params_grad[i], one.params_grad, rtol=1e-13, atol=0)
    by_fn = esdirk_adjoint_trajectory(
        _linear_rhs, _Y0, _P, (0.0, _T), _TEVAL, lambda y: jnp.stack([y @ _W, y[0]]), **_TIGHT
    )
    np.testing.assert_allclose(by_fn.lam, both.lam, rtol=1e-13, atol=0)
    # A scalar output's gradient at the final state: d(y . y)/dy(T) = 2 y(T).
    sq = esdirk_adjoint_trajectory(
        _linear_rhs, _Y0, _P, (0.0, _T), _TEVAL, lambda y: y @ y, **_TIGHT
    )
    np.testing.assert_allclose(sq.lam[-1], 2 * sq.states[-1], rtol=1e-13, atol=0)


def test_low_memory_and_jit_give_the_saved_stage_result():
    """The low-memory stage recompute and a jitted call give the saved-stage lam."""
    base = esdirk_adjoint_trajectory(_linear_rhs, _Y0, _P, (0.0, _T), _TEVAL, _W, **_TIGHT)
    low = esdirk_adjoint_trajectory(
        _linear_rhs, _Y0, _P, (0.0, _T), _TEVAL, _W, low_memory=True, **_TIGHT
    )
    np.testing.assert_allclose(low.lam, base.lam, rtol=1e-10, atol=1e-13)
    jitted = jax.jit(
        lambda p: esdirk_adjoint_trajectory(_linear_rhs, _Y0, p, (0.0, _T), _TEVAL, _W, **_TIGHT)
    )(_P)
    np.testing.assert_allclose(jitted.lam, base.lam, rtol=1e-13, atol=0)


def test_rejects_an_unknown_option_and_a_misshapen_cotangent():
    with pytest.raises(TypeError, match="unexpected keyword argument 'tol'"):
        esdirk_adjoint_trajectory(_linear_rhs, _Y0, _P, (0.0, _T), _TEVAL, _W, tol=1e-6)
    with pytest.raises(ValueError, match=r"cotangent must have shape \(3,\) or \(m, 3\)"):
        esdirk_adjoint_trajectory(_linear_rhs, _Y0, _P, (0.0, _T), _TEVAL, jnp.ones(2))
    with pytest.raises(ValueError, match="t_eval must lie within t_span"):
        esdirk_adjoint_trajectory(_linear_rhs, _Y0, _P, (0.0, _T), jnp.array([3.0]), _W)
