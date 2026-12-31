"""Forward (variational) sensitivity solve: integrate ``S = dy/dtheta`` with ``y``.

Computing ``d(output)/d(params)`` through a stiff reactor solve by ordinary AD
breaks down. Reverse mode (``jax.grad`` through the solve) returns non-finite
values above an integrator-step threshold, an overflow in the backward
accumulation. Forward mode (``jax.jvp`` / ``jax.jacfwd`` through the solve)
stays finite at any step, but once the step outgrows the fastest reaction
timescale it differentiates a solve that damps the unresolved fast modes, and so
loses accuracy. The workaround for both is a global ``dtmax`` cap that forces
tiny steps over the *whole* solve even though the tight step is only needed in
small, local stiff regions.

Classical forward sensitivity analysis removes the cap. The sensitivity
``S = dy/dtheta`` obeys the variational equation

    dS/dt = J(y, theta, t) . S + f_theta(y, theta, t),
        J = df/dy  (n x n),   f_theta = df/dtheta  (n x p)

so it can be integrated *alongside* the state ``y`` as one augmented system
``z = [y; vec(S)]``. The adaptive step controller is then made to bound the
error of ``S`` as well as ``y``, so it tightens the step only where the
sensitivity is stiff and runs free elsewhere -- no global cap. Column ``k`` of
the sensitivity RHS is exactly a JVP of ``f`` evaluated at the shared
linearisation point ``(y, theta)``::

    (dS/dt)[:, k] = J . S[:, k] + f_theta[:, k]
                  = jvp(f, (y, theta), (S[:, k], e_k))[1]

so no explicit Jacobian is formed; the augmented RHS is ``f(y)`` plus ``p``
JVPs of ``f`` (the JVP's primal yields ``f(y)`` for free).

This module implements the *augmented-system* form: a Kvaerno ESDIRK +
``PIDController`` whose error norm covers ``S`` (no ``dtmax`` cap), with the
solver and controller built through the shared
``build_implicit_solver`` / ``build_step_controller`` helpers
(``aquakin.integrate._common``) so this solve uses the same decoupled-Newton
configuration as the forward and discrete-adjoint paths (an
:class:`~aquakin.integrate._config.IntegratorConfig` gives the ESDIRK and the
step-growth cap; a reactor passes its own). With ``shared_factor`` the per-step
implicit solve uses the factorisation-sharing "simultaneous corrector": one
``(I - gamma.dt.J)`` factorisation is reused across the ``S`` columns, the
block-arrow :class:`~aquakin.integrate._simultaneous_corrector.SimultaneousCorrector`
injected as the root finder's linear solver, so the many-parameter case scales
weakly with the parameter count. Without it the dense augmented Jacobian is used,
which is exact and the right choice for one or a few sensitivity parameters.

References
----------
- Hindmarsh, A.C. et al. (2005). SUNDIALS: Suite of Nonlinear and
  Differential/Algebraic Equation Solvers. ACM TOMS 31(3), 363-396. (CVODES
  forward sensitivity; simultaneous vs staggered corrector.)
- Maly, T. & Petzold, L.R. (1996). Numerical methods and software for
  sensitivity analysis of DAE systems.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import Any

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from aquakin.integrate._cache import solver_cache_key
from aquakin.integrate._common import (
    build_implicit_solver,
    reactor_settings_key,
    validate_C0_params,
    validate_t_eval,
)
from aquakin.integrate._config import IntegratorConfig, SolverAttributes
from aquakin.integrate._simultaneous_corrector import SimultaneousCorrector
from aquakin.integrate._solver import (
    check_solve_result,
    configured_solver,
    landing_save_times,
    recording_step_controller,
    sample_times,
    saved_steps,
    solve_status,
    state_scaled_atol,
    with_controller_state,
    with_switches_passed,
)
from aquakin.integrate.negative_check import check_saved_states
from aquakin.integrate.reactor_parameters import parameter_model
from aquakin.integrate.reused_jacobian import ReusedJacobianKvaerno3
from aquakin.integrate.trace_release import program_added

# The label a failed reactor sensitivity solve is reported under.
_SENS_WHAT = "forward-sensitivity solve"

# Floor on the per-parameter error-control scale ``|theta_k|`` of a parameter
# that is not zero, so a subnormal value cannot overflow the tolerance. Far
# below any physical rate constant. A parameter at exactly 0 has the scale 1
# (:func:`parameter_scale`).
_SCALE_FLOOR = 1e-12


def resolve_sens_indices(model, sens_params) -> jnp.ndarray:
    """Resolve ``sens_params`` (names or indices) to a flat integer index array.

    Parameters
    ----------
    model : CompiledModel
        Provides ``param_index`` / ``parameters`` for name resolution.
    sens_params : sequence of str or int
        Free-parameter names (namespaced) or integer positions in ``params``.

    Returns
    -------
    jnp.ndarray
        Integer indices into the flat parameter vector, shape ``(k,)``.
    """
    if sens_params is None or len(sens_params) == 0:
        raise ValueError("sens_params must be a non-empty list of names or indices.")
    idx: list[int] = []
    for item in sens_params:
        if isinstance(item, str):
            if item not in model.param_index:
                raise KeyError(f"Unknown parameter '{item}'. Available: {model.parameters}")
            idx.append(model.param_index[item])
        else:
            i = int(item)
            if not (0 <= i < model.n_params):
                raise IndexError(
                    f"Sensitivity parameter index {i} out of range [0, {model.n_params})."
                )
            idx.append(i)
    return jnp.asarray(idx, dtype=jnp.int64 if jax.config.x64_enabled else jnp.int32)


def prepare_sensitivity(model, C0, params) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Coerce and validate a flat-state reactor's ``C0`` and ``params``.

    ``BatchReactor`` and ``PlugFlowReactor`` open their forward-sensitivity
    solve with it. (``BiofilmReactor`` coerces its *layered*
    ``(n_comp, n_species)`` state differently and so keeps its own.)

    Parameters
    ----------
    model : CompiledModel
        The reactor's model, for the shape validation.
    C0, params : array-like
        Initial state and full parameter vector.

    Returns
    -------
    tuple
        ``(C0, params)`` as arrays.

    Raises
    ------
    ValueError
        If either shape does not match the model.
    """
    C0 = jnp.asarray(C0)
    params = jnp.asarray(params)
    validate_C0_params(model, C0, params)
    return C0, params


@dataclass(frozen=True)
class SensitivityConfig:
    """Error control of a forward-sensitivity solve.

    Taken as ``options=`` by every reactor's ``solve_sensitivity``. The
    defaults follow CVODES: the sensitivity is held to the state's relative
    tolerance and to ``atol / |theta_k|`` (see :func:`sensitivity_atol`).

    Parameters
    ----------
    rtol : float, optional
        Relative tolerance on the sensitivity. Defaults to the reactor's
        ``rtol`` (the CVODES default).
    atol : float or array, optional
        Absolute tolerance on the sensitivity, one value or one per sensitivity
        parameter. Defaults to the reactor's ``atol / |theta_k|``.
    param_scale : float or array, optional
        The typical size of each parameter, which replaces ``|theta_k|`` in that
        default. A parameter whose value is exactly 0 has the size 1, in its own
        unit; give the size of one that is close to 0 only because it is nearly
        switched off. Ignored when ``atol`` is given.
    shared_factor : bool, optional
        Factor the shared diagonal block once per step and substitute across
        the sensitivity columns (the CVODES simultaneous corrector). ``None``
        selects it for more than one sensitivity parameter.
    """

    rtol: float | None = None
    atol: Any = None
    param_scale: Any = None
    shared_factor: bool | None = None


@dataclass(frozen=True)
class SensitivityRequest:
    """The sensitivity a reactor's ``solve_sensitivity`` call asks for, resolved.

    Built by :func:`sensitivity_request` from the call's arguments and passed
    whole to :meth:`ForwardSensitivityMixin._forward_sensitivity_solve`.

    Attributes
    ----------
    free_idx : jnp.ndarray
        ``(k,)`` flat indices of the sensitivity parameters.
    shared_factor : bool
        Whether the simultaneous corrector is used.
    sens_rtol : float or None
        Relative tolerance on ``S``; ``None`` uses the state's.
    sens_atol, param_scale : array-like or None
        Absolute tolerance on ``S`` and the per-parameter scale; see
        :func:`sensitivity_atol`.
    pattern : callable or None
        Returns the structural ``(n, n)`` pattern of ``df/dy`` when the step
        is coloured: the corrector then forms its blocks from the pattern's
        colours and factorizes ``D`` with the solver the pattern calls for
        (:meth:`~aquakin.integrate._simultaneous_corrector.SimultaneousCorrector.colored`).
        A callable, so the trace runs only when a solve is compiled. A reactor
        sets it only where ``shared_factor`` is true.
    """

    free_idx: jnp.ndarray
    shared_factor: bool
    sens_rtol: float | None
    sens_atol: ArrayLike | None
    param_scale: ArrayLike | None
    pattern: Callable[[], np.ndarray] | None = None

    def corrector(self, ndof: int) -> bool | SimultaneousCorrector:
        """The ``shared_factor`` argument of :func:`augmented_forward_sensitivity`:
        the coloured corrector when a pattern is set, else the plain flag."""
        if self.pattern is not None:
            return SimultaneousCorrector.colored(self.pattern(), int(self.free_idx.shape[0]))
        return self.shared_factor


def sensitivity_request(model, sens_params, options: SensitivityConfig) -> SensitivityRequest:
    """Resolve a ``solve_sensitivity`` call's sensitivity arguments.

    ``sens_params`` names / indices become a flat index array, and a
    ``shared_factor`` left ``None`` is chosen: the CVODES simultaneous
    corrector pays off only for more than one sensitivity parameter.

    Parameters
    ----------
    model : CompiledModel or ReactorParameters
        What names the reactor's parameter vector, for the index resolution.
    sens_params : sequence of str or int
        Namespaced parameter names, or integer indices into ``params``.
    options : SensitivityConfig
        The call's tolerances and linear-solve choice.

    Returns
    -------
    SensitivityRequest

    Raises
    ------
    ValueError, KeyError, IndexError
        From :func:`resolve_sens_indices`.
    """
    free_idx = resolve_sens_indices(model, sens_params)
    shared_factor = options.shared_factor
    if shared_factor is None:
        shared_factor = free_idx.shape[0] > 1
    return SensitivityRequest(
        free_idx=free_idx,
        shared_factor=shared_factor,
        sens_rtol=options.rtol,
        sens_atol=options.atol,
        param_scale=options.param_scale,
    )


def parameter_scale(theta: ArrayLike) -> jnp.ndarray:
    """The default scale of each sensitivity parameter: ``|theta_j|``, or 1 at 0.

    A sensitivity is held to the state's tolerance over this scale. A parameter
    whose value is exactly 0 (a supply that is switched off) has no size of its
    own, and a scale near 0 would leave its sensitivity uncontrolled, so it gets
    1 in its own unit.

    Parameters
    ----------
    theta : array_like
        Values of the ``k`` sensitivity parameters, shape ``(k,)``.

    Returns
    -------
    jnp.ndarray
        The scales, shape ``(k,)``, all positive.
    """
    size = jnp.abs(jnp.asarray(theta, dtype=float))
    return jnp.where(size == 0.0, 1.0, jnp.maximum(size, _SCALE_FLOOR))


def sensitivity_atol(atol_y, theta, *, sens_atol=None, param_scale=None) -> jnp.ndarray:
    """Absolute error-control tolerance on the sensitivity ``S = dy/dtheta``.

    The CVODES default ``atol_S[j] = atol_y / scale_j`` with ``scale_j =
    |theta_j|``: after scaling by the parameter magnitude, ``S`` is controlled to
    the same relative accuracy as ``y``. Shared by the augmented (simultaneous
    corrector) and the staggered sensitivity solves, so the two control the same
    error.

    Parameters
    ----------
    atol_y : jnp.ndarray
        Absolute tolerance on the state, shape ``(ndof,)``.
    theta : jnp.ndarray
        Values of the ``k`` sensitivity parameters, shape ``(k,)``.
    sens_atol : float or array, optional
        A scalar or ``(k,)`` absolute tolerance on ``S`` that replaces the
        default.
    param_scale : array, optional
        Per-parameter scale ``scale_j``, shape ``(k,)`` (or a scalar). Defaults
        to :func:`parameter_scale`: ``|theta_j|``, or 1 for a parameter that is
        exactly 0. Ignored when ``sens_atol`` is given.

    Returns
    -------
    jnp.ndarray
        ``atol_S``, shape ``(k, ndof)``; row ``j`` is the tolerance on the
        sensitivity column of parameter ``j``.
    """
    atol_y = jnp.asarray(atol_y, dtype=float)
    k = int(theta.shape[0])
    if sens_atol is not None:
        per_param = jnp.broadcast_to(jnp.asarray(sens_atol, dtype=float), (k,))
        return per_param[:, None] * jnp.ones((1, atol_y.shape[0]))
    if param_scale is None:
        scale = parameter_scale(theta)
    else:
        scale = jnp.broadcast_to(jnp.asarray(param_scale, dtype=float), (k,))
    return atol_y[None, :] / scale[:, None]


#: The integrator :func:`augmented_forward_sensitivity` uses when none is given:
#: Kvaerno5 with diffrax's step growth, no ``dtmax`` cap and a million steps.
AUGMENTED_INTEGRATOR = IntegratorConfig(order=5, factormax=None, max_steps=1_000_000)


def augmented_forward_sensitivity(
    f_flat: Callable[[float, jnp.ndarray, jnp.ndarray], jnp.ndarray],
    y0_flat: jnp.ndarray,
    params: jnp.ndarray,
    free_idx: jnp.ndarray,
    *,
    t0: float,
    t1: float,
    t_eval: jnp.ndarray | None,
    rtol: float,
    atol_y: jnp.ndarray,
    sens_rtol: float | None = None,
    sens_atol=None,
    param_scale=None,
    shared_factor: bool | SimultaneousCorrector = False,
    integrator: IntegratorConfig = AUGMENTED_INTEGRATOR,
):
    """Integrate ``z = [y; S]`` with adaptive control over both blocks.

    The primal carries no ``dtmax`` cap; the controller bounds the sensitivity
    error directly, so ``S`` is finite and exact where a capped ``jacfwd`` /
    ``jacrev`` would be needed.

    Parameters
    ----------
    f_flat : callable
        The reactor RHS as a flat map ``(t, y_flat, params) -> dy_flat``. It must
        depend on ``params`` everywhere they enter -- including any
        parameter-dependent stoichiometry -- so the JVP captures the full
        sensitivity. ``t`` is the integration variable (time, or axial position
        for a PFR); a spatially uniform reactor ignores it. A
        :class:`~aquakin.integrate._solver.SampledCallable` (conditions
        interpolated between samples) has every step land on its samples, as
        the reactor's ``solve`` does.
    y0_flat : jnp.ndarray
        Initial state, flat shape ``(ndof,)``.
    params : jnp.ndarray
        Full parameter vector, shape ``(n_params,)``.
    free_idx : jnp.ndarray
        Integer indices (shape ``(k,)``) of the sensitivity parameters within
        ``params``.
    t0, t1 : float
        Integration interval.
    t_eval : jnp.ndarray, optional
        Times/positions at which to record the solution. ``None`` records the
        endpoint only.
    rtol : float
        Relative tolerance on the state block ``y``.
    atol_y : jnp.ndarray
        Absolute tolerance on ``y``, shape ``(ndof,)``.
    sens_rtol : float, optional
        Relative tolerance on ``S``. Defaults to ``rtol`` (the CVODES default
        ``rtol_S = rtol``).
    sens_atol : float or array, optional
        Absolute tolerance on ``S``. Default follows CVODES:
        ``atol_S[:, k] = atol_y / scale_k`` with ``scale_k = |theta_k|`` -- so
        ``S`` is controlled to the same relative accuracy as ``y`` after scaling
        by the parameter magnitude. A scalar or ``(k,)`` value overrides it.
    param_scale : array, optional
        Per-parameter scale ``scale_k`` used in the default ``sens_atol``.
        Defaults to :func:`parameter_scale`. Ignored if ``sens_atol`` is given.
    shared_factor : bool or SimultaneousCorrector, optional
        If ``True``, solve each stiff Newton step with the CVODES
        simultaneous-corrector
        (:class:`~aquakin.integrate._simultaneous_corrector.SimultaneousCorrector`):
        factorise the shared diagonal block ``D = I - gamma.dt.J`` once and
        forward-substitute across the ``S`` columns, instead of factorising the
        full ``n(1+k)`` augmented system. Exact (the Newton step is identical to
        the dense solve) and markedly cheaper for several parameters; for one or
        two parameters the dense ``False`` path is usually as fast or faster.
        A corrector given here is used as it is (the coloured one of
        :meth:`SimultaneousCorrector.colored`, for ``ndof`` and ``k`` of this
        solve).
    integrator : IntegratorConfig, optional
        The ``order`` (or ``solver``), ``persistent_newton``, ``factormax``,
        ``dtmax`` and ``max_steps`` of the solve. The default is Kvaerno5 with diffrax's step
        growth, no ``dtmax`` cap and a million steps; a reactor passes its own,
        so its sensitivity integrates as its ``solve`` does.

    Returns
    -------
    ts : jnp.ndarray
        Recorded times, shape ``(n_t,)``.
    y_traj : jnp.ndarray
        State trajectory, shape ``(n_t, ndof)``.
    S_traj : jnp.ndarray
        Sensitivity trajectory ``dy/dtheta``, shape ``(n_t, ndof, k)``.
    status : SolveStatus
        The solve's result with its last step
        (:func:`~aquakin.integrate._solver.solve_status`). A failed solve is
        returned, not raised; the caller checks it with :func:`~aquakin.integrate._solver.check_solve_result`.
    """
    ndof = int(y0_flat.shape[0])
    k = int(free_idx.shape[0])
    n_params = int(params.shape[0])

    # Unit parameter tangents: row j selects free parameter free_idx[j].
    E = jnp.zeros((k, n_params)).at[jnp.arange(k), free_idx].set(1.0)

    # Column-major augmented layout: z = [y (ndof); S_0 (ndof); ...; S_{k-1}].
    # Each sensitivity column is a contiguous ndof block, which is what makes the
    # block-arrow structure the simultaneous corrector exploits contiguous.
    def aug_rhs(t, z, args):
        p = args
        y = z[:ndof]
        S = z[ndof:].reshape(k, ndof)  # row j = sensitivity column j
        # Linearise f once at the shared point (y, theta): dy = f(y) (the primal,
        # computed once) and each sensitivity column is the same linear map
        # applied to (S_j, e_j). This is the variational RHS
        # dS_j/dt = J . S_j + f_theta_j without forming J.
        dy, f_jvp = jax.linearize(lambda yy, pp: f_flat(t, yy, pp), y, p)
        dS = jax.vmap(f_jvp, in_axes=(0, 0))(S, E)  # (k, ndof)
        return jnp.concatenate([dy, dS.reshape(-1)])

    z0 = jnp.concatenate([y0_flat, jnp.zeros(ndof * k)])

    # --- Error-control tolerances over the augmented state ----------------
    atol_y = jnp.broadcast_to(jnp.asarray(atol_y, dtype=float), (ndof,))
    # atol_S (k, ndof), row j for parameter j -- column-major to match z.
    atol_S = sensitivity_atol(
        atol_y, params[free_idx], sens_atol=sens_atol, param_scale=param_scale
    )
    sens_rtol_v = rtol if sens_rtol is None else sens_rtol

    atol_aug = jnp.concatenate([atol_y, atol_S.reshape(-1)])
    rtol_aug = jnp.concatenate(
        [jnp.full((ndof,), rtol, dtype=float), jnp.full((ndof * k,), sens_rtol_v, dtype=float)]
    )

    sc = None
    if isinstance(shared_factor, SimultaneousCorrector):
        sc = shared_factor
    elif shared_factor:
        sc = SimultaneousCorrector(ndof=ndof, n_sens=k)

    # Build the augmented-system solver + controller through the single-source-of-
    # truth helpers, so this solve shares the decoupled Newton + factormax config
    # the forward / discrete-adjoint paths use and cannot drift from them. ``order``
    # selects the ESDIRK (5 for the reactors, 3 for the stiff plant); the block-arrow
    # SimultaneousCorrector is the per-stage linear solver when shared_factor.
    # A supplied ``solver`` gets the corrector's root finder too, or it would
    # keep its own dense one and the corrector would go unused. The solver is the
    # one ``configured_solver`` gives, so ``persistent_newton`` reaches it as it
    # reaches the reactor's ``solve``.
    configured = configured_solver(integrator)
    if isinstance(configured, ReusedJacobianKvaerno3):
        raise ValueError(
            "solve_sensitivity cannot reuse the Jacobian: it factorizes the state and "
            "its sensitivities together at each step. Build the reactor without "
            "IntegratorConfig(reuse_jacobian=True) for it, or differentiate "
            "reactor.solve instead."
        )
    solver = build_implicit_solver(
        rtol,
        atol_aug,
        order=integrator.order,
        solver=configured,
        linear_solver=sc,
        force_root_finder=sc is not None,
    )
    saveat = diffrax.SaveAt(t1=True) if t_eval is None else diffrax.SaveAt(ts=jnp.asarray(t_eval))
    step_ts = sample_times(landing_save_times(f_flat, saveat, solver))
    controller = recording_step_controller(
        rtol_aug,
        atol_aug,
        factormax=integrator.factormax,
        dtmax=integrator.dtmax,
        step_ts=step_ts,
    )

    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(aug_rhs),
        solver,
        t0=jnp.asarray(t0, dtype=float),
        t1=jnp.asarray(t1, dtype=float),
        dt0=None,
        y0=z0,
        args=params,
        saveat=with_controller_state(saveat),
        stepsize_controller=controller,
        max_steps=integrator.max_steps,
        # A failed solve is returned with its result, which the caller checks
        # with check_solve_result (raising in the program logs Equinox's banner).
        throw=False,
    )
    ts, ys = saved_steps(sol)
    y_traj = ys[:, :ndof]
    # Column-major -> (n_t, ndof, k).
    S_traj = ys[:, ndof:].reshape(ys.shape[0], k, ndof).transpose(0, 2, 1)
    return ts, y_traj, S_traj, solve_status(with_switches_passed(sol, step_ts))


def build_jitted_sensitivity_solve(
    make_f_flat,
    free_idx: jnp.ndarray,
    *,
    has_t_eval: bool,
    rtol: float,
    sens_rtol,
    shared_factor: bool | SimultaneousCorrector,
    integrator: IntegratorConfig = AUGMENTED_INTEGRATOR,
):
    """Build a ``jax.jit``-compiled forward-sensitivity solve for reuse.

    Mirrors the per-call-signature jit caching of ``reactor.solve`` so repeated
    evaluations (a calibration loop, an ensemble) compile once and then run
    without re-tracing -- which is what makes the simultaneous-corrector speedup
    visible in practice.

    ``make_f_flat(condition_arrays) -> f_flat`` rebuilds the flat RHS from the
    (traced) condition arrays, so condition overrides do not stale the cache.
    The span ``t0`` / ``t1``, ``t_eval`` and the state's ``atol_y`` are runtime
    arguments (not closed over), so a solve to a new end time, at different
    sample times of the same shape, or from a start whose default ``atol`` is
    scaled to it (:func:`~aquakin.integrate._solver.state_scaled_atol`), reuses
    the same compiled function. ``integrator`` is the
    reactor's, which the solve integrates with, as its ``solve`` does.
    """
    if has_t_eval:

        @jax.jit
        def _solve(y0_flat, params, condition_arrays, atol_y, t0, t1, t_eval):
            return augmented_forward_sensitivity(
                make_f_flat(condition_arrays),
                y0_flat,
                params,
                free_idx,
                t0=t0,
                t1=t1,
                t_eval=t_eval,
                rtol=rtol,
                atol_y=atol_y,
                sens_rtol=sens_rtol,
                shared_factor=shared_factor,
                integrator=integrator,
            )

        return _solve

    @jax.jit
    def _solve(y0_flat, params, condition_arrays, atol_y, t0, t1):
        return augmented_forward_sensitivity(
            make_f_flat(condition_arrays),
            y0_flat,
            params,
            free_idx,
            t0=t0,
            t1=t1,
            t_eval=None,
            rtol=rtol,
            atol_y=atol_y,
            sens_rtol=sens_rtol,
            shared_factor=shared_factor,
            integrator=integrator,
        )

    return _solve


class ForwardSensitivityMixin(SolverAttributes):
    """The forward-sensitivity solve every reactor's ``solve_sensitivity`` runs.

    ``BatchReactor``, ``PlugFlowReactor`` and ``BiofilmReactor`` each supply
    their flat right-hand-side factory, state and span, and wrap the raw result
    in their own solution type; the tolerances, the cache key and the two solve
    paths are here, so they cannot drift between reactors. A reactor using it
    sets ``self._sens_jit_cache = {}`` in its constructor.
    """

    atol: float | jnp.ndarray
    _sens_jit_cache: dict

    def _forward_sensitivity_solve(
        self,
        make_f_flat: Callable,
        y0: jnp.ndarray,
        params: jnp.ndarray,
        cond: Any,
        request: SensitivityRequest,
        *,
        span: tuple[float, float],
        t_eval: ArrayLike | None,
        rhs_key: Hashable = (),
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Run a forward-sensitivity solve and return ``(ts, y_traj, S_traj)``.

        Two paths, matching the per-call jit caching of ``reactor.solve``:

        - **Non-default sensitivity tolerances** (``sens_atol`` or
          ``param_scale`` given) bypass the compile cache -- they would bloat
          the key -- and call :func:`augmented_forward_sensitivity` directly.
        - **The default path** is cached: a jitted solve from
          :func:`build_jitted_sensitivity_solve` is built once per key (the
          ``t_eval`` shape, the indices, ``shared_factor``, ``sens_rtol``,
          ``rhs_key``, the reactor's solver settings and its integrator) in
          ``self._sens_jit_cache`` and reused, called with the
          (runtime) conditions, span and ``t_eval``.

        Parameters
        ----------
        make_f_flat : Callable
            ``condition_arrays -> (t, y_flat, p) -> dy_flat`` flat RHS factory.
        y0 : jnp.ndarray
            Initial state in the reactor's own shape; flattened here, and
            ``self.atol`` broadcast to it (lowered for a start below the
            model's reference scale when ``self.atol_reference_scale`` is set).
        params : jnp.ndarray
            Full parameter vector.
        cond : pytree
            What ``make_f_flat`` takes at run time: the condition-field arrays
            (an axial reactor passes them with its inlet constants).
        request : SensitivityRequest
            The resolved sensitivity arguments.
        span : tuple of float
            ``(t0, t1)``, already checked increasing.
        t_eval : array-like or None
            Save times; ``None`` for the end point only.
        rhs_key : hashable
            What else ``make_f_flat`` compiles into the right-hand side that
            ``cond`` does not carry at run time (the axial reactors' inlet
            expressions), so a solve with another one compiles anew.

        Returns
        -------
        (ts, y_traj, S_traj)
            Raw solver output; the caller reshapes / wraps it into its
            solution type.

        Raises
        ------
        ValueError
            If ``t_eval`` is not 1-D, ascending and inside ``span``.
        RuntimeError
            If the solve fails (:func:`~aquakin.integrate._solver.check_solve_result`):
            a :class:`~aquakin.integrate.StepBudgetError` when it runs out of
            steps.
        """
        t0, t1 = span
        t_eval_arr = None if t_eval is None else jnp.asarray(t_eval)
        if t_eval_arr is not None:
            validate_t_eval(t_eval_arr, t0, t1)
        atol_y = jnp.asarray(
            state_scaled_atol(
                jnp.broadcast_to(jnp.asarray(self.atol, dtype=float), y0.shape).reshape(-1),
                y0,
                self.atol_reference_scale,
            )
        )
        y0_flat = y0.reshape(-1)
        free_idx = request.free_idx
        if request.sens_atol is not None or request.param_scale is not None:
            ts, y_traj, S_traj, result = augmented_forward_sensitivity(
                make_f_flat(cond),
                y0_flat,
                params,
                free_idx,
                t0=t0,
                t1=t1,
                t_eval=t_eval_arr,
                rtol=self.rtol,
                atol_y=atol_y,
                sens_rtol=request.sens_rtol,
                sens_atol=request.sens_atol,
                param_scale=request.param_scale,
                shared_factor=request.corrector(y0_flat.shape[0]),
                integrator=self.integrator,
            )
            return self._checked_sensitivity(y0, result, (ts, y_traj, S_traj))
        # The build compiles in ``rtol`` and the integrator, both settable after
        # construction, so the key holds the reactor's solver settings and the
        # integrator by value; a traced ``atol`` gives no key and builds afresh.
        settings = reactor_settings_key(self)
        cache_key = (
            None
            if settings is None
            else (
                None if t_eval_arr is None else tuple(t_eval_arr.shape),
                tuple(int(i) for i in free_idx),
                bool(request.shared_factor),
                request.pattern is not None,
                None if request.sens_rtol is None else float(request.sens_rtol),
                rhs_key,
                settings,
                solver_cache_key(self.integrator),
            )
        )
        jitted = None if cache_key is None else self._sens_jit_cache.get(cache_key)
        if jitted is None:
            program_added()
            jitted = build_jitted_sensitivity_solve(
                make_f_flat,
                free_idx,
                has_t_eval=t_eval_arr is not None,
                rtol=self.rtol,
                sens_rtol=request.sens_rtol,
                shared_factor=request.corrector(y0_flat.shape[0]),
                integrator=self.integrator,
            )
            if cache_key is not None:
                self._sens_jit_cache[cache_key] = jitted
        # The span goes in as float arrays, so an integer or a float end time
        # traces the same program.
        span_args = (jnp.asarray(t0, dtype=float), jnp.asarray(t1, dtype=float))
        if t_eval_arr is None:
            *outputs, result = jitted(y0_flat, params, cond, atol_y, *span_args)
        else:
            *outputs, result = jitted(y0_flat, params, cond, atol_y, *span_args, t_eval_arr)
        return self._checked_sensitivity(y0, result, tuple(outputs))

    def _checked_sensitivity(self, y0, result, outputs):
        """``outputs``, ``(ts, y_traj, S_traj)``, of a solve that succeeded; warns of a
        concentration that ends far below zero."""
        outputs = check_solve_result(result, outputs, max_steps=self.max_steps, what=_SENS_WHAT)
        check_saved_states(self, _SENS_WHAT, y0, outputs[1].reshape(-1, *y0.shape))
        return outputs


@dataclass
class ForwardSensitivityResult:
    """Result of :func:`forward_sensitivity`.

    Attributes
    ----------
    solution : object
        The reactor solution (``BatchSolution`` / ``PFRSolution`` /
        ``BiofilmSolution``) -- the usual, uncapped state trajectory.
    S : jnp.ndarray
        Sensitivity ``d(output)/d(theta)`` at the saved times, shape
        ``(n_t, n_species, n_sens_params)``. For a biofilm this is the bulk
        (measurable) sensitivity, aligned with ``solution.C``.
    sens_params : list[str]
        The sensitivity-parameter names (resolved to namespaced names).
    model : object
        The compiled model (for the name accessors).
    """

    solution: Any
    S: jnp.ndarray
    sens_params: list[str]
    model: Any

    def S_named(self, species: str) -> jnp.ndarray:
        """Sensitivity of one species over time, shape ``(n_t, n_sens_params)``."""
        if species not in self.model.species_index:
            raise KeyError(f"Unknown species '{species}'. Available: {self.model.species}")
        return self.S[:, self.model.species_index[species], :]

    def dC_dparam(self, species: str, param: str) -> jnp.ndarray:
        """Sensitivity of one species w.r.t. one parameter, shape ``(n_t,)``."""
        if param not in self.sens_params:
            raise KeyError(
                f"'{param}' is not a sensitivity parameter. Available: {self.sens_params}"
            )
        j = self.sens_params.index(param)
        return self.S_named(species)[:, j]


def forward_sensitivity(
    reactor,
    C0: jnp.ndarray,
    *,
    params: jnp.ndarray,
    sens_params,
    **solve_kwargs,
) -> ForwardSensitivityResult:
    """Forward-sensitivity solve through any reactor exposing ``solve_sensitivity``.

    Thin wrapper mirroring :func:`aquakin.sensitivity`: it calls the reactor's
    :meth:`solve_sensitivity` and packages the ``(solution, S)`` pair with the
    resolved parameter names and convenience accessors.

    Parameters
    ----------
    reactor : BatchReactor, PlugFlowReactor, BiofilmReactor, DispersedFlowReactor or TanksInSeries
        Any reactor with a ``solve_sensitivity`` method.
    C0 : jnp.ndarray
        Initial state.
    params : jnp.ndarray
        Full parameter vector; keyword-only, matching ``reactor.solve``.
    sens_params : list of str or int
        Sensitivity-parameter names or indices.
    **solve_kwargs
        Passed through to ``reactor.solve_sensitivity`` (e.g. ``t_span``,
        ``t_eval``, ``conditions``, ``options`` (a :class:`SensitivityConfig`);
        ``inlet`` for an axial-flow reactor).

    Returns
    -------
    ForwardSensitivityResult
    """
    model = parameter_model(reactor)
    free_idx = resolve_sens_indices(model, sens_params)
    names = [model.parameters[int(i)] for i in free_idx]
    sol, S = reactor.solve_sensitivity(C0, params=params, sens_params=sens_params, **solve_kwargs)
    return ForwardSensitivityResult(solution=sol, S=S, sens_params=names, model=model)
