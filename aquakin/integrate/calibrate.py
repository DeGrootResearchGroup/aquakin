"""MAP calibration with parameter transforms and Laplace-approximate posterior.

This is the richer companion to :func:`aquakin.fit`. Differences from
:func:`fit`:

- Parameters can declare a transform (``positive_log`` for ``p > 0``,
  ``logit`` for ``0 < p < 1``, ``none`` for identity). Optimisation runs in
  unconstrained space — more robust convergence than box constraints.
- Loss is configurable: ``"mse"`` (default), ``"wmse"`` (weighted MSE),
  ``"nll"`` (Gaussian negative log-likelihood). The last two accept a
  per-observation ``sigma``; ``"nll"`` also accepts ``sigma="estimate"``, the
  concentrated likelihood with the noise level of each output estimated from
  the residuals.
- Optional Laplace covariance — a Gaussian approximation of the posterior
  around the MAP, from a Hessian of the loss in unconstrained space.
  Marginal standard deviations are then propagated back to physical space
  via the transform's first derivative (delta method).

The optimiser is SciPy L-BFGS-B with the gradient supplied by ``jax.grad``
through Diffrax's adjoint, same as :func:`fit`. The Laplace Hessian is
available two ways (``laplace_method``):

- ``"fd"`` (default): finite-difference the gradient. General, but carries a
  step-size choice and FD noise.
- ``"gauss_newton"``: ``H = J^T J`` with ``J`` the residual Jacobian by
  reverse-mode AD. Exact, PSD by construction, and for ``loss="nll"`` the
  Fisher information. It needs only first-order AD, so it works with the
  default ``RecursiveCheckpointAdjoint``. The *full* AD Hessian is avoided
  on purpose: ``jax.hessian`` (forward-over-reverse) hits the adjoint's
  ``custom_vjp`` (reverse-only), and computing second derivatives through the
  stiff implicit solve is unreliable even with ``DirectAdjoint``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from aquakin.integrate._common import (
    ConditionedReactor,
    DifferentiationConfig,
    forward_adjoint,
    with_adjoint,
)
from aquakin.integrate._config import (
    DTMAX_REACTOR_SETTINGS,
    FORWARD_THROUGH_SOLVE_DIFF,
    STABLE_REVERSE_DIFF,
    THROUGH_SOLVE_DIFF,
    on_inlet_clock,
    refuse_stable_dtmax,
)
from aquakin.integrate._moved import names_moved_use_priors
from aquakin.integrate.calibration.absent import (
    absent_organisms,
    default_gradient,
    differentiates_forward_only,
    warn_if_absent_grows,
)
from aquakin.integrate.calibration.config import (
    _VALID_LOSSES,
    FreeICConfig,
    LaplaceConfig,
    OptimizerConfig,
    PriorConfig,
    _SweepPoint,
)
from aquakin.integrate.calibration.coords import _check_frees_something, _free_ic_fields
from aquakin.integrate.calibration.driver import (
    _check_start_args,
    _fit_ad_selectors,
    _run_fit,
)
from aquakin.integrate.calibration.loss import (
    SigmaArg,
    _check_sigma_arg,
    _convert_observations,
    _observation_unit_factors,
)
from aquakin.integrate.calibration.objective import _FitConfig
from aquakin.integrate.calibration.problem import (
    _ReactorForwardModel,
    _resolve_problem,
    conditions_read,
    leaves_out_transport,
)
from aquakin.integrate.calibration.result import CalibrationResult, PredictiveBand
from aquakin.integrate.pfr import PlugFlowReactor
from aquakin.integrate.reactor_parameters import parameter_model

# ``calibrate`` and the configs and results it takes and returns. Names defined
# elsewhere are not re-exported: the public ones are imported from ``aquakin``,
# and the implementation lives in the ``aquakin.integrate.calibration``
# subpackage, whose private helpers are imported from their own modules (or, by
# the plant layer, from ``aquakin.integrate.seam``), never through here.
__all__ = [
    "CalibrationResult",
    "FreeICConfig",
    "LaplaceConfig",
    "OptimizerConfig",
    "PredictiveBand",
    "calibrate",
]


# --- Main entry point --------------------------------------------------


def _refuse_plug_flow(reactor: PlugFlowReactor, *, stable: bool) -> None:
    """Refuse a plug-flow reactor unless its fit is that of a batch in residence time.

    Its solve gives a steady profile over position, so there are no samples in time to
    fit through it. The stable method integrates the reaction in time at the conditions
    of the inlet, which is the same reactor only where they hold all along it.
    """
    loss_of_your_own = "differentiate PlugFlowReactor.solve in a loss of your own."
    if not stable:
        raise ValueError(
            "calibrate fits a reactor to samples in time, and a PlugFlowReactor has none: its "
            "solve gives a steady profile over position. With the same conditions all along it, "
            "it is a batch in residence time: fit a BatchReactor, with t_obs = position / "
            f"velocity. With conditions that change along it, {loss_of_your_own}"
        )
    read = conditions_read(reactor.model)
    varying = [
        name
        for name, along in reactor.conditions.fields.items()
        if name in read and not np.allclose(along, along[0], rtol=1e-9, atol=0.0)
    ]
    if varying:
        raise ValueError(
            f"{STABLE_REVERSE_DIFF} integrates the reaction at the conditions of the inlet, and "
            f"{varying} change along this PlugFlowReactor. To fit it, {loss_of_your_own}"
        )


@names_moved_use_priors("calibrate")
def calibrate(
    reactor: ConditionedReactor,
    C0: ArrayLike | Sequence[ArrayLike],
    observations: ArrayLike | Sequence[ArrayLike],
    t_obs: ArrayLike | Sequence[ArrayLike],
    free_params: list[str],
    *,
    transforms: dict[str, str] | None = None,
    initial_params: jnp.ndarray | None = None,
    observed_species: list[str] | None = None,
    observation_fn=None,
    observation_units: dict[str, str] | None = None,
    time_unit: str | None = None,
    loss: str = "mse",
    sigma: SigmaArg = None,
    priors: PriorConfig | None = None,
    diff: DifferentiationConfig | None = None,
    optimizer: OptimizerConfig = OptimizerConfig(),
    laplace: bool | LaplaceConfig = True,
    free_ic: FreeICConfig | None = None,
    progress=None,
    check: bool = True,
    _sweep_point: _SweepPoint | None = None,
) -> CalibrationResult:
    """MAP fit with optional Laplace posterior approximation.

    Parameters
    ----------
    reactor : ConditionedReactor
        Batch reactor (or anything with ``conditions`` and a ``solve`` that
        takes ``t_span`` / ``t_eval``). Same usage contract as :func:`fit`.
    C0 : jnp.ndarray or list of jnp.ndarray
        Initial concentration vector. Pass a *list* of vectors for a joint
        multi-batch fit: each entry is one dataset's initial state, the
        batches share the parameter vector and prior, and their data terms are
        summed. ``observations`` and ``t_obs`` must then be matching lists.
    observations : jnp.ndarray or list of jnp.ndarray
        Observed values, shape ``(n_t,)`` for a single species or
        ``(n_t, n_observed)``. In multi-batch mode, a list of such arrays (one
        per dataset; the datasets may have different ``n_t``). A ``NaN`` entry
        is a missing observation: it is left out of the loss and the Laplace
        Hessian, so outputs measured at different times can share one
        ``t_obs`` grid (``"mse"`` / ``"wmse"`` then average over the observed
        entries only).
    t_obs : jnp.ndarray or list of jnp.ndarray
        Observation times, shape ``(n_t,)``. ``C0`` is taken at ``t=0``;
        the solver integrates from ``0`` to ``t_obs[-1]``. In multi-batch mode,
        a list of time grids, one per dataset. In the model's native time unit
        unless ``time_unit`` is given. For a :class:`~aquakin.PlugFlowReactor`
        (``method="stable"`` only) they are residence times, position / velocity.
    free_params : list[str]
        Namespaced parameter names to calibrate. Others held fixed. May be
        empty with ``free_ic``, which then fits the initial pools alone.
    transforms : dict[str, str], optional
        Per-parameter transform. Keys may be any subset of ``free_params``;
        unspecified entries fall back to the parameter's declared
        ``transform`` on the model (default ``"none"``).
    initial_params : jnp.ndarray, optional
        Starting parameter vector. Defaults to
        ``reactor.model.default_parameters()``.
    observed_species : list[str], optional
        Species names corresponding to columns of ``observations``. If
        ``None``, every model species is taken to be observed.
    observation_fn : callable, optional
        A measurement that is a function of several states, used in place of
        ``observed_species``: ``observation_fn(C, params) -> y`` maps one time
        point's concentration vector ``(n_species,)`` and the full parameter
        vector to the observed outputs, a scalar or ``(n_outputs,)``. It must be
        written with ``jax.numpy`` so it can be differentiated. The columns of
        ``observations`` (and a per-output ``sigma``) follow its outputs. A
        function with three required positional arguments,
        ``observation_fn(t, C, params)``, also receives the sample time ``t``
        (a scalar, in the unit of ``t_obs``), for a measurement whose mapping
        changes with time, such as a sensor drift or a time-varying dilution.
        ``t`` is the entry of ``t_obs`` itself, exactly as given. A function
        with exactly three required positional arguments is the time-aware
        form; one that can be called with two (``f(C, params=None)`` or
        ``f(C, params, scale=1.0)``, say) is the ``(C, params)`` form.
    observation_units : dict[str, str], optional
        The units of observed species measured in a unit other than the one
        the model declares for them, e.g. ``{"SNH": "mg/L", "XS":
        "kgCOD/m3"}``. Those columns of ``observations``, and of an absolute
        ``sigma``, are converted to the model's units before the fit, so the
        loss, residuals, ``sigma_estimate`` and the posterior are all in the
        model's units. Only the scale changes: a unit that measures another
        quantity (moles where the model has grams) raises. Not available with
        ``observation_fn``, whose outputs have no declared unit. ``None``
        (default) takes the observations to be in the model's units.
    time_unit : str, optional
        The time unit ``t_obs`` is expressed in (``"s"``, ``"min"``, ``"h"``,
        ``"d"``), matching :meth:`BatchReactor.solve`. Every dataset's ``t_obs``
        is converted into the model's native (rate-constant) time unit before
        the solve, so an hour-valued ``t_obs`` carried over from a
        ``solve(time_unit="h")`` run is interpreted correctly rather than as
        native-unit days (the silent 24x time-axis compression this guards
        against). Default ``None`` interprets ``t_obs`` in the native unit. The
        fitted rate constants are always in native units.
    loss : {"mse", "wmse", "nll"}, optional
        Loss function.
    sigma : float, array-like, list of them, or "estimate", optional
        Per-observation standard deviation for ``"wmse"`` / ``"nll"``.
        Scalar, ``(n_observed,)``, or ``(n_t, n_observed)``. In multi-batch
        mode, either a single value/array shared across datasets or a list with
        one entry per dataset.

        With ``loss="nll"``, ``sigma="estimate"`` estimates an unknown noise
        level instead: the concentrated (profile) likelihood. The noise std of
        each observed output is profiled out at its maximum-likelihood value
        ``sigma_j^2 = SSE_j / N_j`` (``SSE_j`` the sum of squared residuals of
        output ``j``, pooled over the datasets, ``N_j`` its number of observed,
        non-``NaN`` entries), which leaves the objective
        ``sum_j (N_j / 2) log(SSE_j / N_j) + N / 2`` -- the ``"nll"`` loss at the
        estimated noise. The estimate is returned as
        ``CalibrationResult.sigma_estimate``. It covers every dataset, so
        pass it as ``sigma="estimate"``, not inside a per-dataset list. The
        Gauss-Newton Laplace
        covariance is the Fisher information with the estimate plugged in (the
        usual ``sigma^2 (J^T J)^{-1}``); the finite-difference one is the
        curvature of the concentrated objective. For a profile likelihood of
        the concentrated objective the likelihood-ratio threshold is unchanged
        (1.92 for 95 %); with one output the profile rise is
        ``(N / 2) log(SSE / SSE_min)``. With ``optimizer="gauss_newton"`` the
        fit alternates least-squares solves at a fixed noise level with
        re-estimating it, to a stationary point of the concentrated objective.
    priors : PriorConfig or None, optional
        The Gaussian priors on the free parameters, added to the objective (see
        :class:`PriorConfig`). The default ``None`` applies no rate prior;
        ``PriorConfig()`` applies every ``prior:`` block the model declares for
        a free parameter, ``PriorConfig(extra={name: (mean, std)})`` adds
        priors or replaces declared ones, and ``PriorConfig(use_model=False)``
        ignores the declared ones. Priors regularize
        otherwise non-identifiable parameter combinations toward literature
        values; for a proper Bayesian MAP / posterior, combine them with
        ``loss="nll"`` and a measurement ``sigma`` so the data term is a true
        negative log-likelihood (the prior curvature then enters the Laplace
        covariance automatically).
    optimizer : OptimizerConfig, optional
        Optimiser backend and multistart settings; see :class:`OptimizerConfig`
        for the fields (``method`` {"lbfgsb", "gauss_newton"}, ``n_starts``,
        ``starts``, ``jitter`` / ``jitter_schedule``, ``seed``, ``max_iter``,
        ``tol``, ``bounds``, ``use_model_bounds``, ``param_halfwidth``). The free
        rate parameters stay inside their model-declared ``bounds:`` by default,
        mapped into the unconstrained space the optimiser works in; pass
        ``bounds={name: (lo, hi)}`` to set or override absolute bounds, and
        ``param_halfwidth`` for an extra box around the start. A starting value
        outside the bounds is moved to the nearest bound with a
        ``RuntimeWarning``. ``starts=[...]`` runs an explicit list of starts (a
        grid, say) through one compiled objective and keeps the best; each start
        is moved inside the bounds the same way, and the ``param_halfwidth``
        box, if any, stays centred on ``initial_params`` for every start.
        ``"gauss_newton"`` minimises the residual *vector*
        with SciPy ``least_squares`` (its Jacobian by AD, direction from
        ``diff.mode``) and is markedly more robust on the multimodal landscapes
        of stiff reaction-model fits; ``n_starts > 1`` is a deterministic,
        ``seed``-reproducible multistart that keeps the lowest-loss optimum.
        Default ``OptimizerConfig()`` (a single L-BFGS-B start).
    laplace : bool or LaplaceConfig, optional
        Laplace covariance approximation at the MAP. ``True`` (default) computes
        it with default settings, ``False`` disables it, and a
        :class:`LaplaceConfig` computes it with tuning (``method`` {"fd",
        "gauss_newton"}, ``ridge``, ``fd_step``, ``dtmax``). It is
        interpretable as a Bayesian posterior only when ``loss="nll"`` with a
        calibrated ``sigma`` (the loss then IS a proper Gaussian negative
        log-likelihood); for ``"mse"`` / ``"wmse"`` it is the inverse loss
        curvature -- the right shape but not the right absolute scale. See
        :func:`fit` if you only need point estimates.
    free_ic : FreeICConfig, optional
        If given, also fit the initial concentration of the named
        ``species`` (per dataset, in log space, box-bounded by
        :attr:`FreeICConfig.bounds` -- one pair, or per species -- with an
        optional log-space prior via ``prior_log_std``) while the rate
        parameters stay shared -- useful when an unmeasured initial state (e.g.
        a biofilm reservoir) is not known. With ``fixed_total=True`` the pools'
        sum is held at its value in ``C0`` and only their split is fitted. The
        fitted pools are returned on ``CalibrationResult.C0_fitted`` /
        ``ic_named``. The Laplace posterior is taken over the rate parameters
        with the pools held at their optimum, over both with
        ``LaplaceConfig(include_ic=True)``, and over the pools (``joint_cov``,
        ``ic_named_std``) when ``free_params`` is empty. Default ``None`` (no
        free ICs).
    progress : callable, optional
        Called with a :class:`aquakin.Progress` at every objective evaluation;
        raise :class:`aquakin.Cancelled` from it to stop the fit (see
        :mod:`aquakin.progress`).
    check : bool, optional
        Check the finished fit apart from the search (default ``True``): at the cost of about two
        solves for each fitted quantity and four more, whether a small move lowers the loss,
        whether the gradient at the start is right, and whether the misfit is near what a
        ``sigma`` given with ``loss="nll"`` allows. What fails makes ``converged`` ``False``,
        and warns; a large misfit only warns. See :attr:`CalibrationResult.check`.
    diff : DifferentiationConfig, optional
        How the data-term gradient / residual Jacobian is formed. Left out, it is
        ``mode="reverse", method="through_solve"``, but for a
        :class:`~aquakin.BatchReactor` whose ``C0`` has an organism of the model's
        ``populations:`` at exactly 0: that fit takes ``method="stable"``, unless the
        reactor has a ``dtmax``, a ``solver`` or a ``max_steps`` it cannot take, because
        round-off makes the other gradient finite and wrong there. Any other fit from
        such a ``C0`` that takes a reverse gradient through the solve warns if the
        organism could grow enough for it to matter. ``mode="forward"`` is right there,
        but L-BFGS-B and the default Laplace method (``"fd"``) take a reverse gradient
        with it too. ``OptimizerConfig(method="gauss_newton")`` with
        ``LaplaceConfig(method="gauss_newton")``, or with ``laplace=False``, takes none.
        A ``diff`` you pass is used as it is.
        ``mode`` ({"reverse", "forward"}) is the autodiff direction;
        ``method`` ({"stable", "through_solve"}) is how the reverse adjoint is
        formed. ``mode="reverse", method="through_solve"``
        differentiates *through* the diffrax solve (``RecursiveCheckpointAdjoint``);
        for a stiff model this reverse pass goes non-finite above a step-size
        threshold, so the reactor must carry a ``dtmax`` cap.
        ``mode="reverse", method="stable"`` replaces the integrator's adjoint with
        an explicit per-step transposed-stage solve
        (:func:`~aquakin.esdirk_adjoint_solve`) -- a robust adaptive ESDIRK forward
        (the reactor's own integrator ``order`` or ``solver``: Kvaerno3 by
        default) whose backward is finite with no cap (batch reactors only; its gradient
        agrees with the capped ``through_solve`` path to the optimiser tolerance;
        a dispersed-flow or tanks-in-series reactor is refused, and a biofilm unless
        nothing in it (a feed, biomass held fixed, ...) differs from a batch, since its
        transport would be left out).
        It controls its own steps, so a reactor carrying a ``dtmax`` cap is
        refused with ``method="stable"``.
        ``mode="forward"`` uses ``jacfwd`` and builds a forward-capable reactor
        adjoint internally (forward-mode AD stays finite at any step -- the fix for
        a stiff model whose reverse adjoint overflows); pair it with
        ``optimizer="gauss_newton"`` and ``method="through_solve"`` (forward +
        ``method="stable"`` is rejected, the stable adjoint being reverse-only).
        ``check_finite`` (default ``True``) raises a friendly error if the
        start-point gradient is non-finite. ``adjoint_max_steps`` is the
        (allocated) forward step count for the ``method="stable"`` solve -- the
        backward scan walks this whole saved-trajectory buffer, so set it to a
        tight upper bound on the step count (ignored for ``through_solve``).
        ``adjoint_low_memory`` replays each forward step in the backward pass
        instead of saving the ``~n_stages`` × dense-stage buffer -- memory for
        compute, with a gradient that can differ from the default's by about
        the solver tolerance.

    Returns
    -------
    CalibrationResult

    Raises
    ------
    ValueError
        For ``method="stable"`` with a reactor whose transport it would leave out (a
        :class:`~aquakin.BiofilmReactor`, :class:`~aquakin.DispersedFlowReactor` or
        :class:`~aquakin.TanksInSeries`); for a :class:`~aquakin.PlugFlowReactor`
        with any other method, since it has no samples in time, or with conditions
        that its rates read and that change along it; among the other argument checks.
    """
    # Resolve the public DifferentiationConfig into the internal AD selectors
    # (diff.mode is the AD direction, and diff.gradient_backend() maps method ->
    # "stable_adjoint" / "jax_adjoint"), refusing what a fit cannot run.
    by_default = diff is None
    diff = DifferentiationConfig(method="through_solve") if diff is None else diff
    ad_mode, gradient = _fit_ad_selectors(diff)
    absent = absent_organisms(reactor.model, C0)
    if by_default:
        gradient = default_gradient(reactor, absent)

    _check_frees_something(free_params, free_ic)
    # Plant.calibrate has no check of its own here: _build_loss in
    # calibration/loss.py refuses an unknown loss for it, also before any
    # solve. The two messages differ in wording and both list the valid losses.
    if loss not in _VALID_LOSSES:
        raise ValueError(f"loss must be one of {_VALID_LOSSES}; got {loss!r}.")
    _check_sigma_arg(sigma, loss)
    _check_start_args(optimizer)
    # diff.mode='forward' needs a forward-capable adjoint; build it internally so
    # diffrax never appears in user code.
    solved_reactor = with_adjoint(reactor, forward_adjoint()) if ad_mode == "forward" else reactor
    if gradient == "stable_adjoint" and not hasattr(reactor, "conditions"):
        raise ValueError(
            f"{STABLE_REVERSE_DIFF} is implemented for batch reactors "
            "(those exposing a single-location `conditions`); got a reactor "
            f"without one ({type(reactor).__name__})."
        )
    if isinstance(reactor, PlugFlowReactor):
        _refuse_plug_flow(reactor, stable=gradient == "stable_adjoint")
    if gradient == "stable_adjoint" and leaves_out_transport(reactor):
        raise ValueError(
            f"{STABLE_REVERSE_DIFF} integrates the reaction alone, without the "
            f"transport of a {type(reactor).__name__}; leave diff out, which is "
            f"{THROUGH_SOLVE_DIFF}, or use {FORWARD_THROUGH_SOLVE_DIFF}."
        )
    if gradient == "stable_adjoint":
        refuse_stable_dtmax(reactor.dtmax, DTMAX_REACTOR_SETTINGS)

    # Unpack the config objects into the internal knobs.
    point = _SweepPoint() if _sweep_point is None else _sweep_point
    cfg = _FitConfig.from_configs(
        optimizer,
        laplace,
        gradient=gradient,
        ad_mode=ad_mode,
        check_finite=diff.check_finite,
        compiled_cache=point.compiled_cache,
        stable_adjoint_max_steps=diff.adjoint_max_steps,
        stable_adjoint_low_memory=diff.adjoint_low_memory,
    )
    cfg = replace(cfg, check=check)
    ic_species, ic_bounds, ic_prior_log_std = _free_ic_fields(free_ic)

    if observation_units:
        if observation_fn is not None:
            raise ValueError(
                "observation_units converts observed species; an observation_fn's "
                "outputs have no declared unit, so convert its observations yourself."
            )
        names = observed_species if observed_species is not None else reactor.model.species
        columns = [(sp, reactor.model.species_units.get(sp, "")) for sp in names]
        observations, sigma = _convert_observations(
            observations, sigma, _observation_unit_factors(columns, observation_units)
        )

    # Resolve the arguments once into the static problem, then run the fit on the
    # reactor forward-model seam.
    problem = _resolve_problem(
        parameter_model(reactor),
        C0,
        observations,
        t_obs,
        free_params,
        transforms=transforms,
        initial_params=initial_params,
        observed_species=observed_species,
        time_unit=time_unit,
        loss=loss,
        sigma=sigma,
        priors=priors,
        free_ic=ic_species,
        ic_bounds=ic_bounds,
        ic_prior_log_std=ic_prior_log_std,
        param_halfwidth=optimizer.param_halfwidth,
        observation_fn=observation_fn,
        ic_fixed_total=bool(free_ic is not None and free_ic.fixed_total),
        bounds=optimizer.bounds,
        use_model_bounds=optimizer.use_model_bounds,
    )
    fm = _ReactorForwardModel(
        solved_reactor,
        gradient,
        cfg.stable_adjoint_max_steps,
        cfg.stable_adjoint_low_memory,
        fitted_reactor=reactor,
        time_unit=time_unit,
    )
    if gradient == "jax_adjoint" and not differentiates_forward_only(reactor, cfg):
        warn_if_absent_grows(on_inlet_clock(reactor, time_unit), problem, absent)
    return _run_fit(problem, fm, cfg, optimizer, point.ic_start, progress)
