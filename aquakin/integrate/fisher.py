"""Fisher information of a batch-reactor experiment design.

For Gaussian measurement noise the Fisher information of a set of experiments is

    F = sum_e  S_e^T  Sigma_e^{-1}  S_e,

where ``S_e`` is the sensitivity of experiment ``e``'s predicted observations to
the estimated quantities and ``Sigma_e = diag(sigma_e^2)`` its noise covariance.
``F^{-1}`` is the Cramer-Rao lower bound on the covariance of any unbiased
estimator, so ``F`` measures how well a design pins the parameters down *before*
the experiment is run. It needs only assumed parameter values and the design
(initial states, sampling times, observed species, noise levels), never data.

:func:`fisher_information` evaluates ``F`` in the same unconstrained coordinates
:func:`aquakin.calibrate` fits in -- each rate parameter through its transform
and each fitted initial pool in log space -- so at a calibration's MAP it equals
the Gauss-Newton Laplace Hessian (``loss="nll"``, ``method="gauss_newton"``).
The sensitivities come from forward-mode AD through the reactor solve: one
Jacobian-vector product per estimated quantity, which is the cheap direction
when there are many more observations than parameters.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Hashable
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from aquakin.core.tracing import is_traced
from aquakin.integrate._common import (
    ConditionedReactor,
    Reactor,
    atol_cache_key,
    check_finite_gradient,
    forward_adjoint,
    native_time_factor,
    reactor_settings_key,
    with_adjoint,
)
from aquakin.integrate._config import (
    DTMAX_REACTOR_SETTINGS,
    EditableReactor,
    ScaleCheckedConditions,
    SolverAttributes,
    on_inlet_clock,
)
from aquakin.integrate._linalg import _NULL_RTOL, _null_directions, _null_inverse
from aquakin.integrate._moved import names_moved_use_priors
from aquakin.integrate._transforms import (
    dphysical_dunconstrained,
    from_unconstrained,
    to_unconstrained,
)
from aquakin.integrate.calibration.config import FreeICConfig, PriorConfig
from aquakin.integrate.calibration.coords import (
    _check_frees_something,
    _ic_coordinate_names,
    _simplex_pools,
)
from aquakin.integrate.calibration.loss import (
    _broadcast_sigma,
    _check_sigma_values,
    _observation_unit_factors,
    _sigma_in_model_units,
)
from aquakin.integrate.calibration.observation import observation_size, observe
from aquakin.integrate.calibration.problem import (
    _active_priors,
    _resolve_transforms,
    check_t_obs,
)
from aquakin.integrate.reactor_parameters import parameter_model, parameter_vector


@dataclass(frozen=True)
class Experiment:
    """One batch experiment in a design.

    Parameters
    ----------
    C0 : jnp.ndarray
        Initial concentration vector, shape ``(n_species,)``. When initial pools
        are estimated (``free_ic``), their entries here are the assumed values
        the information is evaluated at, and must be positive.
    t_obs : jnp.ndarray
        Sampling times, strictly ascending and non-negative, shape ``(n_t,)``.
        The solve starts at ``t = 0``.
    sigma : float or array-like
        Measurement standard deviation: a scalar, one value per observed
        species ``(n_observed,)``, or one per observation ``(n_t, n_observed)``.
        It is absolute: the relative noise model of the plant design functions
        (``relative_sigma`` / ``sigma_floor`` on
        :func:`aquakin.plant.plant_fisher_information` and
        :class:`aquakin.plant.SensorSet`) is not offered here. For noise
        proportional to the signal, pass the per-observation array
        ``max(r * |y|, floor)`` computed from the expected trajectory ``y``.
    observed_species : list of str, optional
        Species that are measured. ``None`` (default) measures every species.
    observation_fn : callable, optional
        A measurement that is a function of several states, in place of
        ``observed_species``: ``observation_fn(C, params) -> y`` maps one time
        point's concentrations and the full parameter vector to a scalar or
        ``(n_outputs,)`` vector, written with ``jax.numpy``. ``sigma`` then has
        one entry per output. A function that requires three positional
        arguments, ``observation_fn(t, C, params)``, also receives the sample
        time, the entry of ``t_obs`` exactly as given (in its unit), as in
        :func:`aquakin.calibrate`.
    reactor : Reactor, optional
        A reactor to solve this experiment with in place of the one passed to
        :func:`fisher_information` -- for an experiment run at different
        conditions (pH, temperature, ...). It must use the same model.
    time_unit : str, optional
        Unit of ``t_obs``; ``None`` means the model's native time unit.
    mask : array-like of bool, optional
        Which observations are taken: ``True`` where an output is measured at a
        sampling time, ``False`` where it is not. Shape ``(n_t, n_observed)``,
        or anything that broadcasts to it (``(n_observed,)`` per output). An
        unmeasured entry carries no information, the counterpart of a ``NaN``
        observation in :func:`aquakin.calibrate`. ``None`` (default) measures
        every output at every time.
    sigma_units : dict[str, str], optional
        ``species -> unit`` for an observed species whose ``sigma`` is given in
        another unit than the model's (``{"SNH": "mg/L"}`` on a model in
        ``g_N/m3``); it is converted into the model's unit. A unit of another
        quantity, or one that cannot be read, is refused. Not offered with an
        ``observation_fn``, whose outputs have no declared unit. ``None``
        (default) takes ``sigma`` in the model's units.
    """

    C0: jnp.ndarray
    t_obs: jnp.ndarray
    sigma: ArrayLike
    observed_species: list[str] | None = None
    reactor: Reactor | None = None
    observation_fn: Callable | None = None
    time_unit: str | None = None
    mask: jnp.ndarray | None = None
    sigma_units: dict[str, str] | None = None


@dataclass
class FisherInformation:
    """Result of :func:`fisher_information`.

    Attributes
    ----------
    matrix : np.ndarray
        ``(n, n)`` Fisher information in unconstrained coordinates (each rate
        parameter through its transform, each initial pool as its log), ordered
        as ``names``.
    names : list[str]
        Row / column names: the rate parameters, then ``"ic[e].<species>"`` for
        experiment ``e``'s estimated initial pools (or, with
        ``FreeICConfig(fixed_total=True)``, ``"ic[e].<c_j>:<c_0>"`` for the
        log-ratio coordinates of the split).
    transforms : list[str]
        Transform of each row: the rate parameters' transforms, then
        ``"positive_log"`` for every pool (or pool ratio).
    values : dict[str, float]
        The physical values the information was evaluated at, by name.
    jacobian : np.ndarray
        ``(n_obs_total, n)`` noise-scaled sensitivity ``Sigma^{-1/2} S`` stacked
        over all experiments (plus prior rows if priors were included), so that
        ``matrix == jacobian.T @ jacobian``.
    """

    matrix: np.ndarray
    names: list[str]
    transforms: list[str]
    values: dict[str, float]
    jacobian: np.ndarray = field(repr=False)

    def _dphys(self) -> np.ndarray:
        return np.asarray(
            [
                float(dphysical_dunconstrained(self.values[n], t, xp=np))
                for n, t in zip(self.names, self.transforms, strict=True)
            ]
        )

    def physical(self) -> np.ndarray:
        """The Fisher information with respect to the physical values,
        ``D^{-1} F D^{-1}`` with ``D = diag(d physical / d unconstrained)``."""
        inv_d = 1.0 / self._dphys()
        return self.matrix * np.outer(inv_d, inv_d)

    def covariance(self) -> np.ndarray:
        """The Cramer-Rao covariance bound ``F^{-1}`` in unconstrained coordinates.

        ``F`` counts as singular when, scaled to unit diagonal, its smallest
        eigenvalue is at most ``_NULL_RTOL`` (1e-10) times its largest, the
        null test of :func:`aquakin.identifiability`. The scaling makes the test
        independent of the parameters' units, so two well-determined
        parameters of very different size are not mistaken for a singular
        matrix; the inverse is formed in the same scaled coordinates and mapped
        back. ``np.linalg.inv`` alone is not enough:
        it raises only on an exactly zero LU pivot, and a matrix singular up to
        round-off usually has a tiny nonzero one, so it would return a huge,
        meaningless inverse (or raise, depending on the LAPACK build).

        Returns
        -------
        np.ndarray
            ``(n, n)`` inverse of :attr:`matrix`, ordered as :attr:`names`.

        Raises
        ------
        np.linalg.LinAlgError
            If ``F`` is singular (or not finite): some parameter combination is
            not identifiable from this design.
        """
        F = np.asarray(self.matrix, dtype=float)
        finite = bool(np.all(np.isfinite(F)))
        cov, _std, w = _null_inverse(np.where(finite, F, 0.0))
        if not finite or _null_directions(w).any():
            raise np.linalg.LinAlgError(
                "The Fisher information is singular: its smallest eigenvalue is at "
                f"most {_NULL_RTOL:g} of its largest, so some combination of "
                f"{self.names} is not identifiable from this design. "
                "aquakin.identifiability() on this result names it."
            )
        return cov

    def std(self) -> dict[str, float]:
        """Lower bound on each quantity's standard deviation in physical units,
        by name: the diagonal of :meth:`covariance` mapped through the delta
        method."""
        sd = np.sqrt(np.diag(self.covariance())) * np.abs(self._dphys())
        return {n: float(v) for n, v in zip(self.names, sd, strict=True)}

    def relative_std(self) -> dict[str, float]:
        """:meth:`std` divided by each quantity's magnitude."""
        return {n: s / abs(self.values[n]) for n, s in self.std().items()}


def _experiment_noise(e: int, ex: Experiment, model, observed: list[str], n_t: int, n_out: int):
    """Experiment ``e``'s noise as :func:`_observation_noise` gives it, with its
    ``sigma`` first converted into the model's units from its ``sigma_units``."""
    return _observation_noise(
        f"experiment {e}",
        _experiment_sigma(e, ex, model, observed),
        getattr(ex, "mask", None),
        n_t,
        n_out,
    )


def _experiment_sigma(e: int, ex: Experiment, model, observed: list[str]):
    """Experiment ``e``'s ``sigma`` in the model's units, converted from its
    ``sigma_units``."""
    if not ex.sigma_units:
        return ex.sigma
    if ex.observation_fn is not None:
        raise ValueError(
            f"experiment {e}: sigma_units converts observed species; an observation_fn's "
            "outputs have no declared unit, so give its sigma in their unit."
        )
    columns = [(sp, model.species_units.get(sp, "")) for sp in observed]
    factors = _observation_unit_factors(
        columns, ex.sigma_units, what=f"experiment {e}: sigma_units"
    )
    return _sigma_in_model_units(ex.sigma, factors)


def _observation_noise(label, sigma, mask, n_t: int, n_out: int):
    """Per-observation noise of one experiment or plant run.

    Parameters
    ----------
    label : str
        Prefix for error messages (``"experiment 0"``, ``"run 1"``).
    sigma : float or array-like
        Standard deviation: a scalar, one value per output ``(n_out,)``, one
        per observation ``(n_t, n_out)``, or for a single output one per time
        ``(n_t,)``; the rule of the fits (``_broadcast_sigma``). An infinite
        value carries no information.
    mask : array-like of bool or None
        ``True`` where an output is measured; anything broadcasting to
        ``(n_t, n_out)``. ``None`` measures everything.
    n_t, n_out : int
        Number of sampling times and of outputs.

    Returns
    -------
    sigma : jnp.ndarray
        ``(n_t, n_out)`` noise, ``inf`` at an unmeasured entry (zero
        information).
    keep : jnp.ndarray or None
        ``(n_t, n_out)`` boolean mask, or ``None`` without a mask.
    sigma_div : jnp.ndarray
        ``(n_t, n_out)`` divisor for the scaled residual: ``sigma``, with ``1``
        at an unmeasured entry. The residual is masked to exactly ``0`` there,
        so a non-finite prediction at that entry cannot leak in.

    Raises
    ------
    ValueError
        If ``sigma`` or ``mask`` does not broadcast, the mask leaves nothing, or
        a measured entry has a ``sigma`` that is not positive (``NaN``
        included).
    """
    sig = _broadcast_sigma(label, sigma, n_t, n_out)
    if mask is None:
        keep = None
        measured = np.ones((n_t, n_out), dtype=bool)
    else:
        try:
            measured = np.broadcast_to(np.asarray(mask, dtype=bool), (n_t, n_out))
        except ValueError as err:
            raise ValueError(
                f"{label}: mask of shape {np.shape(mask)} does not broadcast "
                f"to the observations' ({n_t}, {n_out})."
            ) from err
        if not measured.any():
            raise ValueError(f"{label}: mask leaves no observation.")
        keep = jnp.asarray(measured)
    _check_sigma_values(label, sig, measured, allow_inf=True)
    if keep is None:
        return sig, None, sig
    return jnp.where(keep, sig, jnp.inf), keep, jnp.where(keep, sig, 1.0)


def _information_priors(model, free_params, priors: PriorConfig | None) -> dict:
    """The Gaussian priors ``{name: (mean, std)}`` that enter the information:
    :func:`_active_priors` of ``priors`` over the model's declared priors (none
    for ``None``)."""
    return _active_priors(model, free_params, priors)


@names_moved_use_priors("fisher_information")
def fisher_information(
    reactor: Reactor,
    experiments: Experiment | list[Experiment],
    free_params: list[str],
    *,
    params: jnp.ndarray | None = None,
    transforms: dict[str, str] | None = None,
    free_ic: FreeICConfig | None = None,
    priors: PriorConfig | None = None,
) -> FisherInformation:
    """Fisher information of a design at assumed parameter values.

    Parameters
    ----------
    reactor : Reactor
        Reactor that solves each experiment (unless the experiment carries its
        own). Its integrator settings are used as-is; for a stiff model, set
        ``IntegratorConfig(dtmax=...)`` on it as for any AD through a solve.
    experiments : Experiment or list of Experiment
        The design. The information of independent experiments adds.
    free_params : list of str
        Rate parameters to estimate (namespaced names).
    params : jnp.ndarray, optional
        Full parameter vector the information is evaluated at. Defaults to
        ``model.default_parameters()``.
    transforms : dict, optional
        Per-parameter transform override (``"positive_log"``, ``"logit"``,
        ``"none"``), as in :func:`aquakin.calibrate`; otherwise the model's
        declared transform is used.
    free_ic : FreeICConfig, optional
        Initial pools to estimate alongside the rates, one set per experiment,
        evaluated at the values in each experiment's ``C0``. ``free_ic.species``,
        ``fixed_total`` and (with ``priors``) ``prior_log_std`` are used;
        ``bounds`` play no part in the information. With ``fixed_total=True``
        the pools' sum is held at its value in ``C0`` and the information is for
        the ``m - 1`` log-ratio coordinates of their split, as
        :func:`aquakin.calibrate` fits it.
    priors : PriorConfig, optional
        Add the prior precision to ``F``: the rate priors ``priors`` selects
        (see :class:`aquakin.PriorConfig`; ``PriorConfig()`` takes the model's
        declared ones) and the ``free_ic`` log-space prior. Default ``None``:
        the information from the data alone.

    Returns
    -------
    FisherInformation
        The matrix with named rows, plus helpers for the physical-space matrix
        and the Cramer-Rao standard deviations.

    Raises
    ------
    KeyError
        If a parameter or species name is unknown.
    ValueError
        If an experiment is malformed or an estimated pool is not positive.

    Examples
    --------
    >>> design = [aquakin.Experiment(C0, t_obs=jnp.linspace(1, 60, 20),
    ...                              sigma=0.02, observed_species=["O3"])]
    >>> fim = aquakin.fisher_information(reactor, design, ["r1.k1", "r2.k2"],
    ...                                  free_ic=aquakin.FreeICConfig(["IOD"]))
    >>> fim.std()       # Cramer-Rao lower bounds, physical units
    """
    setup = _FisherSetup(
        reactor,
        experiments,
        free_params,
        params=params,
        transforms=transforms,
        free_ic=free_ic,
        priors=priors,
    )
    J = setup.jacobian(setup.p0, setup.tobs, setup.C0)
    check_finite_gradient(
        J,
        what="the Fisher-information sensitivity",
        remedy=f"cap the reactor's integrator step with {DTMAX_REACTOR_SETTINGS}",
    )
    J = np.asarray(J)
    F = J.T @ J
    return FisherInformation(
        matrix=0.5 * (F + F.T),
        names=setup.names,
        transforms=setup.transforms,
        values=setup.values(setup.p0, setup.C0),
        jacobian=J,
    )


NOISE_MODELS = ("gaussian", "lognormal")


def fisher_information_from_fn(
    fn: Callable,
    theta,
    *,
    names: list[str] | None = None,
    sigma=1.0,
    noise: str = "gaussian",
    transforms: list[str] | dict[str, str] | None = None,
    groups=None,
    mode: str = "auto",
) -> FisherInformation | tuple[FisherInformation, dict[Hashable, FisherInformation]]:
    """Fisher information of an arbitrary JAX observation function.

    The design-side counterpart of :func:`fisher_information` for a forward
    model that is not an aquakin reactor: any function ``fn(theta) -> y``
    written in ``jax.numpy``. With independent Gaussian noise on the
    observations,

        F = J^T Sigma^{-1} J,

    where ``J`` is the Jacobian of the observations with respect to the
    estimated quantities, computed by AD.

    Parameters
    ----------
    fn : callable
        ``fn(theta) -> y``: maps a ``(p,)`` vector of physical parameter values
        to the predicted observations, an array of any shape. It must be
        differentiable with JAX.
    theta : array-like
        ``(p,)`` physical parameter values the information is evaluated at.
    names : list of str, optional
        Name of each parameter. Defaults to ``"theta[0]"``, ``"theta[1]"``, ...
    sigma : float or array-like
        Noise standard deviation, broadcasting to the shape of ``y``. With
        ``noise="lognormal"`` it is in natural-log units. ``inf`` at an entry
        gives it no information.
    noise : {"gaussian", "lognormal"}
        ``"gaussian"`` observes ``y`` with additive noise; ``"lognormal"``
        observes ``log y`` with additive noise, so ``sigma`` is (about) the
        relative error. Every ``y`` must then be positive.
    transforms : list of str or dict, optional
        Transform of each parameter (``"positive_log"``, ``"logit"``,
        ``"none"``), as a list in ``theta`` order or a dict by name; missing
        names get ``"none"``. The information is with respect to the
        unconstrained coordinates, as for :func:`fisher_information`.
    groups : array-like, optional
        A label per observation, of the shape of ``y`` or of a leading part of
        it (one label per row block). Each group is one candidate measurement,
        and its information ``F_c`` is returned alongside the total; the groups'
        information sums to the total.
    mode : {"auto", "forward", "reverse"}
        AD mode for the Jacobian. ``"auto"`` uses forward mode when there are at
        least as many observations as parameters, reverse mode otherwise.

    Returns
    -------
    FisherInformation
        The total information, with ``jacobian`` the noise-scaled ``J``
        (``(n_obs, p)``, rows in the flattened order of ``y``) and ``values``
        the physical ``theta``.
    dict
        Only with ``groups``: each label's own ``FisherInformation`` (its rows
        of the Jacobian), in order of first appearance.

    Raises
    ------
    ValueError
        If a shape does not match, ``sigma`` is not positive, a name or
        transform is unknown, a ``"lognormal"`` prediction is not positive, or
        the Jacobian is non-finite.

    Examples
    --------
    >>> def fn(theta):
    ...     k, a0 = theta
    ...     return a0 * jnp.exp(-k * t_obs)
    >>> fim = aquakin.fisher_information_from_fn(
    ...     fn, jnp.array([0.25, 1.5]), names=["k", "A0"], sigma=0.01,
    ...     transforms=["positive_log", "positive_log"])
    >>> aquakin.identifiability(fim)
    """
    if noise not in NOISE_MODELS:
        raise ValueError(f"Unknown noise {noise!r}; choose one of {NOISE_MODELS}.")
    if mode not in ("auto", "forward", "reverse"):
        raise ValueError(f"Unknown mode {mode!r}; choose 'auto', 'forward' or 'reverse'.")
    theta = jnp.asarray(theta, dtype=float)
    if theta.ndim != 1 or theta.shape[0] == 0:
        raise ValueError(f"theta must be a non-empty 1-D vector; got shape {theta.shape}.")
    p = theta.shape[0]
    names = [f"theta[{i}]" for i in range(p)] if names is None else list(names)
    if len(names) != p or len(set(names)) != p:
        raise ValueError(f"names must be {p} distinct strings, one per parameter.")
    if transforms is None:
        tr = ["none"] * p
    elif isinstance(transforms, dict):
        for n in transforms:
            if n not in names:
                raise KeyError(f"Unknown transform name '{n}'. Available: {names}")
        tr = [transforms.get(n) or "none" for n in names]
    else:
        tr = list(transforms)
        if len(tr) != p:
            raise ValueError(f"transforms has {len(tr)} entries; theta has {p}.")
    u0 = jnp.stack([to_unconstrained(theta[i], tr[i]) for i in range(p)])
    if not np.all(np.isfinite(np.asarray(u0))):
        raise ValueError("theta lies outside the domain of its transforms.")

    def observed(u):
        phys = jnp.stack([from_unconstrained(u[i], tr[i]) for i in range(p)])
        y = jnp.asarray(fn(phys), dtype=float)
        return (jnp.log(y) if noise == "lognormal" else y).ravel()

    y_shape = jax.eval_shape(fn, theta).shape
    n_obs = int(np.prod(y_shape, dtype=int))
    if n_obs == 0:
        raise ValueError("fn returned no observations.")
    try:
        sig = np.broadcast_to(np.asarray(sigma, dtype=float), y_shape).ravel()
    except ValueError as err:
        raise ValueError(
            f"sigma of shape {np.shape(sigma)} does not broadcast to the observations' {y_shape}."
        ) from err
    if np.any(~(sig > 0.0)):
        raise ValueError("sigma must be positive (inf for an unmeasured entry).")
    if noise == "lognormal":
        y0 = np.asarray(fn(theta))
        if not np.all(y0 > 0.0):
            raise ValueError("noise='lognormal' needs every prediction of fn to be positive.")

    forward = mode == "forward" or (mode == "auto" and n_obs >= p)
    J = (jax.jacfwd if forward else jax.jacrev)(observed)(u0)
    J = np.asarray(J) / sig[:, None]
    check_finite_gradient(
        J,
        what="observation-function Jacobian",
        remedy="check that fn is finite and differentiable at theta",
    )
    values = {n: float(v) for n, v in zip(names, np.asarray(theta), strict=True)}

    def info(rows):
        F = rows.T @ rows
        return FisherInformation(
            matrix=0.5 * (F + F.T), names=names, transforms=tr, values=values, jacobian=rows
        )

    total = info(J)
    if groups is None:
        return total
    labels = np.asarray(groups)
    if labels.shape != tuple(y_shape[: labels.ndim]):
        raise ValueError(
            f"groups of shape {labels.shape} must match the observations' {y_shape} "
            "or a leading part of it."
        )
    labels = labels.reshape(labels.shape + (1,) * (len(y_shape) - labels.ndim))
    labels = np.broadcast_to(labels, y_shape).ravel()
    order = dict.fromkeys(labels.tolist())
    return total, {g: info(J[labels == g]) for g in order}


def _design_reactor(reactor, time_unit: str | None):
    """The copy of ``reactor`` an experiment is solved on.

    It can be differentiated in forward mode, reads its inlet on the clock of the
    experiment's ``time_unit``, and holds conditions of its own, their arrays too.
    A compiled design keeps it, and JAX can trace that program again later, so
    nothing assigned to the caller's reactor since, its conditions edited in place
    included, may reach it.
    """
    copied = with_adjoint(reactor, forward_adjoint())
    if isinstance(copied, ScaleCheckedConditions):
        copied._conditions = copy.copy(copied.conditions)
        # Copied first: JAX can keep reading the memory of a NumPy array it was given.
        copied._conditions.fields = {
            name: value if is_traced(value) else jax.device_put(np.array(value))
            for name, value in copied.conditions.fields.items()
        }
    return on_inlet_clock(copied, time_unit)


class _FisherSetup:
    """The resolved, static part of a Fisher-information evaluation.

    Validates the arguments once and keeps everything that does not change
    when the design does (reactors, observed columns, noise, transforms,
    priors). :meth:`jacobian` is then a pure JAX function of the full parameter
    vector, the per-experiment sampling times and the per-experiment initial
    states, so it can be differentiated with respect to the design or mapped
    over parameter draws. ``t_end`` (a value, or a list with one entry or
    ``None`` per experiment) overrides each experiment's integration end
    (default: its last sampling time), so sampling times can move under
    tracing while the solve interval stays fixed.
    """

    def __init__(
        self,
        reactor,
        experiments,
        free_params,
        *,
        params=None,
        transforms=None,
        free_ic=None,
        priors=None,
        t_end=None,
    ):
        model = parameter_model(reactor)
        exps = [experiments] if isinstance(experiments, Experiment) else list(experiments)
        if not exps:
            raise ValueError("experiments must contain at least one Experiment.")
        for name in free_params:
            if name not in model.param_index:
                raise KeyError(f"Unknown parameter '{name}'. Available: {model.parameters}")
        self.model = model
        self.free_params = list(free_params)
        self.rate_transforms = _resolve_transforms(model, free_params, transforms)
        self.p0 = parameter_vector(model, params)
        self.free_idx = jnp.asarray([model.param_index[n] for n in free_params], dtype=int)

        self.ic_species = list(free_ic.species) if free_ic is not None else []
        self.ic_fixed_total = bool(free_ic is not None and free_ic.fixed_total and self.ic_species)
        # Fitted coordinates per experiment: the log pools, or the m - 1
        # log-ratio coordinates of a fixed-total split.
        self.m_theta = len(self.ic_species) - (1 if self.ic_fixed_total else 0)
        for s in self.ic_species:
            if s not in model.species_index:
                raise KeyError(f"Unknown free_ic species '{s}'. Available: {model.species}")
        self.ic_idx = jnp.asarray([model.species_index[s] for s in self.ic_species], dtype=int)
        _check_frees_something(self.free_params, free_ic)

        # Resolve each experiment once: its forward-capable reactor, sampling
        # times, observed columns and per-observation noise. The sampling times
        # are kept in the experiment's own unit (a time-aware observation_fn
        # receives them exactly) and converted to the model's native unit by
        # ``time_factor`` at the solve.
        self.sources, self.reactors, self.obs_idx, self.obs_fn = [], [], [], []
        self.sigma = []
        self.time_factor, self.keep, self.sigma_div = [], [], []
        self.tobs, self.C0, self.t_end = [], [], []
        for e, ex in enumerate(exps):
            rctr = ex.reactor if ex.reactor is not None else reactor
            if list(parameter_model(rctr).parameters) != list(model.parameters):
                raise ValueError(f"experiment {e}: its reactor uses a different model.")
            C0 = jnp.asarray(ex.C0, dtype=float)
            if C0.shape != (model.n_species,):
                raise ValueError(
                    f"experiment {e}: C0 has shape {C0.shape}, expected ({model.n_species},)."
                )
            tobs = check_t_obs(jnp.asarray(ex.t_obs, dtype=float), where=f"experiment {e}: ")
            factor = float(native_time_factor(model.time_unit, ex.time_unit))
            t0 = float(tobs[0])
            if ex.observation_fn is not None:
                if ex.observed_species is not None:
                    raise ValueError(
                        f"experiment {e}: pass observed_species or observation_fn, not both."
                    )
                obs = []
                n_out = observation_size(ex.observation_fn, C0, self.p0, t0=t0)
            else:
                obs = (
                    ex.observed_species if ex.observed_species is not None else list(model.species)
                )
                for s in obs:
                    if s not in model.species_index:
                        raise KeyError(f"experiment {e}: unknown observed species '{s}'.")
                n_out = len(obs)
            if self.ic_species:
                pools = np.asarray(C0)[np.asarray(self.ic_idx)]
                if np.any(pools <= 0.0):
                    raise ValueError(
                        f"experiment {e}: estimated initial pools {self.ic_species} must be "
                        f"positive in C0; got {pools.tolist()}."
                    )
            self.sources.append(rctr)
            self.reactors.append(_design_reactor(rctr, ex.time_unit))
            self.obs_idx.append(jnp.asarray([model.species_index[s] for s in obs], dtype=int))
            self.obs_fn.append(ex.observation_fn)
            sig, keep, sigma_div = _experiment_noise(e, ex, model, obs, tobs.shape[0], n_out)
            self.keep.append(keep)
            self.sigma_div.append(sigma_div)
            self.sigma.append(sig)
            self.time_factor.append(factor)
            self.tobs.append(tobs)
            self.C0.append(C0)
            end = t_end[e] if isinstance(t_end, (list, tuple)) else t_end
            self.t_end.append(float(tobs[-1] * factor) if end is None else float(end))

        # Prior rows (only their Jacobian matters, so the means drop out).
        active = _information_priors(model, free_params, priors)
        self.has_rate_prior = bool(active)
        self.prior_mask = jnp.asarray([1.0 if n in active else 0.0 for n in free_params])
        self.prior_std = jnp.asarray([active.get(n, (0.0, 1.0))[1] for n in free_params])
        m = len(self.ic_species)
        self.ic_prior = (
            free_ic.prior_log_std if (priors is not None and free_ic is not None and m) else None
        )

        ic_names = _ic_coordinate_names(self.ic_species, len(exps), self.ic_fixed_total)
        self.names = self.free_params + ic_names
        self.transforms = self.rate_transforms + ["positive_log"] * len(ic_names)

    def structure_key(self) -> tuple:
        """Cache key of everything :meth:`information` bakes into a compiled
        program.

        A program that takes the parameters, sampling times and initial states
        as arguments depends on nothing else, so one compiled under this key
        can be reused by a later call with an equal key. The key holds each
        experiment's reactor (the object itself, compared by identity, so its
        ``id`` cannot be reused while the key lives) together with what a
        reactor reads at each solve and a caller may reassign between calls:
        its model (by ``id``; keep :meth:`models` alive with the entry),
        solver settings (and whether its ``atol`` is lowered for a small start),
        condition values and the settings of its own an
        :class:`~aquakin.integrate._config.EditableReactor` declares. It also holds
        each experiment's observed columns, ``observation_fn``, noise, mask, time
        factor and integration end, and the estimated set, transforms and
        priors. Anything else a reactor holds is taken as unchanged after
        construction, as the compiled-solve cache takes it.

        Returns
        -------
        tuple
            The key. It reads every reactor's concrete settings, so it is taken
            outside any trace, as :func:`aquakin.optimize_experiment` is.
        """
        per_experiment = []
        for e, (src, rctr) in enumerate(zip(self.sources, self.reactors, strict=True)):
            conditions = (
                tuple(sorted((n, atol_cache_key(v)) for n, v in rctr.conditions.fields.items()))
                if isinstance(rctr, ConditionedReactor)
                else None
            )
            keep = self.keep[e]
            per_experiment.append(
                (
                    src,
                    type(rctr),
                    id(rctr.model),
                    reactor_settings_key(rctr),
                    # A caller's own reactor need not be one of these.
                    rctr.atol_reference_scale if isinstance(rctr, SolverAttributes) else None,
                    conditions,
                    rctr._settings_read_at_solve() if isinstance(rctr, EditableReactor) else None,
                    tuple(int(i) for i in np.asarray(self.obs_idx[e])),
                    self.obs_fn[e],
                    None if keep is None else atol_cache_key(keep),
                    atol_cache_key(self.sigma_div[e]),
                    self.time_factor[e],
                    self.t_end[e],
                )
            )
        return (
            id(self.model),
            tuple(per_experiment),
            tuple(int(i) for i in np.asarray(self.free_idx)),
            tuple(self.rate_transforms),
            tuple(int(i) for i in np.asarray(self.ic_idx)),
            self.ic_fixed_total,
            self.has_rate_prior,
            atol_cache_key(self.prior_mask),
            atol_cache_key(self.prior_std),
            self.ic_prior,
        )

    def models(self) -> tuple:
        """The models :meth:`structure_key` keys by ``id``: a cache holding a
        program under that key holds these too, so no other model can take
        one of their ``id`` values while the entry lives."""
        return (self.model, *(r.model for r in self.reactors))

    def values(self, p, C0s) -> dict[str, float]:
        """Physical values of the estimated quantities at ``(p, C0s)`` (pool
        ratios ``c_j / c_0`` for a fixed-total split)."""
        rate = [float(p[self.model.param_index[n]]) for n in self.free_params]
        idx = np.asarray(self.ic_idx)
        if self.ic_fixed_total:
            pools = [float(C0[i] / C0[idx[0]]) for C0 in C0s for i in idx[1:]]
        else:
            pools = [float(C0[i]) for C0 in C0s for i in idx]
        return dict(zip(self.names, rate + pools, strict=True))

    def _pool_theta(self, C0):
        """One experiment's pool coordinates at its ``C0``."""
        pools = C0[self.ic_idx]
        if self.ic_fixed_total:
            return jnp.log(pools[1:]) - jnp.log(pools[0])
        return jnp.log(pools)

    def _theta(self, p, C0_list):
        """The estimated quantities' unconstrained coordinates at ``p`` and
        ``C0_list``: the rates through their transforms, then each
        experiment's pool coordinates."""
        rate_theta = [
            jnp.atleast_1d(to_unconstrained(p[i], t))
            for i, t in zip(self.free_idx, self.rate_transforms, strict=True)
        ]
        pool_theta = [self._pool_theta(C0) for C0 in C0_list] if self.m_theta else []
        return jnp.concatenate(rate_theta + pool_theta)

    def _scaled_outputs(self, theta, p, tobs_list, C0_list):
        """The noise-scaled predictions ``Sigma^{-1/2} y`` at the unconstrained
        coordinates ``theta`` (plus the prior rows, when priors are active),
        stacked over the experiments: the vector :meth:`jacobian`
        differentiates. An unmeasured (masked) entry is exactly 0. Pure JAX."""
        d, m = len(self.free_params), self.m_theta
        trs = self.rate_transforms
        # No rate parameters (only initial pools estimated): an empty block.
        physical = (
            jnp.stack([from_unconstrained(theta[i], trs[i]) for i in range(d)]) if d else theta[:0]
        )
        pp = p.at[self.free_idx].set(physical)
        parts = []
        for e, (rctr, C0, tobs) in enumerate(zip(self.reactors, C0_list, tobs_list, strict=True)):
            if self.ic_species:
                th_e = theta[d + e * m : d + (e + 1) * m]
                if self.ic_fixed_total:
                    pools = _simplex_pools(th_e, jnp.sum(C0[self.ic_idx]))
                else:
                    pools = jnp.exp(th_e)
                C0 = C0.at[self.ic_idx].set(pools)
            t_native = tobs * self.time_factor[e]
            C = rctr.solve(C0, params=pp, t_span=(0.0, self.t_end[e]), t_eval=t_native).C
            y = observe(C, pp, self.obs_idx[e], self.obs_fn[e], t=tobs)
            keep = self.keep[e]
            if keep is not None:
                # Forward-mode AD: the select drops the tangent of the
                # unselected branch, so a non-finite one there cannot leak.
                y = jnp.where(keep, y, 0.0)
            parts.append((y / self.sigma_div[e]).reshape(-1))
        if self.has_rate_prior:
            parts.append(self.prior_mask * physical / self.prior_std)
        if self.ic_prior:
            parts.append(theta[d:] / self.ic_prior)
        return jnp.concatenate(parts)

    def jacobian(self, p, tobs_list, C0_list):
        """Noise-scaled sensitivity ``Sigma^{-1/2} S`` at parameters ``p`` for
        sampling times ``tobs_list`` (each in its experiment's ``time_unit``)
        and initial states ``C0_list`` (one per experiment), in unconstrained
        coordinates. An unmeasured (masked) entry gives an exactly zero row,
        even where the prediction is not finite. Pure JAX."""
        return jax.jacfwd(lambda th: self._scaled_outputs(th, p, tobs_list, C0_list))(
            self._theta(p, C0_list)
        )

    def outputs(self, p, tobs_list, C0_list):
        """Noise-scaled predictions ``Sigma^{-1/2} y`` at ``(p, tobs_list,
        C0_list)``, stacked over the experiments in the row order of
        :meth:`jacobian` (an unmeasured entry is exactly 0). Pure JAX."""
        return self._scaled_outputs(self._theta(p, C0_list), p, tobs_list, C0_list)

    def outputs_and_jacobian(self, p, tobs_list, C0_list):
        """:meth:`outputs` and :meth:`jacobian` from one forward-mode pass.

        Returns
        -------
        y : jnp.ndarray, shape (n_rows,)
            The noise-scaled predictions.
        J : jnp.ndarray, shape (n_rows, n)
            Their Jacobian with respect to the unconstrained coordinates.
        """

        def both(theta):
            y = self._scaled_outputs(theta, p, tobs_list, C0_list)
            return y, y

        J, y = jax.jacfwd(both, has_aux=True)(self._theta(p, C0_list))
        return y, J

    def information(self, p, tobs_list, C0_list):
        """Fisher information ``J^T J`` at ``(p, tobs_list, C0_list)``. Pure JAX."""
        J = self.jacobian(p, tobs_list, C0_list)
        return J.T @ J
