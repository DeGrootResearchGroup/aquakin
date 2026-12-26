"""The calibration result: :class:`CalibrationResult`, the posterior-predictive
:class:`PredictiveBand` and the sampled posterior :class:`PosteriorSamples`."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple

import jax.numpy as jnp
import numpy as np

from aquakin.integrate._config import on_inlet_clock
from aquakin.integrate._linalg import _covariance_eigh
from aquakin.integrate._solver import native_time_factor
from aquakin.integrate._transforms import from_unconstrained, to_unconstrained
from aquakin.integrate.batch_run import Run, as_events, split_runs
from aquakin.integrate.calibration.multistart import _is_solve_failure
from aquakin.integrate.calibration.noise import interval_quantile
from aquakin.integrate.calibration.saved import read_calibration, save_calibration
from aquakin.integrate.events import events_to_native_time
from aquakin.integrate.reactor_parameters import parameter_model

if TYPE_CHECKING:
    from aquakin.integrate._common import Reactor
    from aquakin.integrate.calibration.noise import NoiseInformation
    from aquakin.integrate.calibration.problem import _CalibrationProblem, _ForwardModel


# --- Result dataclasses ------------------------------------------------


class _FitRecord(NamedTuple):
    """What a fit leaves on its :class:`CalibrationResult` for the posterior
    sampler: the resolved problem, the forward model it was fitted through, and
    the MAP in the unconstrained coordinates (rates, then fitted pools)."""

    problem: _CalibrationProblem
    forward_model: _ForwardModel
    theta_map: np.ndarray


@dataclass
class PosteriorSamples:
    """Draws from the posterior of a calibration, from :func:`aquakin.sample_posterior`.

    Attributes
    ----------
    draws : np.ndarray
        Full parameter vectors, shape ``(n_chains * n_draws, n_params)``, laid
        out as :meth:`CalibrationResult.posterior_draws` lays them out: the free
        parameters drawn, the fixed ones at their calibrated values. Chain 0's
        draws come first. Pass it as ``draws=`` to
        :meth:`CalibrationResult.predictive_band`, or as ``param_draws`` to the
        experiment-design functions.
    parameter_names : list[str]
        The free rate parameters, in the order of ``params_named``.
    params_named : dict[str, np.ndarray]
        The draws of each free parameter in physical units, shape
        ``(n_chains * n_draws,)``, by name.
    ic_draws : list[dict[str, np.ndarray]] or None
        With fitted initial pools, the draws of each dataset's pools in physical
        units, by species (the layout of ``CalibrationResult.ic_named``).
        ``None`` when no pools were fitted.
    chains : np.ndarray
        The chains in the sampled (unconstrained) coordinates, shape
        ``(n_chains, n_draws, n_coordinates)``, columns as ``coordinate_names``.
    coordinate_names : list[str]
        The sampled coordinates: the rate names, then ``"ic[k].<species>"`` for
        the log of each fitted pool (``"ic[k].<c_j>:<c_0>"`` for the log-ratio
        coordinates of a fixed-total split).
    r_hat : dict[str, float]
        Rank-normalized split R-hat of each coordinate, the larger of its bulk
        and folded (tail) values. Close to 1 when the chains agree; above about
        1.01 the chains have not converged to the same distribution.
    ess_bulk : dict[str, float]
        Bulk effective sample size of each coordinate, over every chain: the
        number of independent draws carrying the same information about the
        centre of the distribution. The Monte Carlo error of a posterior mean is
        about ``std / sqrt(ess_bulk)``.
    acceptance_rate : np.ndarray
        Fraction of proposals each chain accepted after the warm-up, shape
        ``(n_chains,)``.
    """

    draws: np.ndarray
    parameter_names: list[str]
    params_named: dict[str, np.ndarray]
    ic_draws: list | None
    chains: np.ndarray
    coordinate_names: list[str]
    r_hat: dict[str, float]
    ess_bulk: dict[str, float]
    acceptance_rate: np.ndarray


@dataclass
class PredictiveBand:
    """Posterior-predictive band from :meth:`CalibrationResult.predictive_band`.

    Attributes
    ----------
    t : np.ndarray
        Output time grid, shape ``(n_t,)`` (the ``t_eval`` passed in).
    median : np.ndarray
        Pointwise median over the posterior draws, shape ``(n_t, n_species)``
        (or ``(n_t, n_observed)`` if ``observed_species`` was given).
    lo, hi : np.ndarray
        Lower / upper percentile envelopes, same shape as ``median``.
    percentiles : tuple[float, float]
        The ``(lo, hi)`` percentiles used.
    n_valid : int
        Number of posterior draws that solved to a finite trajectory and were
        included in the percentiles.
    species : list[str] or None
        Observed-species labels for the columns, or ``None`` for all species.
    """

    t: np.ndarray
    median: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    percentiles: tuple[float, float]
    n_valid: int
    species: list[str] | None = None


def warn_unscaled_posterior(result: CalibrationResult, use: str) -> None:
    """Warn that ``use`` reads the Laplace posterior of a fit whose loss is not
    a likelihood (``"mse"`` or ``"wmse"``), so its covariance has the right
    shape but not the right absolute scale.

    Such a fit carries no ``log_likelihood`` but does count its observations;
    a result built by hand counts none and is not warned about.

    Parameters
    ----------
    result : CalibrationResult
        The fit whose posterior is used.
    use : str
        What uses it, to start the message.
    """
    if result.log_likelihood is None and result.n_observations is not None:
        warnings.warn(
            f"{use} uses the Laplace posterior of a fit with loss='mse' or "
            "'wmse', which is not a likelihood: its covariance has the right "
            "shape but not the right scale, so the spread it gives is not an "
            "uncertainty. Refit with loss='nll' and a sigma (or "
            "sigma='estimate').",
            UserWarning,
            stacklevel=3,
        )


def warn_undetermined_posterior(result: CalibrationResult, use: str) -> None:
    """Warn that ``use`` holds a parameter at its fitted value although its
    standard deviation is infinite: the Laplace covariance has no variance for a
    direction the data do not determine, so what is built on it is too narrow.

    Parameters
    ----------
    result : CalibrationResult
        The fit whose posterior is used.
    use : str
        What uses it, to start the message.
    """
    held = [n for n, sd in (result.params_named_std or {}).items() if np.isposinf(sd)]
    if held:
        warnings.warn(
            f"{use} holds {held} at the fitted value, although the fit does not determine "
            "it (its standard deviation is inf), so the spread it gives is too small.",
            UserWarning,
            stacklevel=3,
        )


@dataclass
class CalibrationResult:
    """Result of :func:`calibrate`.

    Attributes
    ----------
    params : jnp.ndarray
        Full parameter vector after optimisation (fixed entries unchanged).
    params_named : dict[str, float]
        Free parameters by namespaced name, in physical space.
    loss : float
        The full scalar objective at the MAP: the summed data loss plus any
        prior penalty. It is the same value regardless of ``optimizer``. For
        ``loss="nll"`` the data loss is the Gaussian negative log-likelihood
        less its constant ``(N/2) log(2 pi)``: it includes the
        ``sum(log(sigma))`` normalizer, which the Gauss-Newton
        ``0.5*||residual||^2`` drops. It is therefore not ``-log_likelihood``;
        use ``log_likelihood`` for model comparison.
    converged : bool
        Whether SciPy declared convergence.
    message : str
        Optimiser status message.
    n_iter : int
        Optimiser iteration count: ``nit`` for the L-BFGS-B optimiser, and the
        Jacobian-evaluation count (``njev``, ~one per trust-region iteration) for
        the Gauss-Newton least-squares optimiser, which exposes no direct
        iteration count. Either way it is an iteration-scale figure, not the raw
        residual/function-evaluation count.
    parameter_names : list[str]
        Ordered free-parameter names. Matches the rows / cols of
        ``posterior_cov`` and ``hessian_unconstrained`` when present.
    transforms : list[str]
        Transform used for each free parameter, in the same order.
    posterior_cov : jnp.ndarray, optional
        ``(d, d)`` covariance matrix of the rate parameters in *unconstrained*
        space (Laplace). With ``LaplaceConfig(include_ic=True)`` it is the rate
        block of ``joint_cov`` (marginal over the fitted pools); otherwise it is
        conditional on the pools held at their MAP. ``None`` if
        ``laplace=False`` was passed.
    posterior_std_unconstrained : jnp.ndarray, optional
        Marginal std devs in unconstrained space.
    params_named_std : dict[str, float], optional
        Marginal std devs propagated back to physical space via the
        delta method (``|dp/dtheta| * std_unconstrained``).
    hessian_unconstrained : jnp.ndarray, optional
        Rate-rate block of the loss Hessian at the MAP, unconstrained space:
        finite-difference for ``LaplaceConfig(method="fd")``, Gauss-Newton
        ``J^T J`` (the Fisher information for ``loss="nll"``) for
        ``method="gauss_newton"``.
    priors_applied : dict[str, tuple[float, float]], optional
        Gaussian priors (physical-space ``(mean, std)``) that were added to the
        objective, by free-parameter name. Empty if no priors were active.
    C0_fitted : list[jnp.ndarray], optional
        When ``free_ic`` is used, the fitted initial-state vector for each
        dataset (full species vectors, free pools set to their fitted values).
        ``None`` if no initial conditions were fit.
    ic_named : list[dict[str, float]], optional
        When ``free_ic`` is used, the fitted free initial pools per dataset, by
        species name. ``None`` if no initial conditions were fit.
    joint_cov : jnp.ndarray, optional
        With ``LaplaceConfig(include_ic=True)`` and fitted pools, or a Laplace
        posterior of a fit of the pools alone (no free rate), the joint
        covariance of the rate parameters and the fitted pools in unconstrained
        space (pools in log space), ordered as ``joint_names``. ``None``
        otherwise.
    joint_hessian : jnp.ndarray, optional
        The joint Hessian ``joint_cov`` was built from, same ordering.
    joint_names : list[str], optional
        Row/column names of ``joint_cov``: the rate names, then
        ``"ic[k].<species>"`` for each dataset ``k``'s fitted pools.
    ic_named_std : list[dict[str, float]], optional
        Marginal std devs of the fitted pools in physical units, per dataset
        and by species (same layout as ``ic_named``). Only with
        ``include_ic=True`` or a fit of the pools alone.
    ic_fractions : list[dict[str, float]], optional
        With ``FreeICConfig(fixed_total=True)``, the fitted split of each
        dataset's total, as fractions summing to 1, by species. ``None``
        otherwise.
    ic_fractions_std : list[dict[str, float]], optional
        Std devs of ``ic_fractions`` (delta method from the joint covariance of
        the log-ratio coordinates). Only with ``fixed_total``, and
        ``include_ic=True`` or a fit of the pools alone.
    at_bound : dict[str, str]
        The fitted quantities that ended on an optimiser bound, mapped to
        ``"lower"`` or ``"upper"``: free rate parameters by name and fitted
        initial pools as ``"ic[k].<species>"``. Empty when nothing is on a
        bound. The bound is an active constraint there, so the local curvature
        does not describe their uncertainty: their ``params_named_std`` /
        ``ic_named_std`` and ``posterior_std_unconstrained`` entries are
        ``nan``, they have zero variance in ``posterior_cov`` / ``joint_cov``
        (posterior draws keep them on the bound), and the other parameters'
        covariance is conditional on them staying on the bound. A
        ``RuntimeWarning`` names them. Use :func:`aquakin.profile_likelihood`
        for a one-sided interval, or revisit the bound.
    sigma_estimate : np.ndarray, optional
        With ``loss="nll", sigma="estimate"``, the estimated noise standard
        deviation of each observed output, ``sqrt(SSE_j / N_j)`` at the MAP
        (pooled over the datasets), shape ``(n_observed,)``. ``None``
        otherwise. This maximum-likelihood value is a little low for a small
        data set; the standard deviations of the parameters are formed from it
        corrected for the quantities fitted (see ``degrees_of_freedom``).
    degrees_of_freedom : dict[str, float], optional
        With a Laplace posterior and ``loss="nll"``, the degrees of freedom of
        each standard deviation, by the names of ``joint_names`` or else
        ``parameter_names``: a 95 % interval is ``theta +/- t * std`` with ``t``
        the 97.5 % quantile of Student's t at that number. It is ``inf`` with a
        given ``sigma`` (the normal quantile, 1.96). With ``sigma="estimate"``
        and one output it is the observations less the fitted quantities,
        initial pools included even when their values are held in the standard
        deviations, since fitting them used up data all the same. With several
        outputs it lies between that of the outputs that determine the
        parameter; see
        :mod:`aquakin.integrate.calibration.noise`. ``nan`` for a parameter on
        a bound or one the data do not determine, ``None`` for ``"mse"`` and
        ``"wmse"``, whose standard deviations have no scale.
    log_likelihood : float, optional
        With ``loss="nll"``, the Gaussian log-likelihood of the observations at
        the fitted parameters, complete with its ``-(N/2) log(2 pi)`` constant
        and without any prior penalty (with ``sigma="estimate"``, at the
        estimated noise levels). It is the maximized log-likelihood when the fit
        had no prior. ``None`` for the other losses, which are not likelihoods.
    n_observations : int, optional
        The number of observed (non-``NaN``) entries over every dataset.
    n_estimated : int, optional
        The number of estimated quantities ``k`` the information criteria
        count: the free rate parameters, the fitted initial-pool coordinates of
        every dataset, and with ``sigma="estimate"`` one noise level per
        observed output. See :func:`aquakin.aic`.
    """

    params: jnp.ndarray
    params_named: dict[str, float]
    loss: float
    converged: bool
    message: str
    n_iter: int
    parameter_names: list[str]
    transforms: list[str]
    posterior_cov: jnp.ndarray | None = None
    posterior_std_unconstrained: jnp.ndarray | None = None
    params_named_std: dict[str, float] | None = field(default=None)
    hessian_unconstrained: jnp.ndarray | None = None
    priors_applied: dict[str, tuple[float, float]] = field(default_factory=dict)
    C0_fitted: list | None = None
    ic_named: list | None = None
    joint_cov: jnp.ndarray | None = None
    joint_hessian: jnp.ndarray | None = None
    joint_names: list[str] | None = None
    ic_named_std: list | None = None
    ic_fractions: list | None = None
    ic_fractions_std: list | None = None
    at_bound: dict[str, str] = field(default_factory=dict)
    sigma_estimate: np.ndarray | None = None
    log_likelihood: float | None = None
    n_observations: int | None = None
    n_estimated: int | None = None
    degrees_of_freedom: dict[str, float] | None = None
    # What :func:`aquakin.compare_models` checks: a fingerprint of the
    # observations and their times, and whether the objective carried a prior.
    _observations_key: str | None = field(default=None, repr=False)
    _prior_in_loss: bool = field(default=False, repr=False)
    # The resolved problem and forward model the fit ran on, for
    # :func:`aquakin.sample_posterior` (``None`` on a result built by hand).
    _fit_record: _FitRecord | None = field(default=None, repr=False, compare=False)
    # With an estimated noise, each output's information and degrees of freedom,
    # for Student-t draws.
    _noise_information: NoiseInformation | None = field(default=None, repr=False, compare=False)
    # On a result read by :func:`load_calibration`: the names and model
    # fingerprints it was saved with, so it can be saved again.
    _model_record: dict | None = field(default=None, repr=False, compare=False)

    @property
    def _time_unit(self) -> str | None:
        """The ``time_unit`` the fit was given, also once saved and
        loaded; ``None`` for one given none (or saved before it was recorded)."""
        if self._fit_record is not None:
            return self._fit_record.forward_model.time_unit
        return (self._model_record or {}).get("fit_time_unit")

    def save(self, folder, *, model=None):
        """Save the fit to a folder of plain files, to read back with
        :func:`aquakin.load_calibration`.

        The folder holds ``fit.yaml`` (the summary: fitted values and their
        std, loss, optimizer status, transforms, priors, the
        information-criteria counts, fitted initial pools, the fingerprint and
        time unit of each model, the unit of each observed output, which
        ``sigma_estimate`` is in, and the aquakin version), ``parameters.yaml`` (the full
        parameter vector by name) and, when the fit has them, the matrices
        ``covariance.csv``, ``hessian.csv``, ``joint_covariance.csv``,
        ``joint_hessian.csv``, ``noise_information.csv`` (what an estimated
        noise level adds to the uncertainty) and the fitted initial states
        ``initial_states.csv``, every row and column named. Floats are written
        with ``repr``, so every number reads back exactly. The forward model
        and the objective the fit ran on are not saved.

        Parameters
        ----------
        folder : str or pathlib.Path
            The folder to write (created if needed). It must not hold a saved
            fit already.
        model : CompiledModel, optional
            The calibrated model (``reactor.model``), which names the full
            parameter vector. Only needed for a result that came from neither
            a fit nor :func:`aquakin.load_calibration` (built by hand); such a
            result also has no model fingerprint other than this model's.

        Returns
        -------
        pathlib.Path
            The folder.

        Raises
        ------
        FileExistsError
            If the folder already holds a saved fit's files.
        ValueError
            If the result does not know its model and ``model`` is not given,
            or ``model`` does not have the result's number of parameters.
        """
        return save_calibration(self, folder, model)

    def intervals(self, level: float = 0.95) -> dict[str, tuple[float, float]]:
        """The Laplace confidence interval of each fitted quantity.

        Formed in the coordinates the fit ran in and mapped to physical values, so
        a rate fitted in log space has an interval that is not symmetric and never
        reaches zero. The multiplier is Student's t quantile at the quantity's
        ``degrees_of_freedom``: the normal one, 1.96 at 95 %, with a given
        ``sigma``.

        With ``sigma="estimate"`` and several outputs the interval is approximate:
        for two equally informative outputs of a few points each, a nominal 95 %
        interval covers less (88 % at 6 points each, 92 to 93 % at 13).

        Parameters
        ----------
        level : float
            The confidence level, strictly between 0 and 1.

        Returns
        -------
        dict of str to tuple of float
            ``(low, high)`` in physical units, by the names of ``joint_names`` or
            else ``parameter_names`` (a fitted pool, ``"ic[k].<species>"``, only
            when the posterior includes the pools). ``(nan, nan)`` for a quantity
            on an optimizer bound, and the whole range its transform allows for one
            the data do not determine.

        Raises
        ------
        ValueError
            If ``level`` is not between 0 and 1, there is no Laplace posterior, the
            loss was not a likelihood, or the fit was saved by an aquakin that did
            not correct its standard deviations.
        """
        if not 0.0 < level < 1.0:
            raise ValueError(f"level must lie strictly between 0 and 1; got {level!r}.")
        cov = self.posterior_cov if self.joint_cov is None else self.joint_cov
        if cov is None:
            raise ValueError(
                "intervals requires a Laplace posterior; call calibrate(..., laplace=True)."
            )
        if self.degrees_of_freedom is None:
            raise ValueError(
                "This fit's standard deviations have no confidence level: its loss was 'mse' or "
                "'wmse', which is not a likelihood, or it was saved before aquakin corrected "
                "them. Refit with loss='nll' and a sigma (or sigma='estimate')."
            )
        names = list(self.degrees_of_freedom)
        transforms = [*self.transforms, *["positive_log"] * (len(names) - len(self.transforms))]
        half = interval_quantile(level, list(self.degrees_of_freedom.values())) * np.sqrt(
            np.diag(np.asarray(cov))
        )
        out = {}
        for name, transform, h in zip(names, transforms, half, strict=True):
            if np.isnan(h) and name not in self.at_bound:
                h = np.inf  # the data do not determine it
            theta = to_unconstrained(self._fitted_value(name), transform, xp=np)
            with np.errstate(over="ignore"):
                low, high = (from_unconstrained(theta + d, transform, xp=np) for d in (-h, h))
            out[name] = (float(low), float(high))
        return out

    def _fitted_value(self, name: str) -> float:
        """The fitted value of a rate, a pool ``"ic[k].<species>"`` or a ratio of
        pools ``"ic[k].<c_j>:<c_0>"``."""
        if name in self.params_named:
            return self.params_named[name]
        assert self.ic_named is not None, "a name that is no rate is a fitted pool"
        dataset, _, pool = name.removeprefix("ic[").partition("].")
        pools = self.ic_named[int(dataset)]
        if pool in pools:
            return pools[pool]
        over, _, under = pool.partition(":")
        return pools[over] / pools[under]

    def posterior_draws(self, model, n_draw: int = 200, *, seed: int = 0) -> np.ndarray:
        """Full parameter vectors drawn from the Laplace posterior.

        Draws the free rate parameters from ``N(MAP, posterior_cov)`` in
        unconstrained space, or with an estimated noise level
        (``sigma="estimate"``) from the wider Student-t posterior that not
        knowing the noise gives, maps each draw to physical values, and sets it into
        the fitted parameter vector ``params``; fixed parameters keep their
        values. An exactly null (non-identifiable) direction of the Hessian is
        not in ``posterior_cov`` and is not sampled; such parameters have an
        infinite ``params_named_std``. A parameter that ended on an optimiser
        bound (``at_bound``) has zero variance and stays on the bound in every
        draw. Initial pools are not drawn. The
        rows can be passed as ``param_draws`` to the experiment-design
        functions, and :meth:`predictive_band` propagates the same draws.

        Parameters
        ----------
        model : CompiledModel
            The calibrated model (``reactor.model``), to place the free
            parameters in the full vector.
        n_draw : int
            Number of draws.
        seed : int
            Seed for the draws (reproducible).

        Returns
        -------
        np.ndarray
            Shape ``(n_draw, n_params)``.

        Raises
        ------
        ValueError
            If there is no Laplace posterior, it has no positive-variance
            direction, or the fit freed no rate parameter.
        """
        if self.posterior_cov is None:
            raise ValueError(
                "posterior_draws requires a Laplace posterior; call calibrate(..., laplace=True)."
            )
        if not self.parameter_names:
            raise ValueError(
                "This fit freed only initial pools, and Laplace draws are of the rate "
                "parameters. For draws of the pools use aquakin.sample_posterior "
                "(a loss='nll' fit), which returns them as ic_draws."
            )
        warn_unscaled_posterior(self, "posterior_draws")
        names = self.parameter_names
        free_idx = np.asarray([model.param_index[n] for n in names])
        theta_map = np.array(
            [
                float(to_unconstrained(jnp.asarray(self.params_named[n]), t))
                for n, t in zip(names, self.transforms, strict=True)
            ]
        )

        # Draw from N(theta_map, posterior_cov), the covariance that also backs
        # params_named_std. Eigen-decompose to sample; an exactly null Hessian
        # direction has zero variance in posterior_cov and is not sampled. The
        # test is on the correlation matrix, so it does not compare units.
        d, w, V, null = _covariance_eigh(np.asarray(self.posterior_cov, dtype=float))
        pos = ~null
        if not np.any(pos):
            raise ValueError(
                "Posterior covariance has no positive-variance directions; the "
                "Laplace posterior is degenerate."
            )
        warn_undetermined_posterior(self, "posterior_draws")
        rng = np.random.default_rng(seed)
        z = rng.standard_normal((n_draw, int(pos.sum())))
        steps = (z * np.sqrt(w[pos])) @ V[:, pos].T * d
        if self._noise_information is not None:
            steps *= self._noise_information.spread_factors(n_draw, rng)[:, : len(names)]
        thetas = theta_map[None, :] + steps
        out = np.tile(np.asarray(self.params, dtype=float), (n_draw, 1))
        for i, t in enumerate(self.transforms):
            out[:, free_idx[i]] = np.asarray(from_unconstrained(jnp.asarray(thetas[:, i]), t))
        return out

    def predictive_band(
        self,
        reactor: Reactor,
        C0: jnp.ndarray | Run,
        t_eval: jnp.ndarray,
        *,
        n_draw: int = 200,
        percentiles: tuple[float, float] = (2.5, 97.5),
        seed: int = 0,
        observed_species: list[str] | None = None,
        draws: np.ndarray | None = None,
    ) -> PredictiveBand:
        """Posterior-predictive band by propagating posterior draws through a solve.

        Samples the calibrated parameters from the Laplace posterior with
        :meth:`posterior_draws` (or takes the given ``draws``), integrates
        ``reactor`` from ``C0`` over ``t_eval``, and returns the pointwise
        percentile envelope across draws. The Laplace draws are taken from
        ``self.posterior_cov``, the covariance behind ``params_named_std``. A
        parameter on an exactly null Hessian direction (infinite std) is not
        sampled, so the draws stay finite.

        Without ``draws``, requires that the calibration was run with
        ``laplace=True`` (so a Hessian is available). The supplied ``C0`` may
        differ from the calibration initial state --- e.g. propagate the
        calibrated-rate uncertainty through a held-out / validation batch.

        Parameters
        ----------
        reactor : Reactor
            Reactor to integrate (forward solves only; any adjoint is fine).
        C0 : jnp.ndarray or Run
            Initial state to propagate, or the :class:`~aquakin.Run` that starts there
            (its times in the unit of the fit's).
        t_eval : jnp.ndarray
            Output times, in the model's time unit whatever unit the fit's times
            were in; the band is reported at these points. An inlet expression
            the reactor carries is read in the unit of the fit's times, as the
            fit read it.
        n_draw : int
            Number of posterior draws.
        percentiles : tuple[float, float]
            Lower / upper band percentiles (default the central 95%).
        seed : int
            Seed for the draws (reproducible).
        observed_species : list[str], optional
            Restrict the returned band to these species. ``None`` returns all.
        draws : np.ndarray, optional
            Full parameter vectors to propagate, shape ``(n, n_params)``, such
            as ``PosteriorSamples.draws`` from :func:`aquakin.sample_posterior`.
            ``n_draw`` and ``seed`` are then not used. ``None`` (default) draws
            from the Laplace posterior.

        Returns
        -------
        PredictiveBand

        Raises
        ------
        ValueError
            If ``draws`` is not given and there is no Laplace posterior, or
            ``draws`` does not have one column per model parameter.
        RuntimeError
            If no draw gives a finite trajectory. A draw whose solve fails is
            left out of the band; any other error from a solve propagates.
        """
        if draws is None and self.posterior_cov is None:
            raise ValueError(
                "predictive_band requires a Laplace posterior; call calibrate(..., laplace=True)."
            )
        C0, runs = split_runs(C0)
        if runs is None and self._fit_record is not None and self._fit_record.problem.runs:
            raise ValueError(
                "this fit's batches were each a Run, with their own conditions or doses, and "
                "C0 is a plain state: a band from it would leave them out. Give the Run to "
                "predict (Run(C0) for none)."
            )
        model = parameter_model(reactor)
        if draws is None:
            draws = self.posterior_draws(model, n_draw, seed=seed)
        draws = np.atleast_2d(np.asarray(draws, dtype=float))
        if draws.shape[1] != model.n_params:
            raise ValueError(
                f"draws has {draws.shape[1]} columns; the model has "
                f"{model.n_params} parameters (pass full parameter vectors, "
                "such as PosteriorSamples.draws)."
            )
        reactor = on_inlet_clock(reactor, self._time_unit)
        C0_j = jnp.asarray(C0)
        how: dict[str, Any] = {}
        if runs is not None:
            events = as_events(runs[0].events, model.species_index)
            factor = native_time_factor(reactor.model.time_unit, self._time_unit)
            how = {
                "conditions": runs[0].conditions,
                "events": events_to_native_time(events, factor) or None,
            }
        t_eval_j = jnp.asarray(t_eval)
        t_end = float(np.asarray(t_eval)[-1])
        curves = []
        first_error = None
        for p in draws:
            p = jnp.asarray(p)
            try:
                cc = np.asarray(
                    reactor.solve(C0_j, params=p, t_span=(0.0, t_end), t_eval=t_eval_j, **how).C
                )
            except Exception as exc:
                if not _is_solve_failure(exc):
                    raise
                if first_error is None:
                    first_error = exc  # keep the first cause, to report if all fail
                continue
            if np.all(np.isfinite(cc)):
                curves.append(cc)
        if not curves:
            # Don't swallow the cause: surface the first solve failure (or note
            # that every draw merely went non-finite) instead of a bare message.
            if first_error is not None:
                raise RuntimeError(
                    "All posterior draws failed to solve; the first error is the "
                    "direct cause above."
                ) from first_error
            raise RuntimeError(
                "All posterior draws produced a non-finite trajectory (no "
                "exception raised) -- the Laplace draws may leave the feasible "
                "region; check the fit and params_named_std for poorly identified "
                "parameters."
            )
        curves = np.array(curves)
        lo = np.percentile(curves, percentiles[0], axis=0)
        hi = np.percentile(curves, percentiles[1], axis=0)
        median = np.percentile(curves, 50.0, axis=0)
        if observed_species is not None:
            sp_idx = [model.species_index[s] for s in observed_species]
            lo, hi, median = lo[:, sp_idx], hi[:, sp_idx], median[:, sp_idx]
        return PredictiveBand(
            t=np.asarray(t_eval),
            median=median,
            lo=lo,
            hi=hi,
            percentiles=(percentiles[0], percentiles[1]),
            n_valid=len(curves),
            species=list(observed_species) if observed_species is not None else None,
        )


def load_calibration(folder) -> CalibrationResult:
    """Read a fit saved by :meth:`CalibrationResult.save`.

    Every number the fit carried comes back exactly, including what the
    information criteria check, so :func:`aquakin.aic` and
    :func:`aquakin.compare_models` work on it as on the fit itself. Methods
    that take the model or reactor (:meth:`~CalibrationResult.posterior_draws`,
    :meth:`~CalibrationResult.predictive_band`) work too. The forward model the
    fit ran on is not saved, so :func:`aquakin.sample_posterior` needs the
    result a fit returns.

    A fit an older aquakin saved with ``sigma="estimate"`` keeps the standard
    deviations it was saved with, which are not corrected for the number of
    fitted quantities; a ``UserWarning`` says so.

    Parameters
    ----------
    folder : str or pathlib.Path
        The folder written by :meth:`CalibrationResult.save`.

    Returns
    -------
    CalibrationResult

    Raises
    ------
    FileNotFoundError
        If the folder does not exist, or a file of the saved fit is missing.
    ValueError
        If a file is damaged, or the fit was saved in another format (by a
        newer aquakin).
    """
    result = CalibrationResult(**read_calibration(folder))
    if (
        result.sigma_estimate is not None
        and result.params_named_std is not None
        and result.degrees_of_freedom is None
    ):
        warnings.warn(
            f"The fit in {folder} was saved by an aquakin that did not correct its standard "
            "deviations for the number of fitted quantities. They are read as they were saved, "
            "and are too small for a small data set, as are intervals and draws made from them: "
            "refit to correct them.",
            UserWarning,
            stacklevel=2,
        )
    return result
