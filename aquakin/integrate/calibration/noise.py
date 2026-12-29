"""The small-sample correction of a fit whose noise level is estimated from the
data (``loss="nll", sigma="estimate"``).

The fit's own noise estimate is the RMS residual, ``sigma_j^2 = SSE_j / N_j``,
which is too small: the fitted quantities have already followed part of the
noise. The unbiased variance divides by the residual degrees of freedom ``N_j -
p_j`` instead, and an interval built on it takes Student's t quantile, not the
normal one.

With one output and no prior, ``p`` is the number of fitted quantities and the
result is exact for a linear model. With several outputs, each with a noise
level of its own, a fitted quantity is determined by some outputs more than by
others. Then ``p_j = trace(H^-1 F_j)`` is output ``j``'s share, with ``F_j =
J_j^T J_j / sigma_j^2`` its information and ``H = sum_j F_j + P`` the whole,
``P`` the priors'. The shares sum to the number of fitted quantities, less what
the priors supply. The variance of quantity ``i`` is then a combination of the
outputs' noise variances, and its degrees of freedom follow from the weights
(Satterthwaite's approximation)::

    nu_i = v_i^2 / sum_j (v_ij^2 / (N_j - p_j)),    v_ij = c_i^T F_j c_i

with ``c_i`` column ``i`` of the covariance. The approximation treats the
outputs' relative weights as known; with two equally informative outputs of a
few points each they are not, and intervals stay somewhat too narrow.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np
from scipy.stats import t as student_t

from aquakin.integrate._linalg import _null_directions, _null_inverse, _scaled_eigh

if TYPE_CHECKING:
    from aquakin.integrate.calibration.problem import _CalibrationProblem

#: Residual degrees of freedom at or below this are none: the fit passes through
#: the output's observations, whose scatter then says nothing about the noise.
_NO_DOF = 1e-6


@dataclass(frozen=True, eq=False)
class NoiseInformation:
    """What the estimated noise contributes to a fit's uncertainty.

    Attributes
    ----------
    output_dof : np.ndarray, shape (n_outputs,)
        Residual degrees of freedom of each observed output, ``N_j - p_j``; 0
        for an output that leaves none.
    information : np.ndarray, shape (n_outputs, d, d)
        Each output's information on the reported coordinates at its corrected
        noise level (zero for an output without degrees of freedom).
    prior : np.ndarray, shape (d, d)
        The priors' information.
    fixed : np.ndarray of bool, shape (d,)
        Coordinates held on an optimizer bound.
    unseen : np.ndarray of bool or None
        Coordinates that change nothing in the objective: its Hessian is zero there.
        ``None`` when none was formed. Not saved with a fit: only the profile that
        makes the fit reads it.
    """

    output_dof: np.ndarray
    information: np.ndarray
    prior: np.ndarray
    fixed: np.ndarray
    unseen: np.ndarray | None = field(default=None, repr=False)

    def total(self, weights=None) -> np.ndarray:
        """The information of every source, the outputs' times ``weights``."""
        w = np.ones(len(self.output_dof)) if weights is None else weights
        return np.einsum("j,jab->ab", w, self.information) + self.prior

    def variances(self, weights=None) -> tuple[np.ndarray, np.ndarray]:
        """``(cov, var)`` of :meth:`total` over the free coordinates: ``var`` is
        infinite for a coordinate the information does not determine, and both
        are zero for a fixed one."""
        d = self.prior.shape[0]
        cov, var = np.zeros((d, d)), np.zeros(d)
        keep = ~self.fixed
        if keep.any():
            on = np.ix_(keep, keep)
            cov[on], std, _w = _null_inverse(self.total(weights)[on])
            var[keep] = std**2
        return cov, var

    def variance_ratio(self, n_observed) -> np.ndarray:
        """Each coordinate's variance over the one at the uncorrected RMS noise,
        given each output's number of observations; ``nan`` when it is not
        determined."""
        some = self.output_dof > 0.0
        weights = np.zeros(len(self.output_dof))
        weights[some] = np.asarray(n_observed, dtype=float)[some] / self.output_dof[some]
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.variances()[1] / self.variances(weights)[1]

    def degrees_of_freedom(self) -> np.ndarray:
        """Per coordinate, the degrees of freedom of its standard deviation:
        infinite when only priors determine it, ``nan`` when it is fixed or not
        determined."""
        cov, var = self.variances()
        shares = np.einsum("ia,jab,ib->ij", cov, self.information, cov)
        some = self.output_dof > 0.0
        spread = np.sum(shares[:, some] ** 2 / self.output_dof[some], axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            nu = np.where(spread > 0.0, var**2 / spread, np.inf)
        return np.where(self.fixed | ~np.isfinite(var), np.nan, nu)

    def spread_factors(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """For ``n`` draws of the noise levels, each coordinate's standard
        deviation over the reported one, shape ``(n, d)``.

        An output's variance given the data is its estimate times ``nu /
        chi2_nu``. A normal draw times these factors is a Student-t draw with
        one output, and mixes the outputs' noise levels with several.
        """
        some = self.output_dof > 0.0
        weights = np.zeros((n, len(self.output_dof)))
        nu = self.output_dof[some]
        weights[:, some] = rng.chisquare(nu, size=(n, int(some.sum()))) / nu
        _cov, at = self.variances()
        out = np.ones((n, len(at)))
        use = np.isfinite(at) & (at > 0.0)
        for k in range(n):
            _cov, var = self.variances(weights[k])
            out[k, use] = np.sqrt(var[use] / at[use])
        return np.where(np.isfinite(out), out, 1.0)


#: Half the 95 % point of the chi-square distribution with one degree of freedom:
#: the rise of a profile likelihood that bounds a 95 % interval when the noise
#: level is known.
PROFILE_RISE_95 = 1.92


def interval_quantile(level: float, dof) -> np.ndarray:
    """The two-sided quantile of an interval: Student's t at ``dof`` degrees of
    freedom, the normal one where that is infinite, ``nan`` where it is ``nan``."""
    return np.asarray(student_t.ppf(0.5 * (1.0 + level), dof))


def profile_rise_95(dof: float, variance_ratio: float) -> float:
    """The rise of the concentrated likelihood's profile that bounds a 95 %
    interval.

    With one output the likelihood ratio is a function of the t statistic, so the
    threshold is exact for a linear model: ``(N / 2) log(1 + t^2 / (N - p))``.
    Written with the degrees of freedom ``nu = N - p`` and the ratio ``r = N / (N -
    p)`` of the corrected to the uncorrected variance it is ``(nu r / 2) log(1 +
    t^2 / nu)``, which is used with several outputs too, at the profiled quantity's
    own ``nu`` and ``r``. It tends to 1.92 as the data grow.

    Parameters
    ----------
    dof : float
        Degrees of freedom of the profiled quantity.
    variance_ratio : float
        Its corrected variance over the uncorrected one.
    """
    if np.isinf(dof):
        return PROFILE_RISE_95 * variance_ratio
    t = float(interval_quantile(0.95, dof))
    return 0.5 * dof * variance_ratio * float(np.log1p(t**2 / dof))


def has_any_prior(problem: _CalibrationProblem) -> bool:
    """Whether a prior acts on a fitted rate or initial pool."""
    return bool(problem.has_priors or (problem.m_ic and problem.ic_prior_log_std))


def residual_outputs(problem: _CalibrationProblem, n_rows: int) -> np.ndarray:
    """The output each entry of the stacked residual vector observes, ``-1`` for
    the priors' entries, shape ``(n_rows,)``."""
    outputs = np.arange(problem.n_observed)
    data = np.concatenate([np.tile(outputs, ds[0].shape[0]) for ds in problem.dataset_static])
    return np.concatenate([data, np.full(n_rows - data.size, -1)])


def _corrected(n_observed, shares, information, prior, fixed) -> NoiseInformation:
    """The record with each output's information taken from its RMS noise to its
    corrected one, ``(N_j - p_j) / N_j`` of it."""
    dof = np.asarray(n_observed, dtype=float) - shares
    dof = np.where(dof > _NO_DOF, dof, 0.0)
    scale = dof / n_observed
    return NoiseInformation(dof, information * scale[:, None, None], prior, fixed)


def one_output(n_observed: float, H: np.ndarray, fixed_all, n_reported: int) -> NoiseInformation:
    """The correction with one output and no prior, where the whole Hessian is
    that output's information and its share is the number of fitted quantities.

    Parameters
    ----------
    n_observed : float
        Observations of the output.
    H : np.ndarray, shape (n_reported, n_reported)
        The Hessian over the reported coordinates.
    fixed_all : np.ndarray of bool
        Which of all fitted coordinates (rates, then pools) are on a bound.
    n_reported : int
        How many of them ``H`` covers. The rest, pools held at their fitted
        values, are not in ``H`` but were fitted to the same data, so they still
        use up degrees of freedom.
    """
    fixed = np.asarray(fixed_all[:n_reported], dtype=bool)
    used = float(np.sum(~np.asarray(fixed_all, dtype=bool)))
    if not fixed.all():
        _s, w, _V = _scaled_eigh(H[np.ix_(~fixed, ~fixed)])
        used -= float(np.sum(_null_directions(w)))  # a combination the data do not see
    return _corrected(np.array([n_observed]), np.array([used]), H[None], np.zeros_like(H), fixed)


def several_outputs(
    n_observed, J: np.ndarray, rows: np.ndarray, sigma_hat, fixed_all, n_reported: int
) -> tuple[NoiseInformation, NoiseInformation]:
    """The correction from the residual Jacobian, with several outputs or priors.

    Parameters
    ----------
    n_observed : array-like, shape (n_outputs,)
        Observations of each output.
    J : np.ndarray, shape (n_rows, n_coordinates)
        The Jacobian of the stacked residuals over all fitted coordinates
        (rates, then pools), the data residuals not yet divided by the noise.
    rows : np.ndarray, shape (n_rows,)
        :func:`residual_outputs`.
    sigma_hat : array-like, shape (n_outputs,)
        The RMS residual of each output.
    fixed_all : np.ndarray of bool
        Which coordinates are on a bound.
    n_reported : int
        How many leading coordinates are reported.

    Returns
    -------
    corrected, uncorrected : NoiseInformation
        The reported coordinates' information at the corrected noise levels, and
        at the RMS ones.
    """
    n_observed = np.asarray(n_observed, dtype=float)
    sigma = np.maximum(np.asarray(sigma_hat, dtype=float), np.finfo(float).tiny ** 0.25)
    F = np.stack([J[rows == j].T @ J[rows == j] / s**2 for j, s in enumerate(sigma)])
    P = J[rows < 0].T @ J[rows < 0]
    free = ~np.asarray(fixed_all, dtype=bool)
    shares = np.zeros(len(sigma))
    if free.any():
        on = np.ix_(free, free)
        cov, _std, _w = _null_inverse((F.sum(axis=0) + P)[on])
        shares = np.array([np.sum(cov * Fj[on]) for Fj in F])
    r = slice(n_reported)
    fixed = ~free[r]
    reported = F[:, r, r], P[r, r]
    before = NoiseInformation(n_observed, *reported, fixed)
    return _corrected(n_observed, shares, *reported, fixed), before


def profiled_dof(rms: NoiseInformation, i: int) -> tuple[float, float]:
    """``(dof, variance_ratio)`` of the quantity that a profile varies, for
    :func:`profile_rise_95`.

    A profile moves the quantity, so it is free here even where the fit ended with it
    on a bound. Directions the data do not see use up no degrees of freedom. A quantity
    that the data see only in combination with others has no standard deviation, but a
    bound on those can still give it an interval, so they are held here.

    Parameters
    ----------
    rms : NoiseInformation
        Every fitted coordinate's information at the RMS noise levels (the second value
        of :func:`several_outputs`).
    i : int
        The profiled quantity's coordinate.

    Returns
    -------
    dof, variance_ratio : float
        Not positive or ``nan`` when the noise of an output that determines the
        quantity cannot be estimated. For a quantity on a bound, or one that the data do
        not see at all, both are those of all observations together.
    """
    n, F = rms.output_dof, rms.information
    held = rms.fixed.copy()
    held[i] = False
    cov, var = replace(rms, fixed=held).variances()
    shares = np.einsum("ab,jab->j", cov, F)
    if np.isinf(var[i]):
        held |= np.isinf(var)
        held[i] = False
        var = replace(rms, fixed=held).variances()[1]
    if rms.fixed[i] or np.isinf(var[i]):
        dof = float(n.sum() - shares.sum())
        return dof, float(n.sum()) / dof if dof > _NO_DOF else np.nan
    own = _corrected(n, shares, F, rms.prior, held)
    return float(own.degrees_of_freedom()[i]), float(own.variance_ratio(n)[i])
