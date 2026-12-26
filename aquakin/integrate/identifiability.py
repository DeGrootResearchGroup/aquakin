"""Practical-identifiability report from a Fisher information matrix.

A Fisher information ``F`` (from :func:`aquakin.fisher_information` or a
calibration's Gauss-Newton Laplace Hessian) says which parameter combinations a
design can determine. This module turns it into the quantities an
identifiability study reports:

- **Eigen-directions** of the information scaled to unit diagonal,
  ``F~ = V diag(w) V^T`` with ``F~_ij = F_ij / sqrt(F_ii F_jj)``. The scaling
  makes the eigenvalues independent of the parameters' units: in ``F`` itself
  two independent, well-determined parameters whose standard deviations differ
  by ``1e5`` give eigenvalues ``1e10`` apart. A direction with a small relative
  eigenvalue is a parameter combination the data barely constrain; its
  loadings name the parameters involved (equal and opposite loadings on
  ``log k`` and ``log [X]0`` mean only ``k [X]0`` is seen). Whether a quantity
  is involved in an exactly null direction is read with the direction mapped
  back to the coordinates of ``F``: on the unit-diagonal axes a weakly
  informed parameter's axis is stretched, so a combination that moves it by 1
  and another by 0.005 would load on both equally.
- **Correlations** of the Cramer-Rao covariance ``F^{-1}``.
- **Collinearity index** of a parameter subset ``K``: with ``F~`` the
  information normalized to unit diagonal (``F~_ij = F_ij / sqrt(F_ii F_jj)``,
  the Gram matrix of the unit-length sensitivity columns),
  ``gamma_K = 1 / sqrt(min eig(F~_KK))``. It is 1 for orthogonal sensitivities
  and infinite when the columns of ``K`` are linearly dependent, so it measures
  how far changes in one parameter of ``K`` can be compensated by the others,
  independently of how sensitive the output is to each.
- **Relative standard errors** ``sd_j / |p_j|`` in physical units. By default
  (``bound="conditional"``) they leave out every direction whose unit-diagonal
  eigenvalue is at or below 1e-10 of the largest, so they hold for those
  combinations known. ``bound="full"`` gives the full Cramer-Rao bound instead,
  inverted from the noise-scaled Jacobian, which leaves out only directions the
  Jacobian is numerically rank-deficient in.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

from aquakin.integrate._linalg import (
    _NULL_LOADING_TOL,
    _NULL_RTOL,
    _coordinate_sizes,
    _null_directions,
    _null_inverse,
    _null_loadings,
    _scaled_eigh,
    _unit_diagonal_scale,
)
from aquakin.integrate._transforms import dphysical_dunconstrained, untransformed_values
from aquakin.integrate.calibration.result import CalibrationResult, warn_unscaled_posterior
from aquakin.integrate.fisher import FisherInformation

# Loadings below this fraction of a direction's largest are ignored when fixing
# the eigenvector's sign convention.
_LOADING_TOL = 1e-6
# Largest parameter count for the exhaustive subset search without a size cap.
_MAX_EXHAUSTIVE = 20


@dataclass(frozen=True)
class EigenDirection:
    """One eigen-direction of the Fisher information.

    Attributes
    ----------
    eigenvalue : float
        Eigenvalue of the unit-diagonal information along the direction
        (dimensionless; 1 for every direction when the sensitivities are
        orthogonal).
    relative_eigenvalue : float
        ``eigenvalue`` divided by the largest eigenvalue.
    identifiable : bool
        ``relative_eigenvalue > eig_keep``. A direction flagged here is weakly
        identified; the Laplace posterior in :func:`aquakin.calibrate` still
        carries its (large) variance.
    loadings : dict[str, float]
        Components of the unit-diagonal matrix's eigenvector by name, largest
        magnitude first. Whether a quantity counts as involved in an exactly
        null direction (an infinite ``std``) is decided in the matrix's own
        coordinates instead (see ``null_loading_tol``). The sign is
        fixed so the first name (in ``names`` order) with a non-negligible
        loading is positive, which stays deterministic when loadings tie in
        magnitude (as they do for an exact product such as ``k [X]0``).
    """

    eigenvalue: float
    relative_eigenvalue: float
    identifiable: bool
    loadings: dict[str, float]


@dataclass
class IdentifiabilityResult:
    """Result of :func:`identifiability`.

    Attributes
    ----------
    names : list[str]
        Row / column names of ``matrix``.
    matrix : np.ndarray
        The Fisher information analyzed, ``(n, n)``.
    eigenvalues : np.ndarray
        Eigenvalues of ``matrix`` scaled to unit diagonal, ascending.
    eigenvectors : np.ndarray
        Matching unit eigenvectors of the scaled matrix as columns, ``(n, n)``.
    directions : list[EigenDirection]
        The eigen-directions, least identifiable first.
    correlation : np.ndarray
        Correlation matrix of the Cramer-Rao covariance, ``(n, n)``. Each
        exactly null direction is given a variance that dwarfs the others, so an exactly non-identifiable pair shows as a
        correlation of +/-1 rather than making the matrix undefined.
    std : dict[str, float] or None
        Cramer-Rao lower bound on each standard deviation in physical units,
        infinite for a quantity involved in an exactly non-identifiable
        direction (see ``null_loading_tol``). ``None`` when no physical values
        were supplied.
    relative_std : dict[str, float] or None
        ``std`` divided by each quantity's magnitude.
    eig_keep : float
        The relative eigenvalue floor used to flag directions.
    at_bound : dict[str, str]
        Quantities that ended on an optimizer bound in the calibration analyzed
        (``CalibrationResult.at_bound``), mapped to ``"lower"`` / ``"upper"``.
        Their ``std`` / ``relative_std`` are ``nan`` and the others' are
        conditional on them staying on the bound, as for ``params_named_std``.
        Empty for a :class:`~aquakin.FisherInformation` or a bare matrix unless
        ``at_bound`` is passed.
    bound : str
        ``"conditional"`` or ``"full"``: how ``std`` and ``correlation`` were
        formed (see :func:`identifiability`).
    condition_number : float or None
        With ``bound="full"``, the condition number of the noise-scaled
        Jacobian scaled to unit columns, over its non-null directions. Near
        ``1 / eps`` (about 4.5e15) the bound is limited by round-off as well as
        by the accuracy of the sensitivities. ``None`` with
        ``bound="conditional"``.
    """

    names: list[str]
    matrix: np.ndarray
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    directions: list[EigenDirection]
    correlation: np.ndarray
    std: dict[str, float] | None
    relative_std: dict[str, float] | None
    eig_keep: float
    at_bound: dict[str, str] = field(default_factory=dict)
    bound: str = "conditional"
    condition_number: float | None = None

    @property
    def unidentifiable(self) -> list[EigenDirection]:
        """The directions flagged as not identifiable (``identifiable=False``)."""
        return [d for d in self.directions if not d.identifiable]

    def _normalised(self) -> np.ndarray:
        scale = _unit_diagonal_scale(self.matrix)
        return self.matrix * np.outer(scale, scale)

    def collinearity_index(self, subset: list[str]) -> float:
        """Collinearity index ``1 / sqrt(min eig(F~_KK))`` of a subset of names.

        Infinite when the subset's sensitivities are linearly dependent, or when
        it contains a quantity the data carry no information about.
        """
        idx = [self.names.index(n) for n in subset]
        if any(self.matrix[i, i] <= 0.0 for i in idx):
            return float("inf")
        lam = float(np.linalg.eigvalsh(self._normalised()[np.ix_(idx, idx)])[0])
        return float("inf") if lam <= 0.0 else float(lam**-0.5)

    def collinearity_table(
        self, max_size: int | None = None
    ) -> list[tuple[tuple[str, ...], float]]:
        """Collinearity index of every subset of two or more names.

        Parameters
        ----------
        max_size : int, optional
            Largest subset size to include. ``None`` means all sizes, which is
            allowed for up to 20 names (the table has ``2^n`` entries).

        Returns
        -------
        list of (tuple of str, float)
            ``(subset, index)`` pairs, ordered by size then by name order.
        """
        n = len(self.names)
        if max_size is None:
            if n > _MAX_EXHAUSTIVE:
                raise ValueError(
                    f"{n} quantities give 2^{n} subsets; pass max_size to cap the subset size."
                )
            max_size = n
        F = self._normalised()
        info = np.diag(self.matrix) > 0.0
        table = []
        for size in range(2, min(max_size, n) + 1):
            for idx in combinations(range(n), size):
                if not info[list(idx)].all():
                    gamma = float("inf")
                else:
                    lam = float(np.linalg.eigvalsh(F[np.ix_(idx, idx)])[0])
                    gamma = float("inf") if lam <= 0.0 else float(lam**-0.5)
                table.append((tuple(self.names[i] for i in idx), gamma))
        return table

    def identifiable_subsets(
        self, threshold: float = 15.0, max_size: int | None = None
    ) -> list[tuple[tuple[str, ...], float]]:
        """Subsets whose collinearity index is below ``threshold``.

        Single quantities with nonzero information are included (index 1).
        Ordered largest first, then by increasing index, so the first entry is
        the largest identifiable subset.

        Parameters
        ----------
        threshold : float
            Collinearity index above which a subset is treated as not
            identifiable. Default 15.
        max_size : int, optional
            As for :meth:`collinearity_table`.
        """
        singles = [((n,), 1.0) for i, n in enumerate(self.names) if self.matrix[i, i] > 0.0]
        found = singles + [
            (s, g) for s, g in self.collinearity_table(max_size=max_size) if g < threshold
        ]
        return sorted(found, key=lambda sg: (-len(sg[0]), sg[1]))

    def largest_identifiable_subset(
        self, threshold: float = 15.0, max_size: int | None = None
    ) -> tuple[str, ...]:
        """The largest subset with collinearity index below ``threshold`` (the
        one with the smallest index among equal sizes); empty if none."""
        found = self.identifiable_subsets(threshold=threshold, max_size=max_size)
        return found[0][0] if found else ()


def _source_fields(source, names, values, transforms):
    """``(F, names, values, transforms, at_bound)`` from a FisherInformation, a
    CalibrationResult, or a bare matrix."""
    if isinstance(source, FisherInformation):
        return source.matrix, source.names, source.values, source.transforms, {}
    if isinstance(source, CalibrationResult):
        warn_unscaled_posterior(source, "identifiability")
        at_bound = dict(getattr(source, "at_bound", None) or {})
        if source.joint_hessian is not None:
            F, nm = source.joint_hessian, source.joint_names
            assert nm is not None, "a fit with a joint Hessian names its rows"
            vals = dict(source.params_named)
            for k, pools in enumerate(source.ic_named or []):
                vals.update({f"ic[{k}].{s}": v for s, v in pools.items()})
                # A fixed-total split is fitted as pool ratios "ic[k].<c_j>:<c_0>".
                vals.update({f"ic[{k}].{a}:{b}": pools[a] / pools[b] for a in pools for b in pools})
            tr = list(source.transforms) + ["positive_log"] * (len(nm) - len(source.transforms))
            return F, nm, vals, tr, {n: sd for n, sd in at_bound.items() if n in nm}
        if source.hessian_unconstrained is None:
            raise ValueError("The CalibrationResult has no Hessian; calibrate with laplace=True.")
        nm = source.parameter_names
        return (
            source.hessian_unconstrained,
            nm,
            source.params_named,
            source.transforms,
            {n: sd for n, sd in at_bound.items() if n in nm},
        )
    if names is None:
        raise ValueError("Pass names= when analyzing a bare matrix.")
    return source, names, values, transforms, {}


def identifiability(
    source,
    *,
    names: list[str] | None = None,
    values: dict[str, float] | None = None,
    transforms: list[str] | None = None,
    eig_keep: float = 1e-2,
    null_loading_tol: float = _NULL_LOADING_TOL,
    at_bound: dict[str, str] | None = None,
    bound: str = "conditional",
) -> IdentifiabilityResult:
    """Practical-identifiability report from a Fisher information matrix.

    Parameters
    ----------
    source : FisherInformation, CalibrationResult or array_like
        The information to analyze: the output of
        :func:`aquakin.fisher_information`; a :class:`CalibrationResult`
        calibrated with ``laplace=`` (its joint Hessian when
        ``LaplaceConfig(include_ic=True)`` was used, otherwise the rate Hessian;
        use ``loss="nll"`` and ``method="gauss_newton"`` for the Fisher
        information); or a bare ``(n, n)`` matrix with ``names``.
    names : list of str, optional
        Row / column names, required for a bare matrix.
    values : dict, optional
        Physical values by name, for a bare matrix; enables ``std`` /
        ``relative_std``.
    transforms : list of str, optional
        Each row's transform for a bare matrix (default ``"none"``), mapping the
        matrix coordinates to physical values.
    eig_keep : float
        Relative eigenvalue floor (of the information scaled to unit diagonal)
        below which a direction is flagged as not
        identifiable. Flagging does not change ``std``, which is the full
        Cramer-Rao bound (infinite only on an exactly null direction), the same
        as ``params_named_std`` from :func:`aquakin.calibrate`.
    null_loading_tol : float
        Smallest loading on an exactly non-identifiable direction (eigenvalue
        of the unit-diagonal information at or below 1e-10 of the largest,
        the direction mapped back to the matrix's coordinates) that counts as
        involvement. An untransformed quantity's loading is taken relative to its
        value, and a direction that moves one is also read on the unit-diagonal
        axes, so that the answer does not depend on its unit (a bare matrix without ``values`` is read as it
        is). Such a
        direction's eigenvector is only determined to about the accuracy of the
        sensitivities, so a quantity the design does determine can show a tiny
        spurious loading on it. Quantities with larger loadings get an infinite
        standard deviation; the others keep the finite one from the remaining
        directions. The default 1e-2 ignores loadings carrying less than 0.01 %
        of the direction's weight.
    at_bound : dict, optional
        Names that ended on an optimizer bound, mapped to ``"lower"`` /
        ``"upper"``. Taken from ``CalibrationResult.at_bound`` when ``source``
        is a calibration result (and added to it when given too). These get a
        ``nan`` std and are held fixed when the others' std is formed, so
        ``std`` agrees with ``params_named_std``. The eigen-directions,
        correlations and collinearity indices still use the whole matrix.
    bound : {"conditional", "full"}
        How the standard deviations and correlations are formed.
        ``"conditional"`` (the default, and the convention of
        :func:`aquakin.calibrate`'s Laplace covariance) leaves out each
        direction of the unit-diagonal information whose eigenvalue is at or
        below 1e-10 of the largest: the others' standard deviations then hold
        with those combinations known, even when they are identifiable but
        weak, and they change when the other parameters are re-expressed.
        ``"full"`` gives the full Cramer-Rao bound, the inverse over every
        direction, which no invertible re-expression of the other coordinates
        changes. It is inverted from the noise-scaled Jacobian (scaled to unit
        columns) rather than from the information, whose condition number is
        the Jacobian's squared, so ``source`` must be a
        :class:`~aquakin.FisherInformation`. Only a direction in which the
        Jacobian is numerically rank-deficient (singular value at or below
        ``n * eps`` of the largest, the round-off level of its SVD, for ``n``
        quantities) is left out, with
        ``null_loading_tol`` deciding which quantities it makes infinite.
        ``condition_number`` reports how close the bound is to round-off; its
        accuracy is otherwise that of the sensitivities, which a solve at a
        tighter tolerance checks. The eigen-directions, ``eig_keep`` flags and
        collinearity indices are the same in both.

    Returns
    -------
    IdentifiabilityResult

    Examples
    --------
    >>> fim = aquakin.fisher_information(reactor, design, free_params,
    ...                                  free_ic=aquakin.FreeICConfig(["X"]))
    >>> rep = aquakin.identifiability(fim)
    >>> rep.unidentifiable[0].loadings     # e.g. {"r1.k": 0.71, "ic[0].X": -0.71}
    >>> rep.largest_identifiable_subset()
    """
    if bound not in ("conditional", "full"):
        raise ValueError(f"bound must be 'conditional' or 'full'; got {bound!r}.")
    if bound == "full" and not isinstance(source, FisherInformation):
        raise ValueError(
            "bound='full' inverts the noise-scaled Jacobian, which a FisherInformation "
            "carries (from fisher_information, fisher_information_from_fn or "
            "plant_fisher_information); a CalibrationResult or a bare matrix holds only "
            "the information matrix."
        )
    F, nm, vals, tr, src_at_bound = _source_fields(source, names, values, transforms)
    F = np.asarray(F, dtype=float)
    nm = list(nm)
    at_bound = {**src_at_bound, **dict(at_bound or {})}
    for n in at_bound:
        if n not in nm:
            raise ValueError(f"at_bound name {n!r} is not one of {nm}.")
    if F.ndim != 2 or F.shape[0] != F.shape[1] or F.shape[0] != len(nm):
        raise ValueError(f"matrix shape {F.shape} does not match {len(nm)} names.")
    if not (0.0 < null_loading_tol < 1.0):
        raise ValueError(f"null_loading_tol must be in (0, 1); got {null_loading_tol}.")
    if not (0.0 <= eig_keep < 1.0):
        raise ValueError(f"eig_keep must be in [0, 1); got {eig_keep}.")
    F = 0.5 * (F + F.T)
    # A non-finite matrix is treated as zeros, which have no positive
    # eigenvalue, so it takes the error below.
    finite = np.where(np.all(np.isfinite(F)), F, 0.0)
    scale, w, V = _scaled_eigh(finite)
    w_max = float(w[-1])
    if w_max <= 0.0:
        raise ValueError("The information matrix has no positive eigenvalue.")

    directions = []
    for k in range(len(w)):
        a = np.abs(V[:, k])
        lead = int(np.argmax(a > _LOADING_TOL * a.max()))
        v = V[:, k] * np.sign(V[lead, k])
        order = np.argsort(-np.abs(v))
        directions.append(
            EigenDirection(
                eigenvalue=float(w[k]),
                relative_eigenvalue=float(w[k] / w_max),
                identifiable=bool(w[k] > eig_keep * w_max),
                loadings={nm[i]: float(v[i]) for i in order},
            )
        )

    untransformed = None
    if vals is not None:
        tr = list(tr) if tr is not None else ["none"] * len(nm)
        untransformed = untransformed_values([vals[n] for n in nm], tr)

    condition_number = None
    if bound == "full":
        J = _reduced_jacobian(np.asarray(source.jacobian, dtype=float))
        cov, _sd, null, condition_number = _jacobian_inverse(J, null_loading_tol, untransformed)
    else:
        cov, _sd, _w = _null_inverse(finite, loading_tol=null_loading_tol, values=untransformed)
        Vn = V[:, _null_directions(w)]
        size = _coordinate_sizes(untransformed, scale)
        null = scale, Vn, _null_loadings(scale / size, Vn, null_loading_tol, untransformed)[1]
    correlation = _correlation(cov, *null)

    std = relative_std = None
    if vals is not None:
        assert tr is not None, "set above, with untransformed"
        fixed = np.asarray([n in at_bound for n in nm], dtype=bool)
        if bound == "full":
            sd = _jacobian_std_holding_fixed(J, fixed, null_loading_tol, untransformed)
        else:
            sd = _std_holding_fixed(F, fixed, null_loading_tol, untransformed)
        dphys = np.asarray(
            [
                float(dphysical_dunconstrained(vals[n], t, xp=np))
                for n, t in zip(nm, tr, strict=True)
            ]
        )
        sd_phys = sd * np.abs(dphys)
        std = {n: float(s) for n, s in zip(nm, sd_phys, strict=True)}
        relative_std = {n: float(s / abs(vals[n])) for n, s in zip(nm, sd_phys, strict=True)}

    return IdentifiabilityResult(
        names=nm,
        matrix=F,
        eigenvalues=w,
        eigenvectors=V,
        directions=directions,
        correlation=correlation,
        std=std,
        relative_std=relative_std,
        eig_keep=eig_keep,
        at_bound=at_bound,
        bound=bound,
        condition_number=condition_number,
    )


def _correlation(cov, scale, V, involved) -> np.ndarray:
    """Correlation of ``cov`` (the inverse over the non-null directions) with a
    variance along each null direction that dwarfs every other, so an exactly
    non-identifiable pair reads as +/-1.

    It is formed on the unit-diagonal axes, where ``V`` holds the directions
    (columns) and no quantity's unit or size enters: a correlation is the same
    on any. The loadings of quantities not ``involved`` in a direction
    (:func:`~aquakin.integrate._linalg._null_loadings`) are cleared first, so
    such a quantity is not correlated with the pair."""
    s = np.where(scale > 0.0, scale, 1.0)
    cov = cov / np.outer(s, s)
    V_null = np.where(involved, V, 0.0)
    big = max(float(np.max(np.diag(cov))), np.finfo(float).tiny) / _NULL_RTOL
    cov_reg = cov + big * (V_null @ V_null.T)
    sd_reg = np.sqrt(np.diag(cov_reg))
    return cov_reg / np.outer(sd_reg, sd_reg)


def _reduced_jacobian(J) -> np.ndarray:
    """``J``, or for a tall ``J`` the triangular factor ``R`` of ``J = Q R``.

    ``R`` has the column norms, singular values and right singular vectors of
    ``J``, and so has each of its column subsets, so the full bound is the same
    from either; with ``R`` every decomposition is ``n x n`` instead of having
    a row per observation. QR is backward stable, so ``R`` is as well
    conditioned as ``J`` (unlike ``J.T @ J``).
    """
    m, n = J.shape
    return np.linalg.qr(J, mode="r") if m > n else J


def _jacobian_inverse(J, loading_tol, values=None):
    """Full Cramer-Rao covariance from a noise-scaled Jacobian ``J``.

    ``J`` is scaled to unit columns (which no unit of a parameter changes) and
    decomposed by SVD, so the inverse is accurate up to that matrix's
    condition number, the square root of the information's. A direction is
    null only where the scaled Jacobian is numerically rank-deficient, its
    singular value at or below ``n * eps`` of the largest, the round-off level
    of the SVD itself (``numpy.linalg.matrix_rank``'s ``max(m, n) * eps``
    would grow with the number of observations and drop directions that are
    resolved); a quantity loading on one, in the
    parameters' coordinates, by more than ``loading_tol`` gets an infinite std,
    and the covariance is the inverse on the complement of the null
    directions, as in :func:`~aquakin.integrate._linalg._null_inverse`, which
    says what ``values`` are.

    Returns
    -------
    cov : np.ndarray, shape (n, n)
    std : np.ndarray, shape (n,)
        ``sqrt(diag(cov))``, ``inf`` for a quantity involved in a null direction.
    null : tuple of np.ndarray
        The scale of the unit-diagonal axes ``(n,)``, the null directions on them
        ``(n, k)`` and which quantities are involved in each ``(n, k)``.
    condition_number : float
        Of the unit-column Jacobian over its non-null directions (``inf`` when
        it carries no information).
    """
    n = J.shape[1]
    c = np.linalg.norm(J, axis=0)
    s = np.where(c > 0.0, 1.0 / np.where(c > 0.0, c, 1.0), 0.0)
    _, sv, Vt = np.linalg.svd(J * s, full_matrices=True)
    sig = np.zeros(n)
    sig[: len(sv)] = sv[:n]
    null = sig <= n * np.finfo(float).eps * sig[0]
    size = _coordinate_sizes(values if null.any() else None, s)
    J = J * size
    Vn = Vt.T[:, null]
    U, loads = _null_loadings(s / size, Vn, loading_tol, values)
    if null.all():
        return np.zeros((n, n)), np.full(n, np.inf), (s, Vn, loads), float("inf")
    involved = loads.any(axis=1)
    Q = np.eye(n)
    if null.any():
        left, su, _ = np.linalg.svd(U, full_matrices=True)
        Q = left[:, int(np.sum(su > 1e-12 * su[0])) :]
    B = J @ Q
    b = 1.0 / np.linalg.norm(B, axis=0)
    _, sb, Wt = np.linalg.svd(B * b, full_matrices=False)
    Qb = Q * b
    cov = (Qb @ (Wt.T / sb**2)) @ (Qb @ Wt.T).T * np.outer(size, size)
    std = np.where(involved, np.inf, np.sqrt(np.diag(cov)))
    return cov, std, (s, Vn, loads), float(sb[0] / sb[-1])


def _jacobian_std_holding_fixed(J, fixed, null_loading_tol, values) -> np.ndarray:
    """Full Cramer-Rao std from the Jacobian with the ``fixed`` quantities held
    at their values (their columns dropped), and ``nan`` for the fixed ones."""
    sd = np.full(J.shape[1], np.nan)
    keep = ~fixed
    if keep.any():
        sd[keep] = _jacobian_inverse(J[:, keep], null_loading_tol, values[keep])[1]
    return sd


def _std_holding_fixed(F, fixed, null_loading_tol, values) -> np.ndarray:
    """Cramer-Rao std with the ``fixed`` quantities held at their values: the
    full-inverse std of the information over the others (infinite on an
    exactly null direction of that block), and ``nan`` for the fixed ones.
    With nothing fixed it is the plain Cramer-Rao std."""
    sd = np.full(F.shape[0], np.nan)
    keep = ~fixed
    if not keep.any():
        return sd
    _cov, sd_keep, w = _null_inverse(
        F[np.ix_(keep, keep)], loading_tol=null_loading_tol, values=values[keep]
    )
    sd[keep] = sd_keep if w[-1] > 0.0 else np.inf
    return sd
