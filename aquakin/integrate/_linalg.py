"""Numerical conventions shared by the eigen-analyses of an information matrix.

The Laplace covariance of a calibration and the identifiability report both
decide which eigen-directions of a Hessian / Fisher matrix are exactly null and
which parameters load on them, and ``FisherInformation.covariance`` and the
design criteria decide whether a Fisher matrix is singular; they must agree, so
the thresholds and the one scaled eigen-decomposition they are applied to live
here.
"""

import numpy as np

# Eigenvalues at or below this fraction of the largest are treated as exactly
# zero (a structurally non-identifiable direction), so the parameters loading on
# them get an infinite standard error rather than a round-off-sized finite one.
_NULL_RTOL = 1e-10
# Default smallest loading on a null direction that counts as involvement (see
# ``identifiability``'s ``null_loading_tol``); calibrate's Laplace covariance
# uses the same value.
_NULL_LOADING_TOL = 1e-2


def _unit_diagonal_scale(F, xp=np):
    """``s = 1 / sqrt(diag(F))``, with 0 where the diagonal is not positive.

    ``diag(s) F diag(s)`` has a unit diagonal (the Gram matrix of the
    unit-length sensitivity columns). A quantity with no information (a zero,
    negative or ``NaN`` diagonal entry) gets ``s = 0``, so its row and column
    of the scaled matrix are zero and it falls on an exactly null direction.

    Parameters
    ----------
    F : array-like, shape (n, n)
        The information (or Hessian).
    xp : module
        ``numpy`` or ``jax.numpy``.

    Returns
    -------
    array, shape (n,)
    """
    d = xp.diagonal(F)
    pos = d > 0.0
    return xp.where(pos, 1.0 / xp.sqrt(xp.where(pos, d, 1.0)), 0.0)


def _scaled_eigh(F, xp=np):
    """Eigen-decomposition of an information matrix scaled to unit diagonal.

    A parameter's unit sets the size of its row and column of ``F``, so the
    eigenvalues of ``F`` itself compare quantities of different units: two
    independent parameters whose standard deviations differ by more than
    ``1e5`` give eigenvalues ``1e10`` apart. The scaled matrix
    ``F~ = diag(s) F diag(s)`` (:func:`_unit_diagonal_scale`) is unchanged by
    rescaling any parameter, so a direction that is null in ``F~`` is a
    combination the data cannot determine whatever the units. Every null test
    on an information matrix goes through here: the Laplace covariance, the
    Fisher covariance, the design criteria and the identifiability report.

    Parameters
    ----------
    F : array-like, shape (n, n)
        The information (or Hessian); it is symmetrized first.
    xp : module
        ``numpy`` or ``jax.numpy``.

    Returns
    -------
    s : array, shape (n,)
        The diagonal scale; ``F = diag(1/s) F~ diag(1/s)`` where ``s > 0``.
    w : array, shape (n,)
        Eigenvalues of ``F~``, ascending.
    V : array, shape (n, n)
        Matching unit eigenvectors of ``F~`` as columns.
    """
    F = 0.5 * (F + F.T)
    s = _unit_diagonal_scale(F, xp)
    w, V = xp.linalg.eigh(F * s[:, None] * s[None, :])
    return s, w, V


def _null_directions(w, rtol: float = _NULL_RTOL):
    """Which eigenvalues of a :func:`_scaled_eigh` decomposition are exactly
    null: at or below ``rtol`` times the largest (a negative one included)."""
    return w <= rtol * w[-1]


def _directions_in_parameter_coordinates(s, V):
    """Eigenvectors of the unit-diagonal matrix mapped back to the matrix's own
    coordinates and normalized: ``v = diag(s) v~ / |diag(s) v~|``.

    A null vector ``v~`` of ``F~`` gives the null vector ``diag(s) v~`` of
    ``F``, the parameter combination the data cannot see, in the coordinates
    the parameters are fitted in (in log coordinates equal and opposite
    loadings on ``k`` and ``[X]0`` mean only ``k [X]0`` is seen). Loadings are
    read there: on the unit-diagonal axes a weakly informed parameter's axis is
    stretched by its small information, so a combination that moves it by 1
    and another parameter by 0.005 would read as equal loadings. A quantity
    with no information (``s = 0``) keeps its own axis.

    Parameters
    ----------
    s : np.ndarray, shape (n,)
        :func:`_unit_diagonal_scale` of the matrix.
    V : np.ndarray, shape (n, m)
        Eigenvectors of the unit-diagonal matrix as columns.

    Returns
    -------
    np.ndarray, shape (n, m)
    """
    U = V * np.where(s > 0.0, s, 1.0)[:, None]
    return U / np.linalg.norm(U, axis=0)


def _coordinate_sizes(values, s) -> np.ndarray:
    """The size of each fitted coordinate, to compare them as pure numbers: 1
    for a transformed one (``NaN`` in ``values``), which is one already, and
    ``|value|`` for an untransformed one. A value of exactly 0 has no size; the
    coordinate's own standard deviation with the others known, ``s``, stands in.
    Without ``values`` the coordinates are compared as they are: 1 for each."""
    if values is None:
        return np.ones(len(s))
    v = np.abs(np.asarray(values, dtype=float))
    sizes = np.where(np.isnan(v), 1.0, np.where(v > 0.0, v, s))
    return np.where(sizes > 0.0, sizes, 1.0)


def _null_loadings(s, V, loading_tol: float, values=None):
    """The null directions and which quantities are involved in each.

    A loading compares how far a direction moves one quantity with how far it
    moves another, so it means something only between pure numbers. With
    ``values`` (:func:`_null_inverse`) the coordinates are the fitted ones over
    their sizes, and a quantity counts as involved in two cases:

    - it loads on the direction there. Seen only as ``k X``, a ``k`` of 1e-3 and
      an ``X`` of 100 move by the same fraction;
    - it loads on the direction on the unit-diagonal axes, where a loading is its
      share of what the data see, and so does an untransformed quantity. Seen
      only as ``k1 + k2``, a ``k2`` of 1 moves by 1e-4 of itself while a ``k1`` of
      1e-4 doubles, yet nothing keeps ``k1`` near 1e-4. Where every quantity
      that moves is fitted in log coordinates only the first case counts: such
      a ``k2`` holds unless ``k1`` changes by orders of magnitude.

    Parameters
    ----------
    s : np.ndarray, shape (n,)
        :func:`_unit_diagonal_scale` of the matrix, in the coordinates the
        directions are wanted in.
    V : np.ndarray, shape (n, m)
        Null eigenvectors of the unit-diagonal matrix, as columns.
    loading_tol : float
        Smallest loading that counts.
    values : array-like, shape (n,), optional
        See :func:`_null_inverse`.

    Returns
    -------
    U : np.ndarray, shape (n, m)
        The directions in the coordinates of ``s``.
    involved : np.ndarray of bool, shape (n, m)
        Which quantities are involved in each.
    """
    U = _directions_in_parameter_coordinates(s, V)
    involved = np.abs(U) > loading_tol
    if values is not None:
        untransformed = ~np.isnan(np.asarray(values, dtype=float))
        moves = np.abs(V) > loading_tol
        involved |= moves & (moves & untransformed[:, None]).any(axis=0)
    return U, involved


def _null_inverse(
    F: np.ndarray, ridge: float = 0.0, loading_tol: float = _NULL_LOADING_TOL, values=None
):
    """Inverse of an information matrix over its non-null directions.

    The null test is taken on the unit-diagonal matrix (:func:`_scaled_eigh`),
    so it does not depend on the parameters' units, and each null direction is
    mapped back to the parameters' own coordinates
    (:func:`_directions_in_parameter_coordinates`). A quantity loading on one
    there by more than ``loading_tol`` gets an infinite std. The covariance is
    the inverse of ``F`` (without its null components) on the complement of
    the null directions in those coordinates, so an uninvolved quantity's std
    is the one it has with the null combination held fixed. The inverse there
    is formed scaled to unit diagonal, so it is accurate however differently
    the parameters are scaled.

    Parameters
    ----------
    F : array-like, shape (n, n)
        The information (or Hessian), finite (the caller checks).
    ridge : float
        Ridge relative to each direction's own information: the inverse is of
        ``M + ridge * diag(M)``, ``M`` the information on the complement, so it
        is ``inv(F + ridge * diag(F))`` when no direction is null.
    loading_tol : float
        Smallest loading on a null direction that counts as involvement.
    values : array-like, shape (n,), optional
        The physical value of each untransformed quantity and ``NaN`` for each
        transformed one, so that involvement (:func:`_null_loadings`) and the
        complement do not depend on the untransformed ones' units. ``None``
        compares the coordinates as they are.

    Returns
    -------
    cov : np.ndarray, shape (n, n)
        The inverse over the non-null directions; ``inv(F + ridge diag(F))``
        when none is null.
    std : np.ndarray, shape (n,)
        ``sqrt(diag(cov))``, ``inf`` for each quantity involved in a null
        direction.
    w : np.ndarray, shape (n,)
        The scaled eigenvalues (``w[-1] <= 0``: no information at all, every
        direction null).
    """
    n = F.shape[0]
    s, w, V = _scaled_eigh(F)
    null = _null_directions(w)
    # Without a null direction nothing below depends on the coordinates.
    size = _coordinate_sizes(values if null.any() else None, s)
    F, s = F * np.outer(size, size), s / size
    U, loads = _null_loadings(s, V[:, null], loading_tol, values)
    involved = loads.any(axis=1)
    if null.all():
        return np.zeros((n, n)), np.full(n, np.inf), w
    # F without its null components, and an orthonormal basis Q of the
    # complement of the null directions (in the parameters' coordinates).
    inv_s = np.where(s > 0.0, 1.0 / np.where(s > 0.0, s, 1.0), 0.0)
    Vk = V[:, ~null] * inv_s[:, None]
    F_clean = (Vk * w[~null]) @ Vk.T
    Q = np.eye(n)
    if null.any():
        left, sv, _ = np.linalg.svd(U, full_matrices=True)
        Q = left[:, int(np.sum(sv > 1e-12 * sv[0])) :]
    M = Q.T @ F_clean @ Q
    m = _unit_diagonal_scale(M)
    inner = np.linalg.inv(M * np.outer(m, m) + ridge * np.eye(M.shape[0]))
    Qm = Q * m[None, :]
    cov = (Qm @ inner @ Qm.T) * np.outer(size, size)
    return cov, np.where(involved, np.inf, np.sqrt(np.diag(cov))), w
