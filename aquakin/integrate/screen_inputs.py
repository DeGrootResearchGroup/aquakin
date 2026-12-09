"""The input distribution of a derivative-based global sensitivity screen.

:class:`InputDistribution` says how the screened inputs of :func:`aquakin.dgsm`,
:meth:`Plant.steady_state_dgsm <aquakin.plant.plant.Plant.steady_state_dgsm>`
and :meth:`Plant.dynamic_dgsm <aquakin.plant.plant.Plant.dynamic_dgsm>` are
drawn, and the free functions here are the one draw and the one chain rule the
three screens share: uniform scrambled-Sobol points in the box, or Gaussian
points in each input's calibration-transform space, with the sensitivity read
in that space and the bound carrying the Gaussian Poincare constant.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from aquakin.integrate._qmc import _sobol_normal_sample, _sobol_sample
from aquakin.integrate._transforms import (
    _check,
    dphysical_dunconstrained,
    from_unconstrained,
    to_unconstrained,
)

KINDS = ("uniform", "normal")


@dataclass(frozen=True)
class InputDistribution:
    """How a DGSM screen draws its inputs from their ranges.

    Parameters
    ----------
    kind : {"uniform", "normal"}
        ``"uniform"`` (default) draws scrambled-Sobol points uniformly over the
        ranges and bounds the Sobol total index with the uniform Poincare
        constant ``(b_j - a_j)^2 / pi^2``. ``"normal"`` reads each range
        ``[a_j, b_j]`` as the ``+/-2 sigma`` band of a Gaussian prior in the
        input's calibration-transform space ``t`` (a log-normal for a positive
        rate, a logit-normal for a fraction), draws from that Gaussian, reads
        the sensitivity in that space (``dg/dz = (dg/dtheta)(dtheta/dz)``) and
        uses the Gaussian Poincare constant ``sigma_j^2 = ((t(b_j) -
        t(a_j)) / 4)^2``: the generalization of the DGSM bound to non-uniform
        inputs (Sobol & Kucherenko 2010, Sec. 8; Lamboni et al. 2013, Thm 3.1).
        It samples the prior rather than a box, so an improbable corner is
        weighted by its prior density.
    transforms : sequence of str, optional
        Required for ``"normal"``: each input's calibration transform
        (``"positive_log"``, ``"logit"`` or ``"none"``), aligned with the
        ranges, the space in which its prior is Gaussian. Ignored for
        ``"uniform"``.

    Notes
    -----
    The prior's mean is ``t`` of the input's nominal value where the screen has
    one (the plant screens' parameter vector) and the transform-space midpoint
    ``(t(a_j) + t(b_j)) / 2`` where it has none (:func:`aquakin.dgsm`, whose
    inputs are those of its ``fn``). The two agree for a range written as
    ``[t^{-1}(m_j - 2 sigma_j), t^{-1}(m_j + 2 sigma_j)]`` about the nominal.

    Raises
    ------
    ValueError
        If ``kind`` is not one of the two, ``"normal"`` is given without
        ``transforms``, or a transform is unknown.

    Examples
    --------
    >>> inputs = aquakin.InputDistribution("normal", transforms=["positive_log"])
    >>> inputs.transforms
    ('positive_log',)
    """

    kind: str = "uniform"
    transforms: Sequence[str] | None = None

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(
                f"InputDistribution kind must be 'uniform' or 'normal', got {self.kind!r}."
            )
        if self.transforms is not None:
            object.__setattr__(self, "transforms", tuple(self.transforms))
            for t in self.transforms:
                _check(t)
        if self.kind == "normal" and self.transforms is None:
            raise ValueError(
                "InputDistribution(kind='normal') requires transforms=, one per "
                "screened input: the space in which its prior is Gaussian."
            )


def draw_screen_inputs(inputs: InputDistribution, lo, hi, n_samples, seed, nominal=None):
    """Draw a DGSM screen's input sample.

    Parameters
    ----------
    inputs : InputDistribution
        How to draw.
    lo, hi : array-like, shape ``(k,)``
        The lower and upper ends of each input's range.
    n_samples, seed : int
        Sobol size (rounded to a power of two) and scrambling seed.
    nominal : array-like, shape ``(k,)``, optional
        Each input's nominal value, the Gaussian's mean in transform space;
        ``None`` takes the transform-space midpoint of the range.

    Returns
    -------
    Z : array
        ``(n_drawn, k)`` physical input samples (in the type of ``lo`` for
        ``"uniform"``, NumPy for ``"normal"``).
    n_drawn : int
        The number of points drawn.
    poincare : np.ndarray or None
        ``(k,)`` Gaussian Poincare constants ``sigma_z^2`` for ``"normal"``;
        ``None`` for ``"uniform"``, whose bound uses the range widths.

    Raises
    ------
    ValueError
        If ``inputs`` is ``"normal"`` with a number of transforms other than
        ``k``.
    """
    k = int(np.shape(lo)[0])
    if inputs.kind == "uniform":
        # The box is scaled in the caller's array type, so a screen that passed
        # JAX ranges draws exactly the points it always drew.
        Z, n_drawn = _sobol_sample(lo, hi, k, n_samples, seed)
        return Z, n_drawn, None
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    transforms = inputs.transforms
    assert transforms is not None, "checked by InputDistribution"
    if len(transforms) != k:
        raise ValueError(
            f"InputDistribution(kind='normal') has {len(transforms)} transforms "
            f"for {k} screened inputs; give one per input."
        )
    # The +/-2 sigma band [lo, hi] is read in the calibration-transform space
    # (where the prior is Gaussian), so sigma_z = (t(hi) - t(lo)) / 4.
    t_lo = np.array([to_unconstrained(lo[j], transforms[j], xp=np) for j in range(k)])
    t_hi = np.array([to_unconstrained(hi[j], transforms[j], xp=np) for j in range(k)])
    if nominal is None:
        m_z = (t_lo + t_hi) / 2.0
    else:
        nominal = np.asarray(nominal, dtype=float)
        m_z = np.array([to_unconstrained(nominal[j], transforms[j], xp=np) for j in range(k)])
    s_z = (t_hi - t_lo) / 4.0
    Zz, n_drawn = _sobol_normal_sample(m_z, s_z, k, n_samples, seed)
    Z = np.column_stack([from_unconstrained(Zz[:, j], transforms[j], xp=np) for j in range(k)])
    return Z, n_drawn, s_z**2


def transform_space_factors(theta, transforms) -> np.ndarray:
    """``d(physical)/d(transform)`` of each input, the DGSM chain-rule factor.

    Multiplying a physical sensitivity ``dg/dtheta_j`` by it gives the
    transform-space ``dg/dz_j`` in which a ``"normal"`` input is Gaussian.

    Parameters
    ----------
    theta : array-like, shape ``(..., k)``
        Physical input values, one row per sample or a single ``(k,)`` sample.
    transforms : sequence of str
        Each input's calibration transform.

    Returns
    -------
    np.ndarray
        The factors, the shape of ``theta``.
    """
    theta = np.asarray(theta, dtype=float)
    cols = [dphysical_dunconstrained(theta[..., j], t, xp=np) for j, t in enumerate(transforms)]
    return np.stack(cols, axis=-1)
