"""Aqueous ion pairs: the free share of a cation or a ligand that pairs with another.

Dissolved calcium and magnesium pair with carbonate, phosphate and hydroxide
(``CaCO3⁰``, ``MgHPO4⁰``, ``CaOH⁺``, ...), which leaves fewer free ions to
precipitate. Each pair forms in activities,

    gamma_p [p] = K_p(T) * a_M * a_L,

and every total balances what is free and what is paired,

    T_M = u_M + sum_p [p],   T_L = u_L + sum_p [p],

where ``u`` is a component's *unpaired* total: the free cation itself, or the
sum of a ligand's free acid/base forms. :func:`solve_unpaired` solves those
balances for ``u`` in log space; a ligand's free activity is then its unpaired
total times its activity per total, exactly as an unpaired species is read.

The constants are formation constants at 25 °C and zero ionic strength, each
with its source; a pair with an enthalpy is van't Hoff-corrected with the
same reference temperature as the dissociation constants.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp

# The components a pair is built from. A cation is a fully free ion of a
# species; a ligand is an acid/base system whose total is one species.
CATIONS = {"Ca": 2, "Mg": 2}
LIGANDS = ("carbonate", "phosphate")
COMPONENTS = (*CATIONS, *LIGANDS)

_NIST = "Hauduc et al. (2015), Table D.2 (NIST 2001)"
_OHLINGER = "Ohlinger et al. (1998), Table 1 (no enthalpy given: not temperature-corrected)"


@dataclass(frozen=True)
class IonPair:
    """One aqueous ion pair ``M + L = ML``.

    Attributes
    ----------
    cation : str
        A key of :data:`CATIONS`.
    ligand : str or None
        A key of :data:`LIGANDS`, or ``None`` for hydroxide (read from the pH).
    ligand_fraction : str
        Which free ion of the ligand system pairs: a fraction key of
        :mod:`aquakin.core.precipitation`, or ``"hydroxide"``.
    ligand_charge : int
        The magnitude of that ion's charge.
    log_K : float
        ``log10`` of the formation constant at 25 °C, zero ionic strength.
    dH : float
        The formation enthalpy (J/mol) of the van't Hoff correction.
    source : str
    """

    cation: str
    ligand: str | None
    ligand_fraction: str
    ligand_charge: int
    log_K: float
    dH: float
    source: str

    @property
    def charge(self) -> int:
        """The pair's charge (a cation of +2 with the ligand's negative charge)."""
        return CATIONS[self.cation] - self.ligand_charge


ION_PAIRS: dict[str, IonPair] = {
    "CaCO3": IonPair("Ca", "carbonate", "carbonate", 2, 3.2, 16.0e3, _NIST),
    "CaHCO3": IonPair("Ca", "carbonate", "bicarbonate", 1, 1.27, -9.2e3, _NIST),
    "CaOH": IonPair("Ca", None, "hydroxide", 1, 1.3, 8.3e3, _NIST),
    "CaHPO4": IonPair("Ca", "phosphate", "hydrogen_phosphate", 2, 2.66, -18.0e3, _NIST),
    "CaH2PO4": IonPair("Ca", "phosphate", "dihydrogen_phosphate", 1, 1.35, -24.0e3, _NIST),
    "CaPO4": IonPair("Ca", "phosphate", "phosphate", 3, 6.46, 12.9704e3, _NIST),
    "MgPO4": IonPair("Mg", "phosphate", "phosphate", 3, 4.80, 0.0, _OHLINGER),
    "MgHPO4": IonPair("Mg", "phosphate", "hydrogen_phosphate", 2, 2.91, 0.0, _OHLINGER),
    "MgH2PO4": IonPair("Mg", "phosphate", "dihydrogen_phosphate", 1, 0.45, 0.0, _OHLINGER),
    "MgOH": IonPair("Mg", None, "hydroxide", 1, 2.56, 0.0, _OHLINGER),
}

# The most Newton iterations of the forward solve (it stops on convergence,
# typically after 2-5 from the unpaired start), and the largest step (in ln u)
# one may take: a pair stronger than its partner's total can ask for a step of
# many decades from the unpaired start, which the cap turns into a few.
_NEWTON_ITERATIONS = 40
_MAX_STEP = 2.0
# Accept the answer when every balance closes to this (relative) tolerance.
_TOLERANCE = 1e-10
# A depleted total is floored here (mol/L) so its log stays finite; its pairs
# are then negligible and its unpaired share is 1.
TOTAL_FLOOR = 1e-30


def solve_unpaired(residual: Callable, z0, theta, iteration_jacobian: Callable) -> jnp.ndarray:
    """The unpaired totals that close every balance, with their exact derivative.

    Parameters
    ----------
    residual : callable
        ``residual(z, theta) -> array``: the balances at ``z``, where ``z[:n]``
        is ``ln u`` of the ``n`` components and any further entries are
        auxiliary unknowns the caller solves with them (the log ionic
        strength). It is zero at the answer.
    z0 : jnp.ndarray
        The start: ``ln`` of the totals (every component unpaired), then the
        auxiliary unknowns' first guesses. The answer does not depend on it,
        so it carries no derivative.
    theta : pytree
        Everything ``residual`` depends on besides ``z`` (the state, the
        constants, the conditions).
    iteration_jacobian : callable
        ``iteration_jacobian(z, theta) -> array``: the Jacobian the iterations
        step with. It need only be close enough to converge (it may leave out
        a weak coupling); the derivative uses the exact Jacobian of
        ``residual``.

    Returns
    -------
    jnp.ndarray
        ``z`` at the answer, NaN where the iterations did not close the
        balances (never a plausible wrong answer). Its derivative is the
        implicit function theorem's, ``dz = -(dr/dz)^-1 (dr/dtheta) dtheta``,
        as the equilibrium solver's is; the forward value builds no Jacobian
        of ``residual``, so a model that is only evaluated pays for none.
    """
    return _solve(residual, iteration_jacobian, z0, theta)


@partial(jax.custom_jvp, nondiff_argnums=(0, 1))
def _solve(residual, iteration_jacobian, z0, theta):
    """The forward solve, with the derivative :func:`_solve_jvp` attaches."""
    return _newton(residual, iteration_jacobian, z0, theta)


@partial(jax.jit, static_argnums=(0, 1))
def _newton(residual, iteration_jacobian, z0, theta):
    """Damped Newton from ``z0``, stopping once every balance closes.

    Compiled once per pair of functions (one per block), so an eager
    evaluation does not retrace the loop on every call.
    """

    def unconverged(carry):
        i, _, r = carry
        return (i < _NEWTON_ITERATIONS) & (jnp.max(jnp.abs(r)) >= _TOLERANCE)

    def body(carry):
        i, z, r = carry
        step = jnp.linalg.solve(iteration_jacobian(z, theta), r)
        scale = jnp.minimum(1.0, _MAX_STEP / jnp.maximum(jnp.max(jnp.abs(step)), 1e-300))
        z = z - scale * step
        return i + 1, z, residual(z, theta)

    _, z, r = jax.lax.while_loop(unconverged, body, (0, z0, residual(z0, theta)))
    return jnp.where(jnp.all(jnp.abs(r) < _TOLERANCE), z, jnp.nan)


@_solve.defjvp
def _solve_jvp(residual, iteration_jacobian, primals, tangents):
    """The implicit function theorem: one linear solve with the exact Jacobian."""
    z0, theta = primals
    _, d_theta = tangents
    z = _solve(residual, iteration_jacobian, z0, theta)
    J = jax.jacobian(lambda z_: residual(z_, theta))(z)
    _, d_r = jax.jvp(lambda th: residual(z, th), (theta,), (d_theta,))
    return z, -jnp.linalg.solve(J, d_r)
