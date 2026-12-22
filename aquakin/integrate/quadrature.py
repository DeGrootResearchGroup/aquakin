"""Quadratures integrated beside a Runge--Kutta solve, on its own steps and stages.

A *quadrature* of a solve is a running integral ``q(t) = ∫ g(s, y(s)) ds`` of a
function of the solution: the cumulative flux through a boundary, a dose, an
energy use. It needs no equation of its own, since ``g`` never reads ``q``, so
solving for it beside the state (as extra ordinary differential equations) would
only enlarge the Newton system, add rows to the step-size norm and change the
steps the state takes.

:class:`QuadratureSolver` integrates it the other way. Each step runs the inner
Runge--Kutta solver on the state alone, exactly as a solve without quadratures
does, then rebuilds that step's stage values from the stage increments it
returns, ``Y_i = y_n + Σ_j a_ij k_j``, and advances

``q_{n+1} = q_n + h Σ_i b_i g(t_n + c_i h, Y_i)``

with the same tableau. The quadrature is then the solve's own: it integrates
``g`` along the discrete trajectory, at the solver's order, and it is not
sampled at the saved times. The state's steps, stages, error estimate and
dense output are those of the plain solve, bit for bit:

- the quadrature rows never enter the inner step, so they are in neither the
  Newton system nor its Jacobian;
- their error estimate is zero, and the step-size norm reads only the state
  (:class:`StateBlockNorm`, the default root-mean-square norm over the same
  entries);
- the dense output interpolates the state and the quadrature as two blocks
  (:class:`BlockInterpolation`), so an interpolated save of the state is
  computed as the plain solve computes it.

The solve's state is the flat ``[y; q]``: pass a :class:`Quadrature` as the
right-hand side of :func:`~aquakin.integrate._solver._run_diffeqsolve`, which
sets the solve up for the state alone and then augments it
(:class:`~aquakin.integrate._solver.SolveAugmentation`), and cut the saved rows
apart with :func:`split_quadrature`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx
from jax.typing import ArrayLike


class Quadrature(eqx.Module):
    """The vector field of a solve that integrates quadratures beside its state.

    Pass it to :func:`~aquakin.integrate._solver._run_diffeqsolve` as the
    right-hand side, with the state's own ``y0`` and ``atol``: the solve is set
    up for ``rhs`` as a plain solve is, then :meth:`augment` makes it a solve of
    the flat ``[y; q]``, starting from ``[y0; 0]``. Its saved rows are cut apart
    with :func:`split_quadrature`.

    Called on ``[y; q]``, it returns ``[rhs(t, y, args); 0]``: the quadrature
    rows have no derivative of their own, since :class:`QuadratureSolver`
    advances them from the stages. Diffrax still calls it on the whole state
    (to choose the first step), and the zeros keep that choice the plain
    solve's.

    Parameters
    ----------
    rhs : callable
        The state's right-hand side ``rhs(t, y, args) -> (n,)``.
    integrand : callable
        ``integrand(t, y, args) -> (size,)``, the function of the state whose
        running integral is wanted. It must trace: it is evaluated inside the
        compiled solve at every stage.
    size : int
        The number of quadratures, ``m``.
    """

    rhs: Callable
    integrand: Callable
    size: int = eqx.field(static=True)

    def __call__(self, t, yq, args):
        """``[rhs(t, y, args); 0]`` for the flat ``yq = [y; q]``."""
        n = yq.shape[0] - self.size
        return jnp.concatenate([self.rhs(t, yq[:n], args), jnp.zeros(self.size, yq.dtype)])

    def augment(self, rhs, solver, y0, atol):
        """The pieces of the solve of ``[y; q]``, from those of the plain solve.

        Parameters
        ----------
        rhs : callable
            The state's right-hand side as the plain solve integrates it (with
            its landing and sample times).
        solver : diffrax.AbstractRungeKutta
            The plain solve's solver.
        y0 : jnp.ndarray
            The state's start, shape ``(n,)``.
        atol : float or jnp.ndarray
            The state's absolute tolerance, a scalar or shape ``(n,)``.

        Returns
        -------
        term : diffrax.ODETerm
            The term over ``[y; q]``.
        solver : QuadratureSolver
            ``solver``, advancing the quadratures from its stages.
        y0 : jnp.ndarray
            ``[y0; 0]``, shape ``(n + size,)``.
        atol : float or jnp.ndarray
            A scalar unchanged, else extended over the quadrature rows with
            ones, a value never read: their error is zero and the norm reads only
            the state.
        norm : StateBlockNorm
            The error norm over the state's ``n`` entries.

        Raises
        ------
        TypeError
            If ``solver`` is not a Runge--Kutta solver with one Butcher tableau:
            the quadrature is built from that tableau's stages.
        """
        # A Runge--Kutta solver declares its tableau; one with several (an IMEX
        # pair) has no single set of stages to rebuild.
        if not isinstance(solver, diffrax.AbstractRungeKutta) or not isinstance(
            solver.tableau, diffrax.ButcherTableau
        ):
            raise TypeError(
                "quadratures are integrated from the stages of a Runge--Kutta solver with "
                "one Butcher tableau (an ESDIRK such as Kvaerno3 or Kvaerno5); got "
                f"{type(solver).__name__}."
            )
        n = y0.shape[0]
        yq0 = jnp.concatenate([y0, jnp.zeros(self.size, y0.dtype)])
        if jnp.ndim(atol) != 0:
            atol = jnp.concatenate([jnp.asarray(atol), jnp.ones(self.size, y0.dtype)])
        term = diffrax.ODETerm(Quadrature(rhs, self.integrand, self.size))
        solver = QuadratureSolver(solver, n, self.integrand, self.size)
        return term, solver, yq0, atol, StateBlockNorm(n)


class StateBlockNorm(eqx.Module):
    """The step-size norm of a solve with quadratures: the root-mean-square norm
    of the first ``n`` entries of the scaled error, the state's.

    It is :func:`optimistix.rms_norm`, the default norm of
    :class:`diffrax.PIDController`, over the same entries as a solve without
    quadratures, so the controller proposes the same steps.

    Parameters
    ----------
    n : int
        The size of the state block.
    """

    n: int = eqx.field(static=True)

    def __call__(self, error):
        """The norm of ``error[:n]``."""
        return optx.rms_norm(error[: self.n])


class BlockInterpolation(diffrax.AbstractLocalInterpolation):
    """The dense output over one step of a solve with quadratures: the state
    block and the quadrature block each interpolated by the inner solver's own
    interpolation, then joined.

    Interpolating the joined vector at once gives the same values only to
    rounding, since the compiler may fuse the longer computation differently;
    two blocks keep a saved state between steps bit-identical to the plain
    solve's.

    Parameters
    ----------
    t0, t1 : float
        The step's ends.
    state, quadrature : diffrax.AbstractLocalInterpolation
        The interpolations of the two blocks.
    """

    t0: ArrayLike
    t1: ArrayLike
    state: diffrax.AbstractLocalInterpolation
    quadrature: diffrax.AbstractLocalInterpolation

    def evaluate(self, t0, t1=None, left=True):
        """The joined ``[y; q]`` at ``t0`` (or its increment to ``t1``)."""
        return jnp.concatenate(
            [self.state.evaluate(t0, t1, left), self.quadrature.evaluate(t0, t1, left)]
        )


def _block_interpolation(inner_cls, *, t0, t1, y0, y1, k):
    """A :class:`BlockInterpolation` from a step's dense information, each block
    built by the inner solver's ``interpolation_cls``."""
    return BlockInterpolation(
        t0=t0,
        t1=t1,
        state=inner_cls(t0=t0, t1=t1, y0=y0[0], y1=y1[0], k=k[0]),
        quadrature=inner_cls(t0=t0, t1=t1, y0=y0[1], y1=y1[1], k=k[1]),
    )


def _stage_coefficients(tableau) -> tuple[np.ndarray, np.ndarray]:
    """The full stage matrix ``A`` (``(s, s)``, the diagonal included) and the
    stage times ``c`` (``(s,)``) of a Butcher tableau, so that the stage values
    are ``Y_i = y_n + Σ_j A[i, j] k_j`` at ``t_n + c_i h``."""
    s = tableau.num_stages
    A = np.zeros((s, s))
    for i, row in enumerate(tableau.a_lower):
        A[i + 1, : len(row)] = row
    if tableau.a_diagonal is not None:
        A[np.arange(s), np.arange(s)] = tableau.a_diagonal
    c = np.concatenate([[tableau.c1], tableau.c])
    return A, c


class QuadratureSolver(diffrax.AbstractSolver):
    """A Runge--Kutta solver that also integrates the quadratures of a
    :class:`Quadrature` vector field from its own stages.

    See the module docstring for what it computes and why the state's solve is
    unchanged by it.

    Parameters
    ----------
    inner : diffrax.AbstractRungeKutta
        The solver the state is integrated with (any Runge--Kutta solver with a
        single Butcher tableau, the ESDIRKs included), used as it is.
    n : int
        The size of the state block.
    integrand : callable
        ``integrand(t, y, args) -> (size,)``, the :class:`Quadrature`'s.
    size : int
        The number of quadratures.

    Notes
    -----
    The inner step is handed the plain solve's own term (diffrax's direction
    wrapper around an ``ODETerm`` of the state's right-hand side): any other
    route to the same values, such as slicing the joined field, can compile to
    differently rounded arithmetic under the coloured Jacobian's linearization.
    A solve forward in time is assumed (``t1 > t0``), as every aquakin solve is.
    """

    inner: diffrax.AbstractRungeKutta
    n: int = eqx.field(static=True)
    integrand: Callable
    size: int = eqx.field(static=True)

    term_structure = diffrax.ODETerm

    @property
    def interpolation_cls(self):  # pyright: ignore[reportIncompatibleVariableOverride]  # diffrax declares a ClassVar; the inner solver's class is only known per instance
        """Builds a :class:`BlockInterpolation` from the inner solver's
        interpolation."""
        return lambda **info: _block_interpolation(self.inner.interpolation_cls, **info)

    def order(self, terms):
        """The inner solver's order."""
        return self.inner.order(self._state_terms(terms))

    def error_order(self, terms):
        """The inner solver's error order."""
        return self.inner.error_order(self._state_terms(terms))

    def init(self, terms, t0, t1, y0, args):
        """The inner solver's initial state, on the state block."""
        return self.inner.init(self._state_terms(terms), t0, t1, y0[: self.n], args)

    def func(self, terms, t0, y0, args):
        """The vector field of the flat ``[y; q]``."""
        return terms.vf(t0, y0, args)

    @staticmethod
    def _state_terms(terms):
        """The terms of the state alone: ``terms`` with the :class:`Quadrature`
        term replaced by an ``ODETerm`` of its own right-hand side, inside
        whatever diffrax wrapped it in. The inner step then runs on exactly the
        term a plain solve hands it."""

        def state_term(term):
            if isinstance(term, diffrax.ODETerm) and isinstance(term.vector_field, Quadrature):
                return diffrax.ODETerm(term.vector_field.rhs)
            return term

        return jax.tree_util.tree_map(
            state_term, terms, is_leaf=lambda x: isinstance(x, diffrax.ODETerm)
        )

    def step(self, terms, t0, t1, y0, args, solver_state, made_jump):
        """One inner step of the state, and the quadrature over its stages."""
        y, q = y0[: self.n], y0[self.n :]
        y1, y_error, info, solver_state, result = self.inner.step(
            self._state_terms(terms), t0, t1, y, args, solver_state, made_jump
        )
        # One Butcher tableau: Quadrature.augment refused any other solver.
        tableau = cast(diffrax.ButcherTableau, self.inner.tableau)
        A, c = _stage_coefficients(tableau)
        ks = info["k"]  # (s, n): the stage increments h·f(Y_i)
        stages = y[None, :] + jnp.asarray(A, ks.dtype) @ ks
        h = t1 - t0
        kq = jax.vmap(lambda ci, Yi: h * self.integrand(t0 + ci * h, Yi, args))(
            jnp.asarray(c, ks.dtype), stages
        )
        q1 = q + jnp.asarray(tableau.b_sol, ks.dtype) @ kq
        dense = dict(y0=(y, q), y1=(y1, q1), k=(ks, kq))
        error = jnp.concatenate([y_error, jnp.zeros_like(q)])
        return jnp.concatenate([y1, q1]), error, dense, solver_state, result


def split_quadrature(ys: jnp.ndarray, size: int) -> tuple[jnp.ndarray, jnp.ndarray]:
    """The saved rows of a solve with quadratures cut into ``(states, quadratures)``.

    Parameters
    ----------
    ys : jnp.ndarray
        Saved ``[y; q]`` rows, shape ``(..., n + size)``.
    size : int
        The number of quadratures.

    Returns
    -------
    states : jnp.ndarray
        Shape ``(..., n)``.
    quadratures : jnp.ndarray
        Shape ``(..., size)``, each the integral from the solve's start.
    """
    n = ys.shape[-1] - size
    return ys[..., :n], ys[..., n:]
