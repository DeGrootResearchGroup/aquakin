"""CVODES-style simultaneous-corrector linear solver for forward sensitivity.

The forward-sensitivity solve integrates the augmented state ``z = [y; vec(S)]``
(the state plus its sensitivity ``S = dy/dtheta`` with respect to ``k`` free
parameters). A stiff ESDIRK step (Kvaerno5) solves, per Newton iteration, a
linear system with operator

    M = I - gamma.dt.(dF/dz)

where ``F`` is the augmented right-hand side. Because ``S`` does not feed back
into ``y`` and the sensitivity columns do not couple to each other, ``dF/dz`` is
**block-lower-triangular in "arrow" form**: every diagonal block equals the
state Jacobian ``J = df/dy``, each sensitivity column ``S_j`` couples only to
``y`` (an off-diagonal block ``L_j``), and ``S_i``/``S_j`` blocks are zero. So
``M`` has identical diagonal blocks ``D = I - gamma.dt.J`` and solving ``M x = b``
needs only

    x_y    = D^{-1} b_y
    x_{Sj} = D^{-1} (b_{Sj} - L_j x_y)

i.e. **one ``n x n`` factorization of ``D`` reused across all ``k+1`` blocks**
(forward substitution), instead of factorizing the full
``n(1+k) x n(1+k)`` system whose cost grows like ``(1+k)^3``. This is CVODES'
*simultaneous corrector* (Hindmarsh et al. 2005; Maly & Petzold 1996).

Diffrax's ``Kvaerno5`` runs its implicit stages through a ``VeryChord``
root-finder that calls ``linear_solver.init`` once per step (the natural home
for the factorization) and ``linear_solver.compute`` once per Newton iteration
(the back-solve), so pointing that root-finder at :class:`SimultaneousCorrector`
gives the factorization reuse for free, with no changes to diffrax.

The solver sees only the matrix-free augmented operator ``M`` (a
``FunctionLinearOperator`` that diffrax builds). Probing ``M.mv`` on the ``n``
state-unit tangents yields each full augmented column at once: the state rows
give the diagonal block ``D`` and the sensitivity rows give the off-diagonal
coupling blocks ``L_j`` -- so a single ``vmap`` of ``n`` matrix-vector products
in ``init`` materialises ``D`` (factorised once) and every ``L_j`` (small,
``n x n``) with no extra cost, and the per-iteration ``compute`` is then pure
BLAS (one triangular back-solve per block plus an ``L_j x_y`` matmul). The
resulting Newton step is **exact** -- identical to a dense LU of ``M`` -- so the
root-finder converges identically; only the per-step linear-algebra cost
changes. For a sparse ``J`` (the axial-flow reactors' banded one),
:meth:`SimultaneousCorrector.colored` probes on the colours of ``J``'s pattern
instead, one product per colour rather than per state, and factorizes ``D``
with the block-tridiagonal solve where the pattern is banded. The blocks are
the same; the Newton step then differs from the dense one only by the round-off
of a different factorization. The state layout it assumes is the column-major augmented vector
``[y (n); S_0 (n); ... ; S_{k-1} (n)]`` produced by
:func:`aquakin.integrate.forward_sensitivity.augmented_forward_sensitivity`.

Only plain arrays (the LU factors and the ``L_j`` stack) are stored in the
solver state -- never the operator itself, whose closure-converted function
carries a ``Jaxpr`` that diffrax cannot route through the ``lax.cond`` /
``stop_gradient`` it uses to cache the Jacobian across stages.
"""

from __future__ import annotations

from typing import Any

import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from lineax import RESULTS

from aquakin.integrate.banded import linear_solver_for
from aquakin.integrate.colored_jacobian import greedy_color


class ColumnColouring(eqx.Module):
    """The colours a :class:`SimultaneousCorrector` probes ``M`` with.

    Fields
    ------
    seed_matrix : jax.Array
        ``(n, C)`` seeds, ``seed_matrix[j, color_of[j]] = 1``.
    color_of : jax.Array
        ``(n,)`` column-to-colour map.
    pattern : jax.Array
        ``(n, n)`` 0/1 pattern, diagonal included, that splits each colour's
        product back into its columns.
    """

    seed_matrix: jax.Array
    color_of: jax.Array
    pattern: jax.Array


class SimultaneousCorrector(lx.AbstractLinearSolver):
    """Block-arrow linear solver: factorize the diagonal block once, reuse it.

    By default ``D`` and the ``L_j`` are probed on the ``n`` state-unit tangents
    and ``D`` is factorized by a dense LU. :meth:`colored` builds one that
    probes on the colour seeds of a sparsity pattern instead (one product per
    colour) and factorizes ``D`` with the solver that pattern calls for.

    Parameters
    ----------
    ndof : int
        Size ``n`` of the state block (degrees of freedom of ``y``).
    n_sens : int
        Number ``k`` of sensitivity columns. The full augmented system has size
        ``ndof * (1 + n_sens)``.
    colouring : ColumnColouring, optional
        The colours of :meth:`colored`; ``None`` probes every state tangent.
    linear_solver : lineax.AbstractLinearSolver
        Factorizes ``D``; a dense ``lineax.LU`` by default.
    """

    ndof: int = eqx.field(static=True)
    n_sens: int = eqx.field(static=True)
    colouring: ColumnColouring | None = None
    linear_solver: lx.AbstractLinearSolver = lx.LU()

    @classmethod
    def colored(cls, pattern: np.ndarray, n_sens: int) -> SimultaneousCorrector:
        """A corrector that forms ``D`` and the ``L_j`` from the colours of ``pattern``.

        ``pattern`` is the structural pattern of ``df/dy``. It also bounds every
        ``L_j``: row ``i`` of ``J S_j + df/dtheta_j`` can depend on ``y`` only
        where ``f_i`` does. With the identity's diagonal added it covers ``M``'s
        state columns, so columns that share a colour never meet in a row and
        each product splits back into its columns exactly.

        Parameters
        ----------
        pattern : np.ndarray
            Boolean ``(n, n)`` sparsity pattern of ``df/dy``.
        n_sens : int
            Number of sensitivity columns.

        Returns
        -------
        SimultaneousCorrector
        """
        full = np.asarray(pattern, dtype=bool) | np.eye(np.shape(pattern)[0], dtype=bool)
        color = greedy_color(full)
        n = full.shape[0]
        seeds = np.zeros((n, int(color.max()) + 1))
        seeds[np.arange(n), color] = 1.0
        return cls(
            ndof=n,
            n_sens=n_sens,
            colouring=ColumnColouring(
                seed_matrix=jnp.asarray(seeds),
                color_of=jnp.asarray(color),
                pattern=jnp.asarray(full, dtype=float),
            ),
            linear_solver=linear_solver_for(full),
        )

    def _columns(self, operator: lx.AbstractLinearOperator, N: int, dtype):
        """``M``'s ``n`` state columns ``(N, n)``: probed one per tangent, or one
        per colour and split back on the pattern."""
        n, c = self.ndof, self.colouring
        if c is None:
            basis = jnp.eye(N, n, dtype=dtype)  # columns e_0..e_{n-1}
            return jax.vmap(operator.mv, in_axes=1, out_axes=1)(basis)
        seeds = jnp.zeros((N, c.seed_matrix.shape[1]), dtype=dtype).at[:n].set(c.seed_matrix)
        compressed = jax.vmap(operator.mv, in_axes=1, out_axes=1)(seeds)  # (N, C)
        return compressed[:, c.color_of] * jnp.tile(c.pattern, (1 + self.n_sens, 1))

    def init(self, operator: lx.AbstractLinearOperator, options: dict[str, Any]):
        del options
        n, k = self.ndof, self.n_sens
        in_struct = operator.in_structure()
        N = n * (1 + k)
        if in_struct.shape != (N,):
            raise ValueError(
                f"SimultaneousCorrector expects a flat augmented operator of size "
                f"{N} = ndof*(1+n_sens); got in_structure {in_struct.shape}."
            )
        # Column i of M (M e_i): its state rows are column i of the diagonal
        # block D, and its S_j rows are column i of the off-diagonal coupling
        # block L_j. So one set of products gives D and every L_j together.
        cols = self._columns(operator, N, in_struct.dtype)  # (N, n)
        D = cols[:n]  # (n, n)
        L = cols[n:].reshape(k, n, n)  # L[j] = (n, n) block
        factor = self.linear_solver.init(lx.MatrixLinearOperator(D), {})
        return (factor, L, eqxi.Static(False))

    def _solve_D(self, factor, b):
        return self.linear_solver.compute(factor, b, {})[0]

    def compute(self, state, vector, options):
        del options
        factor, L, transposed = state
        n, k = self.ndof, self.n_sens
        b_y = vector[:n]
        b_S = vector[n:].reshape(k, n)  # row j = b for S_j

        if not transposed.value:
            # Forward substitution on the lower-arrow system:
            #   x_y    = D^{-1} b_y;  x_{Sj} = D^{-1} (b_{Sj} - L_j x_y).
            x_y = self._solve_D(factor, b_y)
            coupling = jnp.einsum("jab,b->ja", L, x_y)  # row j = L_j x_y
            x_S = jax.vmap(lambda r: self._solve_D(factor, r))(b_S - coupling)
        else:
            # Transposed (upper-arrow) system M^T x = b: solve the S blocks
            # first, then y, with the coupling sum_j L_j^T x_{Sj}.
            factor_t = self.linear_solver.transpose(factor, {})[0]
            x_S = jax.vmap(lambda r: self._solve_D(factor_t, r))(b_S)
            coupling_y = jnp.einsum("jab,ja->b", L, x_S)  # sum_j L_j^T x_{Sj}
            x_y = self._solve_D(factor_t, b_y - coupling_y)

        x = jnp.concatenate([x_y, x_S.reshape(-1)])
        return x, RESULTS.successful, {}

    def transpose(self, state, options):
        factor, L, transposed = state
        new_state = (factor, L, eqxi.Static(not transposed.value))
        return new_state, options

    def conj(self, state, options):
        # Real-valued use only; conjugation is a no-op on real data. Conjugate
        # every array leaf so the contract conj(init(op)) == init(conj(op)) holds
        # generically without special-casing.
        state = jax.tree_util.tree_map(lambda x: jnp.conj(x) if eqx.is_array(x) else x, state)
        return state, options

    def assume_full_rank(self) -> bool:
        # D = I - gamma.dt.J is regularized away from singularity by the implicit
        # step, so the augmented operator is full rank.
        return True
