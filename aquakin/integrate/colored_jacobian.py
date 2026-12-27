"""Colored-AD Jacobian materialization for the implicit-stage solve.

A stiff implicit Runge--Kutta step (Kvaerno5/3) solves, once per step, a
nonlinear stage equation by a chord-Newton iteration whose linear operator is
``I - gamma.dt.J`` with ``J = df/dy`` the right-hand-side Jacobian. Diffrax's
``VeryChord`` root-finder materializes and factorizes that operator **once per
step**, reusing it across the stages and Newton iterations. For a large
flowsheet RHS (the plant) the materialization -- forming the dense ``n x n``
matrix -- dominates the per-step linear algebra, far above the factorization.

When ``J`` is sparse (the plant Jacobian is ~5-15% nonzero: dense per-unit
kinetic blocks plus sparse inter-unit flow coupling), it can be formed in far
fewer than ``n`` Jacobian-vector products by **column compression** (Curtis,
Powell & Reid 1974): group columns that share no nonzero row ("structurally
orthogonal") into colors, push one seed per color through a single forward
linearization, and scatter each color's result back to its columns using the
sparsity pattern. ``C`` colors instead of ``n`` -- for the plant ``C`` is set by
the widest dense block (the digester), ~35-45 vs ``n = 167``.

The reconstructed matrix is **identical** to the dense Jacobian (to round-off)
whenever the pattern is a true superset of the real nonzeros, so the chord
iteration -- hence the step sequence, the trajectory, and the gradient -- is
numerically unchanged; only the cost of forming ``J`` drops. A pattern that
*misses* a nonzero does not corrupt the result (the chord still converges to the
stage residual's root) but degrades convergence, so it costs steps, not
accuracy. The pattern is therefore built conservatively (see
:func:`jacobian_sparsity_pattern`) and validated against a dense Jacobian at
setup (:func:`colored_jacobian_max_error`), with the caller falling back to the
dense path on any mismatch.

This is wired into a plant solve by :meth:`aquakin.plant.plant.Plant.solve`
through ``colored_jacobian=True``; the heavy lifting (pattern, coloring,
root-finder) is built once per plant and reused.
"""

import dataclasses
import warnings
from collections.abc import Callable

import equinox as eqx
import jax
import jax.lax as lax
import jax.numpy as jnp
import jax.tree_util as jtu
import lineax as lx
import lineax.internal as lxi
import numpy as np
import optimistix as optx
from diffrax._root_finder._verychord import _NoAux, _VeryChordState
from jax.typing import ArrayLike
from lineax.internal import complex_to_real_dtype

from aquakin.core.jacobian_pattern import jacobian_pattern
from aquakin.integrate._solver import NEWTON_TOL_FACTOR, StageChord, build_implicit_solver
from aquakin.integrate.banded import linear_solver_for

__all__ = [
    "COLORED_JACOBIAN_GUARD_RTOL",
    "ColoredVeryChord",
    "ColumnColouring",
    "StructuredJacobian",
    "build_colored_root_finder",
    "colored_implicit_solver",
    "colored_jacobian_guard",
    "colored_jacobian_max_error",
    "greedy_color",
    "jacobian_and_product",
    "jacobian_sparsity_pattern",
    "materialize_colored_jacobian",
    "structural_sparsity_pattern",
    "wants_colored_jacobian",
]


# Relative tolerance for the setup-time colored-vs-dense Jacobian guard: the
# colored matrix must match the dense one at the start state to within this
# fraction of the dense Jacobian's largest entry, else the caller falls back to
# the dense path. One definition shared by every guard site.
COLORED_JACOBIAN_GUARD_RTOL = 1e-8

# A dense-Jacobian entry outside the colored pattern counts as a miss when it
# exceeds this fraction of the largest entry in its own row. Per row, because a
# plant Jacobian spans many decades between units (a digester rate entry ~1e6
# beside a settler-to-digester transport entry ~1e-5), so a threshold scaled to
# the whole matrix hides real couplings of the small rows.
COLORED_PATTERN_ROW_RTOL = 1e-8
# Entries below this fraction of the whole matrix's largest entry are round-off,
# whatever their row, so an all-tiny row cannot fail the check on noise alone.
COLORED_PATTERN_ABS_FLOOR = 1e-14


def materialize_colored_jacobian(root_finder, f, y):
    """Materialize ``df/dy`` at ``y`` by column compression.

    Linearizes ``f`` once at ``y`` (a single primal pass through the full RHS),
    pushes the color seeds through that one tangent map, and scatters each
    color's Jacobian-vector product back to its columns on ``root_finder``'s
    sparsity pattern. Equal to ``jax.jacfwd(f)(y)`` on the pattern's support (to
    round-off) when the pattern is a true superset of the real nonzeros.

    This is the single definition of the colored materialization shared by the
    per-step solve (:meth:`ColoredVeryChord.init`), the setup guard
    (:func:`colored_jacobian_max_error`), and the discrete-adjoint / steady-state
    Jacobian builders.

    Parameters
    ----------
    root_finder : ColoredVeryChord
        Carries the ``seed_matrix`` ``(n, C)``, the ``color_of`` ``(n,)`` column
        map, and the ``(n, n)`` ``pattern``.
    f : Callable
        ``y -> f(y)``, the function whose Jacobian is formed.
    y : jnp.ndarray
        Point at which to linearize.

    Returns
    -------
    jnp.ndarray
        The ``(n, n)`` Jacobian on the pattern's support.
    """
    return _compressed_columns(root_finder, f, y, root_finder.seed_matrix)[0]


def jacobian_and_product(root_finder, f, y, v):
    """:func:`materialize_colored_jacobian` with the exact product ``df/dy @ v``,
    pushed through the same linearization as one more seed. The product does not
    pass through the pattern, so it shows an entry the pattern missed.

    Returns
    -------
    tuple of jnp.ndarray
        The Jacobian, shape ``(n, n)``, and the product, shape ``(n,)``.
    """
    seeds = jnp.concatenate([root_finder.seed_matrix, v[:, None]], axis=1)
    J, JS = _compressed_columns(root_finder, f, y, seeds)
    return J, JS[:, -1]


def _compressed_columns(root_finder, f, y, seeds):
    """The Jacobian on the pattern from the products with ``seeds``, whose first
    columns are the colour seeds; and those products, shape ``(n, seeds)``."""
    _, lin = jax.linearize(f, y)
    JS = jax.vmap(lin, in_axes=1, out_axes=1)(seeds)
    return JS[:, root_finder.color_of] * root_finder.pattern, JS


def state_jacobian(rhs, root_finder=None):
    """The state Jacobian ``jac(t, y, args) -> df/dy`` of ``rhs(t, y, args)``.

    Colored (:func:`materialize_colored_jacobian`) when ``root_finder`` is
    given, a dense ``jax.jacfwd`` otherwise. This is the per-step Jacobian the
    lean forward integrators
    (:mod:`aquakin.integrate.forward_solve`) factor to steer their simplified
    Newton iterations.

    Parameters
    ----------
    rhs : Callable
        ``rhs(t, y, args) -> dy/dt``.
    root_finder : ColoredVeryChord, optional
        Carries the color seeds and sparsity pattern; ``None`` for dense.

    Returns
    -------
    Callable
        ``jac(t, y, args)`` returning the ``(n, n)`` Jacobian.
    """

    def jac(t, y, args):
        def f(yy):
            return rhs(t, yy, args)

        if root_finder is None:
            return jax.jacfwd(f)(y)
        return materialize_colored_jacobian(root_finder, f, y)

    return jac


def greedy_color(pattern: np.ndarray) -> np.ndarray:
    """Greedy CPR (forward) column coloring of a Jacobian sparsity pattern.

    Two columns may share a color iff they are *structurally orthogonal* -- no
    row has a nonzero in both -- so the column-compressed forward AD can scatter
    a color's combined Jacobian-vector product back to the individual columns
    unambiguously. Columns are colored most-constrained-first (descending
    conflict degree), which keeps the color count near the chromatic number.

    Parameters
    ----------
    pattern : np.ndarray
        Boolean ``(n, n)`` sparsity pattern; ``pattern[i, j]`` is True if column
        ``j`` may have a nonzero in row ``i``.

    Returns
    -------
    np.ndarray
        Integer ``(n,)`` array of colors in ``0 .. C-1``.
    """
    # Float, not integer: NumPy multiplies integer matrices without BLAS, which
    # took tens of seconds at a few thousand columns. The counts are exact.
    P = np.asarray(pattern).astype(np.float64)
    n = P.shape[1]
    # columns j, k conflict iff they share a nonzero row: (P^T P)[j, k] > 0.
    conflict = (P.T @ P) > 0
    np.fill_diagonal(conflict, False)
    # Most-constrained first, ties by column index: a stable sort, since an
    # unstable one breaks the many ties of a banded pattern differently by CPU
    # (NumPy's SIMD sort on x86), and so gives a platform-dependent colour count.
    order = np.argsort(-conflict.sum(axis=1), kind="stable")
    color = -np.ones(n, dtype=int)
    for j in order:
        used = {int(color[k]) for k in np.where(conflict[j])[0] if color[k] >= 0}
        c = 0
        while c in used:
            c += 1
        color[j] = c
    return color


class ColumnColouring(eqx.Module):
    """The colours of a sparsity pattern: one forward product per colour.

    Duck-types the ``seed_matrix`` / ``color_of`` / ``pattern`` fields
    :func:`materialize_colored_jacobian` reads.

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

    @classmethod
    def of(cls, pattern: np.ndarray) -> "ColumnColouring":
        """Colour ``pattern`` with its diagonal added, by :func:`greedy_color`.

        Parameters
        ----------
        pattern : np.ndarray
            Boolean ``(n, n)`` sparsity pattern.

        Returns
        -------
        ColumnColouring
        """
        full = np.asarray(pattern, dtype=bool) | np.eye(np.shape(pattern)[0], dtype=bool)
        color = greedy_color(full)
        seeds = np.zeros((full.shape[0], int(color.max()) + 1))
        seeds[np.arange(full.shape[0]), color] = 1.0
        return cls(
            seed_matrix=jnp.asarray(seeds),
            color_of=jnp.asarray(color),
            pattern=jnp.asarray(full, dtype=float),
        )

    def linear_solver(self) -> lx.AbstractLinearSolver:
        """The solver :func:`~aquakin.integrate.banded.linear_solver_for` picks
        for a matrix with this pattern (diagonal included)."""
        return linear_solver_for(np.asarray(self.pattern) > 0)


class StructuredJacobian(eqx.Module):
    """A Jacobian built from the colours of a *structural* pattern, and its solve.

    The pattern is the traced one
    (:func:`aquakin.core.jacobian_pattern.jacobian_pattern`), which bounds the
    Jacobian at every state and parameter value, so the product equals
    ``jax.jacfwd`` everywhere and needs no guard. A steady-state solve
    (:func:`aquakin.integrate.steady.ptc_forward`) takes one as its ``jac_fn``:
    it then forms each iteration's Jacobian from the colours, solves with
    :attr:`linear_solver`, and does the same in the implicit-function-theorem
    gradient. A probed pattern (the plant's) is not structural and is passed as
    a plain callable instead.

    Fields
    ------
    colouring : ColumnColouring
        The colours of the pattern.
    linear_solver : lineax.AbstractLinearSolver
        The solver :func:`~aquakin.integrate.banded.linear_solver_for` picks for
        the pattern: the block-tridiagonal LU when it is banded.
    """

    colouring: ColumnColouring
    linear_solver: lx.AbstractLinearSolver

    @classmethod
    def from_pattern(cls, pattern: np.ndarray) -> "StructuredJacobian":
        """The structured Jacobian of a boolean ``(n, n)`` structural pattern.

        Parameters
        ----------
        pattern : np.ndarray
            Boolean ``(n, n)`` structural pattern of ``df/dy``.

        Returns
        -------
        StructuredJacobian
        """
        colouring = ColumnColouring.of(pattern)
        return cls(colouring=colouring, linear_solver=colouring.linear_solver())

    def __call__(self, f: Callable, y: jax.Array) -> jax.Array:
        """``df/dy`` at ``y``, from one product per colour."""
        return materialize_colored_jacobian(self.colouring, f, y)

    def solve(self, A: jax.Array, b: jax.Array) -> jax.Array:
        """Solve ``A x = b`` for an ``A`` with the pattern's sparsity (and its diagonal)."""
        operator = lx.MatrixLinearOperator(A)
        return lx.linear_solve(operator, b, self.linear_solver, throw=False).value


def jacobian_sparsity_pattern(
    rhs: Callable,
    y0: jnp.ndarray,
    *,
    n_probe: int = 24,
    seed: int = 0,
    rel_tol: float = 1e-11,
) -> np.ndarray:
    """Conservative (superset) sparsity pattern of ``J = d rhs / dy`` near ``y0``.

    The pattern is the union of the numerical nonzeros of ``J`` over a set of
    **strictly-positive** probe states drawn at two scales, plus ``y0`` itself.
    Two failure modes must both be covered, and a single probe scale covers only
    one:

    - *Depleted-at-y0 components.* A species sitting at zero zeroes the
      columns/rows that couple through it, so a probe there misses structurally
      present entries. Lifting every component to ``|y0| + 1`` and jittering
      reveals those couplings (the historical scheme).
    - *Small-natural-scale components.* A species whose physical scale is far
      below one (the ADM1 dissolved hydrogen ``S_h2`` sits at ~``1e-7`` at its
      inhibition knee, where its Jacobian column is enormous) is pushed by the
      ``|y0| + 1`` lift into a *saturated* regime where its column goes flat and
      its huge near-zero gradient vanishes. Probing each component around its
      **own** magnitude keeps such a state in its physical regime so its column
      is captured.

    An entry counts as nonzero when it exceeds ``rel_tol`` times the largest
    entry of its own row: the rows of a plant Jacobian span many decades, so a
    threshold scaled to the whole matrix would drop the couplings of every
    small-scale row (a settler-to-digester transport entry ~1e-5 beside a digester
    kinetic entry ~1e6).

    The pattern therefore unions, at that relative threshold: the
    Jacobian at ``y0`` (the actual operating regime, which makes the start-state
    guard pass by construction), ``n_probe`` own-scale multiplicative-jitter
    probes, and ``n_probe`` lifted multiplicative-jitter probes. The full
    diagonal is always included (the implicit-stage residual ``I - c.J`` has a
    nonzero diagonal regardless of ``J``).

    The result is a superset of the true pattern with overwhelming reliability;
    a missed entry costs solver steps, not accuracy, and the setup-time guard
    (:func:`colored_jacobian_max_error`) catches a gross miss at the start state.

    Parameters
    ----------
    rhs : Callable
        ``y -> dy/dt``, the (already condition/parameter-bound) right-hand side.
    y0 : jnp.ndarray
        Reference state, shape ``(n,)``; sets the per-component probe scale.
    n_probe : int, optional
        Number of probe states *per scale* (default 24); the total is
        ``2*n_probe + 1`` (own-scale, lifted, and ``y0``).
    seed : int, optional
        RNG seed for reproducibility (default 0).
    rel_tol : float, optional
        Magnitude threshold for counting an entry nonzero, relative to the
        largest entry of its row.

    Returns
    -------
    np.ndarray
        Boolean ``(n, n)`` superset pattern (diagonal included).
    """
    y0 = jnp.asarray(y0)
    n = y0.shape[0]
    fj = jax.jit(jax.jacfwd(rhs))
    rng = np.random.default_rng(seed)
    ay0 = np.abs(np.asarray(y0))
    # Own-scale = each component's own magnitude; an exactly-zero component has no
    # scale to jitter around, so it is floored to a tiny fraction of the typical
    # nonzero magnitude (small enough to stay in the depleted regime, positive so
    # the rate kinetics are well defined).
    typ = float(np.median(ay0[ay0 > 0])) if np.any(ay0 > 0) else 1.0
    own = np.where(ay0 > 0.0, ay0, typ * 1e-6)
    lifted = ay0 + 1.0  # lift depleted components above 1
    P = np.eye(n, dtype=bool)

    def _accumulate(ys):
        J = np.asarray(fj(jnp.asarray(ys)))
        nonlocal P
        A = np.abs(J)
        # ``initial=0``: an empty system has no rows; magnitudes are
        # non-negative, so it changes no other row's maximum.
        P |= rel_tol * (A.max(axis=1, keepdims=True, initial=0.0) + 1e-300) < A

    # The actual operating regime at y0 (zeros lifted to the tiny own floor so
    # the rates are evaluated at a strictly-positive state near y0). This makes
    # the start-state guard pass and captures small-natural-scale columns.
    _accumulate(np.where(ay0 > 0.0, ay0, own))
    for _ in range(n_probe):  # own-scale: physical regime
        _accumulate(own * np.exp(rng.normal(0.0, 1.0, size=n)))
    for _ in range(n_probe):  # lifted: depleted-coupling regime
        _accumulate(lifted * np.exp(rng.normal(0.0, 1.0, size=n)))
    return P


def structural_sparsity_pattern(model, params=None) -> np.ndarray:
    """Exact **structural** Jacobian sparsity pattern from a model's equations.

    Unlike :func:`jacobian_sparsity_pattern`, which thresholds ``|J| > tol`` at
    sampled states, this is **state-free**: it asks which species each rate
    *equation references*, not which couplings are numerically active at some
    probe point. That distinction matters because a saturated Monod term
    ``S/(K+S)`` with ``S >> K`` has a tiny but nonzero sensitivity ``~K/S^2`` --
    structurally present, numerically below threshold -- so a probe taken at one
    operating regime (e.g. a warm-start steady state) **drops couplings that
    activate in another** (a dynamic load excursion drives substrates into the
    Monod-limiting range, inhibitors across their thresholds, pH through a
    ``pH_switch`` pKa). The dropped couplings are the stiff/fast ones, so a stale
    pattern wrecks the chord-Newton convergence (see the issue history). The
    structural pattern cannot go stale: it is a superset of every coupling the
    equations *can* express, for any influent.

    Construction. For each reaction ``r`` the species it can affect are the
    nonzeros of its stoichiometry row (static ``stoich_matrix`` **and** the
    symbolic ``stoich_dynamic`` entries), and the species its rate can depend on
    are the syntactic species of its rate AST (:meth:`ASTNode.species`) plus --
    when the rate reads a derived condition such as a state-derived ``pH`` -- the
    species feeding that derived field, plus, under a positivity limiter, every
    species the reaction can consume. The derived-field dependencies are read
    from the jaxpr of ``derived_condition_fn``
    (:func:`~aquakin.core.jacobian_pattern.jacobian_pattern`), not from its
    derivative at a sample state: an equilibrium-mode mineral's amount
    (``Xeq_<name>``) is flat in its ions wherever the mineral is undersaturated,
    so a derivative at one state misses couplings that are full-size at
    another. The Jacobian diagonal is always included.

    Parameters
    ----------
    model : CompiledModel
        The compiled model (its ``rate_asts``, ``stoich_matrix`` /
        ``stoich_dynamic``, ``species_index`` and optional
        ``derived_condition_fn`` / ``derived_fields``).
    params : jnp.ndarray, optional
        Parameter vector for evaluating the derived-condition AD (default
        ``model.default_parameters()``); only its structure matters, not its
        values.

    Returns
    -------
    np.ndarray
        Boolean ``(n_species, n_species)`` structural superset (diagonal
        included).
    """
    n = model.n_species
    si = model.species_index
    P = np.eye(n, dtype=bool)
    if params is None:
        params = model.default_parameters()

    # affects[r] = species reaction r can change (static + symbolic stoichiometry)
    stoich = np.asarray(model.stoich_matrix)
    affects = [set(np.nonzero(stoich[r])[0].tolist()) for r in range(stoich.shape[0])]
    for r, j, _fn in model.stoich_dynamic:
        affects[r].add(int(j))

    # derived condition (pH, an equilibrium mineral amount, ...) -> the species
    # that feed it, read from the derived fn's jaxpr so the set holds at every
    # state (see the docstring).
    derived_deps: dict[str, set[int]] = {}
    if model.derived_condition_fn is not None and model.derived_fields:
        conds = {k: jnp.asarray(v) for k, v in model.default_conditions().fields.items()}
        fields = list(model.derived_fields)

        def _derived(c):
            out = model.derived_condition_fn(c, params, conds, 0)
            return jnp.stack([jnp.reshape(out[f], ()) for f in fields])

        pattern_derived = jacobian_pattern(_derived, model.default_concentrations()).pattern
        for k, f in enumerate(fields):
            derived_deps[f] = set(np.nonzero(pattern_derived[k])[0].tolist())

    # The positivity limiter throttles each process by its most-depleted
    # reactant (core.positivity.limiter_factor), so a process depends on every
    # species it can consume, whether or not its rate expression reads it.
    limited = set()
    if model.positivity_threshold is not None:
        limited = set(range(n)) - set(model.positivity_excluded)

    for r, ast in enumerate(model.rate_asts):
        deps = {si[s] for s in ast.species()} | (affects[r] & limited)
        for cond in ast.condition_names():
            if cond in derived_deps:
                deps |= derived_deps[cond]
        if deps:
            dep_idx = list(deps)
            for i in affects[r]:
                P[i, dep_idx] = True
    return P


class ColoredVeryChord(StageChord):
    """:class:`~aquakin.integrate._solver.StageChord` that materializes the
    per-step Jacobian by column-compressed forward AD instead of the dense
    ``lineax`` linearization.

    Only :meth:`linearized` (which forms and factorizes the operator once per
    step) differs from the parent; ``init`` / ``step`` / ``terminate`` / ``postprocess`` are
    inherited unchanged, so the chord iteration (and its convergence test,
    persistent when the solve asked for ``persistent_newton``) is the one every
    other aquakin solve uses -- it just receives
    a Jacobian formed in ``C`` Jacobian-vector products (one per color) rather
    than ``n``. The materialized matrix equals the dense Jacobian to round-off
    when ``pattern`` is a true superset of the real nonzeros.

    The linear solver defaults to a plain dense ``lineax.LU`` (the colored matrix
    is explicit and the implicit operator ``I - gamma.dt.J`` is well-conditioned),
    avoiding the well-posedness probing of the parent's ``AutoLinearSolver``.

    Assumes a flat ``(n,)`` state ``y`` (the plant's concatenated state vector).

    Fields
    ------
    seed_matrix : jax.Array
        ``(n, C)`` color seed matrix; ``seed_matrix[j, color_of[j]] = 1``.
    color_of : jax.Array
        ``(n,)`` int column -> color map.
    pattern : jax.Array
        ``(n, n)`` 0/1 sparsity superset used to scatter each color's
        Jacobian-vector product back to its columns (diagonal included).
    """

    # Required keyword fields: the parent's fields have defaults, so these
    # cannot be positional ones without a default.
    seed_matrix: jax.Array = dataclasses.field(kw_only=True)
    color_of: jax.Array = dataclasses.field(kw_only=True)
    pattern: jax.Array = dataclasses.field(kw_only=True)
    linear_solver: lx.AbstractLinearSolver = lx.LU()

    def linearized(self, fn, y, args, options, f_struct, aux_struct, tags):
        g = _NoAux(fn)
        # Linearize ONCE (a single primal pass through the full RHS, incl. the
        # recycle and pH solves) and push the C color seeds through that one
        # tangent map, scattering each color's JVP back to its columns. Using
        # jax.jvp per color would redo the expensive nonlinear primal C times.
        J = materialize_colored_jacobian(self, lambda z: g(z, args), y)
        jac = lx.MatrixLinearOperator(J, tags=tags)
        init_later_state = self.linear_solver.init(jac, options={})
        dynamic, static = eqx.partition(init_later_state, eqx.is_array)
        dynamic = lax.stop_gradient(dynamic)
        init_later_state = eqx.combine(dynamic, static)
        linear_state = (jac, init_later_state)
        y_leaves = jtu.tree_leaves(y)
        if len(y_leaves) == 0:
            y_dtype = lxi.default_floating_dtype()
        else:
            y_dtype = jnp.result_type(*y_leaves)
        diff_dtype = complex_to_real_dtype(y_dtype)
        return _VeryChordState(
            linear_state=linear_state,
            diff=jtu.tree_map(lambda x: jnp.full(x.shape, jnp.inf, x.dtype), y),
            diffsize=jnp.array(jnp.inf, dtype=diff_dtype),
            diffsize_prev=jnp.array(1.0, dtype=diff_dtype),
            result=optx.RESULTS.successful,
            step=jnp.array(0),
        )


def build_colored_root_finder(
    rhs: Callable,
    y0: jnp.ndarray,
    *,
    rtol: float,
    atol: ArrayLike,
    n_probe: int = 24,
    seed: int = 0,
    extra_pattern: "np.ndarray | None" = None,
    probe_pattern: "np.ndarray | None" = None,
) -> tuple[ColoredVeryChord, int]:
    """Build a :class:`ColoredVeryChord` for ``rhs`` linearized near ``y0``.

    Derives the sparsity pattern (:func:`jacobian_sparsity_pattern`), colors it
    (:func:`greedy_color`), and packs the seed matrix / color map / pattern into
    the root finder. ``rtol`` / ``atol`` are the chord-Newton tolerances (the
    plant passes the decoupled, 10x-loosened step tolerances, matching the
    default solver).

    ``extra_pattern`` (an ``(n, n)`` boolean array) is unioned with the probed
    pattern before coloring. The plant passes the **structural** (equation-derived)
    Jacobian blocks here (:func:`structural_sparsity_pattern`): the numerical
    probe at ``y0`` captures the linear always-on couplings (flow/recycle) but
    drops kinetic couplings that are saturated at ``y0`` and only activate off it,
    so the structural blocks restore them and the pattern cannot go stale.

    Returns ``(root_finder, n_colors)``.
    """
    if probe_pattern is not None:
        P = np.asarray(probe_pattern, dtype=bool)  # caller already probed
    else:
        P = jacobian_sparsity_pattern(rhs, y0, n_probe=n_probe, seed=seed)
    if extra_pattern is not None:
        P = P | np.asarray(extra_pattern, dtype=bool)
    color = greedy_color(P)
    n_colors = int(color.max(initial=-1) + 1)  # no colours for an empty system
    n = P.shape[0]
    S = np.zeros((n, n_colors))
    S[np.arange(n), color] = 1.0
    rf = ColoredVeryChord(
        rtol=rtol,
        atol=atol,  # pyright: ignore[reportArgumentType] -- diffrax says float; a per-state array broadcasts against y
        seed_matrix=jnp.asarray(S),
        color_of=jnp.asarray(color),
        pattern=jnp.asarray(P, dtype=jnp.result_type(float)),
    )
    return rf, n_colors


def colored_jacobian_max_error(
    rhs: Callable,
    y: jnp.ndarray,
    root_finder: ColoredVeryChord,
) -> float:
    """Max absolute difference between the colored and dense ``d rhs / dy`` at ``y``.

    The setup-time correctness guard: a small value confirms the coloring +
    pattern reconstruct the true Jacobian at ``y``; a large value means the
    pattern missed a nonzero, and the caller should fall back to the dense
    solver. (Validates ``rhs``'s Jacobian directly; the implicit-stage residual
    ``I - c.J`` shares this pattern plus the always-included diagonal.)
    """
    Jd = jax.jacfwd(rhs)(y)
    Jc = materialize_colored_jacobian(root_finder, rhs, y)
    return float(jnp.max(jnp.abs(Jd - Jc), initial=0.0))  # 0 for an empty system


def pattern_coverage_misses(
    rhs: Callable,
    states,
    pattern,
    *,
    row_rtol: float = COLORED_PATTERN_ROW_RTOL,
    abs_floor: float = COLORED_PATTERN_ABS_FLOOR,
) -> tuple[int, float]:
    """Count dense-Jacobian nonzeros that fall outside a sparsity pattern.

    A colored Jacobian reconstructs the dense one exactly only where the pattern
    is a superset of the real nonzeros; an entry outside it is silently dropped
    or folded into another entry of the same color. This evaluates the dense
    ``d rhs / dy`` at each of ``states`` and counts the entries outside
    ``pattern`` that exceed ``row_rtol`` times their row's largest entry (and
    ``abs_floor`` times the matrix's largest entry, so round-off is not counted).

    Parameters
    ----------
    rhs : Callable
        ``y -> f(y)``.
    states : iterable of jnp.ndarray
        States to check at, each shape ``(n,)``.
    pattern : array-like
        Boolean ``(n, n)`` sparsity pattern.
    row_rtol, abs_floor : float, optional
        The per-row and whole-matrix relative thresholds.

    Returns
    -------
    (int, float)
        The number of missed entries over all states, and the largest missed
        entry relative to its row's largest entry (0 when none is missed).
    """
    P = np.asarray(pattern) > 0
    fj = jax.jit(jax.jacfwd(rhs))
    count, worst = 0, 0.0
    for y in states:
        A = np.abs(np.asarray(fj(jnp.asarray(y))))
        rowmax = A.max(axis=1, keepdims=True)
        thresh = np.maximum(row_rtol * rowmax, abs_floor * A.max())
        miss = (~P) & (thresh < A)
        if miss.any():
            count += int(miss.sum())
            worst = max(worst, float(np.max((A / (rowmax + 1e-300))[miss])))
    return count, worst


def colored_jacobian_guard(
    rhs: Callable,
    y0: jnp.ndarray,
    root_finder: ColoredVeryChord,
    *,
    context: str,
    stacklevel: int = 3,
) -> bool:
    """Setup-time guard: does the colored Jacobian match the dense one at ``y0``?

    Compares the colored and dense ``d rhs / dy`` at ``y0``
    (:func:`colored_jacobian_max_error`) against
    :data:`COLORED_JACOBIAN_GUARD_RTOL` times the dense Jacobian's largest entry.
    Returns ``True`` when they agree; on a mismatch (the sparsity pattern missed
    a nonzero) it ``warnings.warn``s -- with ``context`` naming the caller -- and
    returns ``False`` so the caller can fall back to the dense path. The single
    definition of the colored-Jacobian correctness check shared by the forward
    solver, the stable-adjoint backward and the steady-state PTC builders.

    Parameters
    ----------
    rhs : Callable
        ``y -> f(y)`` whose Jacobian is colored.
    y0 : jnp.ndarray
        Start state to validate at.
    root_finder : ColoredVeryChord
        The colored root finder / Jacobian materializer to validate.
    context : str
        Short label naming the caller for the warning (e.g.
        ``"colored_jacobian=True"``).
    stacklevel : int, optional
        ``warnings.warn`` stack level (default 3, to point at the caller's
        caller).
    """
    err = colored_jacobian_max_error(rhs, y0, root_finder)
    jscale = float(jnp.max(jnp.abs(jax.jacfwd(rhs)(y0)), initial=0.0)) + 1e-300
    ok = err <= COLORED_JACOBIAN_GUARD_RTOL * jscale
    if not ok:
        warnings.warn(
            f"{context}: the derived Jacobian sparsity pattern disagrees with "
            f"the dense Jacobian at the start state (max abs error {err:.2e}, "
            f"scale {jscale:.2e}); falling back to dense. This indicates the "
            f"structural pattern missed a nonzero -- please report it.",
            RuntimeWarning,
            stacklevel=stacklevel,
        )
    return ok


# The fewest states at which ``colored_jacobian="auto"`` colours a reactor's
# implicit step: below it the dense Jacobian and LU are as cheap.
REACTOR_COLORED_MIN_STATES = 50

# The same for a reactor's forward-sensitivity solve, whose steps spend more of
# their time outside the corrector's linear algebra: below it the coloured
# corrector is no faster than probing every state.
REACTOR_COLORED_SENSITIVITY_MIN_STATES = 120


def wants_colored_jacobian(setting, n_states: int, min_states: int) -> bool:
    """Whether ``IntegratorConfig.colored_jacobian`` colours a solve of ``n_states``.

    ``True`` always colours, ``False`` never does, and ``"auto"`` colours when
    ``n_states >= min_states``.

    Raises
    ------
    ValueError
        If ``setting`` is not ``True``, ``False`` or ``"auto"``.
    """
    if setting is True or setting is False:
        return setting
    if setting != "auto":
        raise ValueError(f"colored_jacobian must be True, False or 'auto'; got {setting!r}.")
    return n_states >= min_states


def colored_implicit_solver(rhs: Callable, args, *, rtol: float, atol, order: int, solver=None):
    """The implicit solver whose step Jacobian is coloured from ``rhs``'s traced pattern.

    The pattern of ``d rhs / dy`` is the structural one
    (:func:`aquakin.core.jacobian_pattern.jacobian_pattern`), which holds for
    every state and every value of ``args``, so it needs only their shapes and
    no guard against the dense Jacobian. The matrix ``I - gamma.dt.J`` is
    factorized by the solver :func:`aquakin.integrate.banded.linear_solver_for`
    picks for that pattern: the block-tridiagonal LU when it is banded.

    Parameters
    ----------
    rhs : Callable
        ``rhs(t, y, *args)`` of a flat ``(n,)`` state.
    args : tuple
        Example ``(t, y, *args)``: arrays or ``jax.ShapeDtypeStruct`` of the
        right shapes and dtypes; their values are not read.
    rtol, atol : float or array
        The step tolerances; the chord-Newton ones are
        :data:`~aquakin.integrate._solver.NEWTON_TOL_FACTOR` times them, as for
        the default solver.
    order : int
        ESDIRK order, as :func:`~aquakin.integrate._solver.build_implicit_solver`.
    solver : diffrax.AbstractSolver, optional
        A user solver to give the coloured root finder to.

    Returns
    -------
    diffrax.AbstractSolver
    """
    pattern = jacobian_pattern(rhs, *args, wrt=1).pattern
    root_finder, _ = build_colored_root_finder(
        rhs,
        jnp.zeros(pattern.shape[1]),
        rtol=NEWTON_TOL_FACTOR * rtol,
        atol=NEWTON_TOL_FACTOR * jnp.asarray(atol),
        probe_pattern=pattern,
    )
    root_finder = eqx.tree_at(lambda r: r.linear_solver, root_finder, linear_solver_for(pattern))
    return build_implicit_solver(
        rtol, atol, order=order, solver=solver, colored_root_finder=root_finder
    )
