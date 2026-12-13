"""One-dimensional finite-volume building blocks: grid, face fluxes, divergence.

A conservative finite-volume operator on a line of cells is three pieces: a
flux at every face (the interior faces from the neighbouring cells, the two
boundary faces from whatever lies outside), and the divergence that turns those
face fluxes into a rate of change in each cell. Writing the update as a
difference of face fluxes is what makes it conservative: every interior flux
leaves one cell and enters its neighbour, so the volume-weighted total changes
only by what crosses the two boundary faces.

The functions here supply the grid, the interior diffusive flux, the
first-order upwind advective flux, the limited second-order upwind flux (with
its Green--Gauss cell gradient and van Albada slope) and the divergence. Each
operator built on them keeps its own boundary physics -- a mass-transfer film,
an impermeable wall, an inflow -- and builds the boundary face fluxes itself.

Conventions
-----------
- Cells are indexed ``0 .. n_cells - 1`` along increasing ``x``; face ``f``
  sits between cell ``f - 1`` and cell ``f``, so face 0 is the left boundary and
  face ``n_cells`` the right boundary.
- A face flux is **positive in the direction of increasing index** (from cell
  ``f - 1`` into cell ``f``). An operator whose natural direction is the other
  way negates its flux before calling :func:`divergence`.
- Concentration arrays have shape ``(n_cells, n_species)``; face arrays have
  shape ``(n_cells + 1, n_species)`` (all faces) or ``(n_cells - 1,
  n_species)`` (interior faces only).
- Cell widths and centre spacings may be scalars, for a uniform grid, or arrays
  with one entry per cell or interior face, so unequal cells are handled. A
  scalar gives exactly the same arithmetic as a constant array.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True, eq=False)
class Grid1D:
    """A line of cells given by its cell edges.

    The geometry is fixed when the operator is built, so it is held as NumPy
    arrays: constants of any program that closes over it.

    Parameters
    ----------
    edges : array-like
        Cell edges, shape ``(n_cells + 1,)``, strictly increasing.

    Raises
    ------
    ValueError
        If ``edges`` is not a 1-D array of at least two strictly increasing,
        finite values.
    """

    edges: np.ndarray

    def __post_init__(self):
        edges = np.asarray(self.edges, dtype=float)
        if edges.ndim != 1 or edges.size < 2:
            raise ValueError(
                f"edges must be a 1-D array of at least two values, got shape {edges.shape}."
            )
        if not np.all(np.isfinite(edges)) or not np.all(np.diff(edges) > 0):
            raise ValueError("edges must be finite and strictly increasing.")
        object.__setattr__(self, "edges", edges)

    @classmethod
    def uniform(cls, length: float, n_cells: int, start: float = 0.0) -> Grid1D:
        """``n_cells`` equal cells over ``[start, start + length]``.

        Parameters
        ----------
        length : float
            Total length, positive.
        n_cells : int
            Number of cells, at least 1.
        start : float, optional
            Position of the left edge.

        Returns
        -------
        Grid1D

        Raises
        ------
        ValueError
            If ``length`` is not positive or ``n_cells`` is below 1.
        """
        if int(n_cells) != n_cells or n_cells < 1:
            raise ValueError(f"n_cells must be a positive integer, got {n_cells}.")
        if not length > 0:
            raise ValueError(f"length must be positive, got {length}.")
        return cls(np.linspace(start, start + length, int(n_cells) + 1))

    @property
    def n_cells(self) -> int:
        """Number of cells."""
        return self.edges.size - 1

    @property
    def widths(self) -> np.ndarray:
        """Cell widths, shape ``(n_cells,)``."""
        return np.diff(self.edges)

    @property
    def centres(self) -> np.ndarray:
        """Cell centres, shape ``(n_cells,)``."""
        return 0.5 * (self.edges[:-1] + self.edges[1:])

    @property
    def nodes(self) -> np.ndarray:
        """The left edge, the cell centres and the right edge, shape ``(n_cells + 2,)``.

        The points either side of every face: a boundary face's outer
        neighbour is the boundary itself, where a boundary value is given.
        """
        return np.concatenate([self.edges[:1], self.centres, self.edges[-1:]])

    @property
    def face_spacing(self) -> np.ndarray:
        """Distance between the two nodes either side of each face, shape ``(n_cells + 1,)``.

        Interior faces span two cell centres; a boundary face spans half its
        cell, from the centre to the boundary.
        """
        return np.diff(self.nodes)


def _per_row(values):
    """Broadcast a scalar or a ``(n,)`` array against ``(n, n_species)`` rows."""
    values = jnp.asarray(values)
    return values[:, None] if values.ndim == 1 else values


def divergence(face_fluxes, widths):
    """Conservative rate of change in each cell from its two face fluxes.

    ``dC_i/dt = (F_i - F_(i+1)) / dx_i``: what enters across the left face less
    what leaves across the right one, over the cell's width. Summing
    ``widths * dC/dt`` over the cells telescopes to ``F_0 - F_n``, so only the
    boundary faces change the total.

    Parameters
    ----------
    face_fluxes : jnp.ndarray
        Flux at every face, boundary faces included, shape
        ``(n_cells + 1, n_species)``, positive toward increasing index.
    widths : float or jnp.ndarray
        Cell widths: a scalar, or shape ``(n_cells,)``.

    Returns
    -------
    jnp.ndarray
        Rate of change of each cell's concentration, shape
        ``(n_cells, n_species)``.
    """
    return (face_fluxes[:-1] - face_fluxes[1:]) / _per_row(widths)


def diffusive_flux(cells, diffusivity, spacing):
    """Fickian flux across each interior face, ``D (C_L - C_R) / h``.

    Parameters
    ----------
    cells : jnp.ndarray
        Cell concentrations, shape ``(n_cells, n_species)``.
    diffusivity : jnp.ndarray
        Diffusivity per species, shape ``(n_species,)``; zero for a species
        that does not diffuse.
    spacing : float or jnp.ndarray
        Distance between neighbouring centres: a scalar, or shape
        ``(n_cells - 1,)`` with entry ``f - 1`` belonging to interior face ``f``.

    Returns
    -------
    jnp.ndarray
        Interior face fluxes, shape ``(n_cells - 1, n_species)``, positive
        toward increasing index (down the gradient when ``C_L > C_R``).
    """
    return diffusivity[None, :] * (cells[:-1] - cells[1:]) / _per_row(spacing)


def robin_face_value(interior, exterior, exterior_coeff, conductance):
    """Concentration at a boundary face where two transport resistances meet.

    A boundary face carries whatever the outside delivers to it and whatever
    the half-cell behind it can conduct away, and those two must agree. The
    cell value is at the centre, half a cell in, so using it as the face value
    drops that half-cell resistance and overstates the flux by an error first
    order in the cell width.

    Writing the balance at the face,
    ``exterior_coeff * exterior = exterior_coeff * c_b + conductance * (c_b - interior)``
    for a transfer boundary, or the same with the outside flux matched against
    the half cell, both give

    .. math:: c_b = \\frac{a\\,C_\\infty + g\\,C_0}{a + g}

    with ``a`` the exterior coefficient and ``g`` the half-cell conductance
    ``D / (dz / 2)``. The flux that follows is the two resistances in series,
    ``(C_inf - C_0) / (1/a + 1/g)``.

    Parameters
    ----------
    interior : jnp.ndarray
        Concentration at the adjacent cell centre, shape ``(n_species,)``.
    exterior : jnp.ndarray
        Concentration outside the boundary, shape ``(n_species,)``.
    exterior_coeff : jnp.ndarray
        What the outside contributes per unit of its own concentration: a
        mass-transfer coefficient across a boundary layer, or a velocity for a
        total-flux inlet. Shape ``(n_species,)`` or a scalar.
    conductance : jnp.ndarray
        Conductance of the half cell behind the face, ``D / (dz / 2)``. Shape
        ``(n_species,)`` or a scalar.

    Returns
    -------
    jnp.ndarray
        The face concentration, shape ``(n_species,)``. Where neither side
        conducts (a species that neither crosses the boundary nor diffuses)
        the face takes the interior value, so the face carries no flux.
    """
    total = exterior_coeff + conductance
    # A species with no transport on either side leaves 0/0; it takes the
    # interior value, which makes its flux exactly zero. The denominator is
    # replaced before the divide as well so no NaN reaches a gradient.
    carries = total != 0
    safe = jnp.where(carries, total, 1.0)
    value = (exterior_coeff * exterior + conductance * interior) / safe
    return jnp.where(carries, value, interior)


def upwind_flux(cells, velocity, left, right):
    """First-order upwind advective flux at every face.

    A face carries its velocity times the value on the side the velocity comes
    from: the cell (or boundary value) on its left when the velocity is
    positive, the one on its right otherwise. Upwinding keeps an advective
    scheme positive.

    Parameters
    ----------
    cells : jnp.ndarray
        Cell concentrations, shape ``(n_cells, n_species)``.
    velocity : jnp.ndarray
        Velocity at every face, shape ``(n_cells + 1,)``, positive toward
        increasing index.
    left : jnp.ndarray
        Value outside the left boundary (face 0), shape ``(n_species,)``.
    right : jnp.ndarray
        Value outside the right boundary (face ``n_cells``), shape
        ``(n_species,)``.

    Returns
    -------
    jnp.ndarray
        Face fluxes, shape ``(n_cells + 1, n_species)``, positive toward
        increasing index, ready for :func:`divergence`.

    Notes
    -----
    The velocity multiplies each candidate before the selection, and the
    right-hand candidates are built first. Both are equal in exact arithmetic to
    the alternatives, but under ``jax.jit`` the reverse-mode cotangents are then
    summed (and fused) differently and change in the last bit, so the operators
    built on this function would no longer reproduce their gradients exactly.
    """
    from_right = jnp.concatenate([cells, right[None, :]], axis=0)
    from_left = jnp.concatenate([left[None, :], cells], axis=0)
    v = velocity[:, None]
    return jnp.where(v > 0, v * from_left, v * from_right)


def green_gauss_gradient(cells, grid: Grid1D, left, right):
    """Green--Gauss gradient in each cell.

    The gradient is the difference of the two face values over the cell width,
    ``g_i = (C_(i+1/2) - C_(i-1/2)) / dx_i``. An interior face value is
    interpolated linearly between the two cell centres; a boundary face takes
    the given boundary value. On a uniform grid this is the central difference
    ``(C_(i+1) - C_(i-1)) / (2 dx)``.

    Parameters
    ----------
    cells : jnp.ndarray
        Cell concentrations, shape ``(n_cells, n_species)``.
    grid : Grid1D
        The cells.
    left, right : jnp.ndarray
        Values on the left (face 0) and right (face ``n_cells``) boundary
        faces, shape ``(n_species,)``.

    Returns
    -------
    jnp.ndarray
        Gradient ``dC/dx`` in each cell, shape ``(n_cells, n_species)``.
    """
    centres = grid.centres
    # Weight of the left cell at each interior face: its distance to the right centre.
    weight = (centres[1:] - grid.edges[1:-1]) / np.diff(centres)
    interior = _per_row(weight) * cells[:-1] + _per_row(1.0 - weight) * cells[1:]
    faces = jnp.concatenate([left[None, :], interior, right[None, :]], axis=0)
    return (faces[1:] - faces[:-1]) / _per_row(grid.widths)


def van_albada_slope(a, b, epsilon):
    """The van Albada limited slope of two one-sided gradients.

    ``s = [a (b^2 + eps^2) + b (a^2 + eps^2)] / (a^2 + b^2 + 2 eps^2)``: equal
    to both gradients where they agree, falling toward zero where they differ
    in sign, and the central mean ``(a + b) / 2`` where both are small against
    ``eps``. Where ``|a|, |b| >> eps`` it is the van Albada limiter ``phi(r) =
    (r^2 + r) / (r^2 + 1)``, ``r = a / b``, applied to ``b``.

    ``eps`` is what makes the slope differentiable at ``a = b = 0``. A limiter
    with no constant is homogeneous of degree one in ``(a, b)``, and such a
    function is differentiable at the origin only if it is linear, which a
    limiter is not. Its Jacobian at a flat region (every uniform initial
    profile) is then wrong, and the Newton iteration of an implicit solver
    stalls there.

    Parameters
    ----------
    a, b : jnp.ndarray
        The upwind-side and downwind-side gradients, the same shape.
    epsilon : float or jnp.ndarray
        Positive gradient scale below which a gradient counts as flat,
        broadcastable to ``a``.

    Returns
    -------
    jnp.ndarray
        The limited slope, the shape of ``a``.
    """
    eps2 = epsilon * epsilon
    return (a * (b * b + eps2) + b * (a * a + eps2)) / (a * a + b * b + 2.0 * eps2)


#: The fraction of its cell's value up to which a reconstruction increment is
#: left exactly as the limiter gives it (see :func:`positivity_bounded_increment`).
POSITIVITY_BOUND_ONSET = 0.5


def positivity_bounded_increment(step, centre):
    """A reconstruction increment bounded so it cannot empty its cell.

    With ``rho`` = :data:`POSITIVITY_BOUND_ONSET` and ``m = |centre|``, the
    increment is unchanged while ``|step| <= rho m``, and beyond that it is

        ``sign(step) * (m - (1 - rho)^2 m^2 / (|step| + (1 - 2 rho) m))``,

    which meets the unchanged increment with the same value and slope at
    ``|step| = rho m`` and approaches ``m`` without reaching it. So
    ``centre + step`` and ``centre - step`` keep the sign of ``centre`` (a
    non-negative cell never reconstructs to a negative face value), and an
    empty cell reconstructs to zero at both faces. Below the onset nothing
    changes, which keeps a linear invariant of the limited scheme (two species
    with complementary profiles still carry their sum exactly) wherever no
    cell is near emptying.

    The bound is continuously differentiable away from ``centre = 0``; there
    it has a kink in ``centre`` (the bounded increment goes to zero like
    ``|centre|``), which no bound that keeps an empty cell's faces at zero
    avoids. At ``step = centre = 0`` it takes the unchanged increment's
    derivative.

    Parameters
    ----------
    step : jnp.ndarray
        The increment from the cell centre to a face, ``s (x_f - x_C)``.
    centre : jnp.ndarray
        The cell values, broadcastable to ``step``.

    Returns
    -------
    jnp.ndarray
        The bounded increment, the shape of ``step``.
    """
    rho = POSITIVITY_BOUND_ONSET
    size = jnp.abs(step)
    magnitude = jnp.abs(centre)
    unchanged = size <= rho * magnitude
    # With rho >= 1/2 the denominator is positive wherever the bound applies;
    # the substitute keeps the unused branch (and its gradient) finite.
    denominator = jnp.where(unchanged, 1.0, size + (1.0 - 2.0 * rho) * magnitude)
    bounded = jnp.sign(step) * (magnitude - (1.0 - rho) ** 2 * magnitude * magnitude / denominator)
    return jnp.where(unchanged, step, bounded)


def limited_face_values(cells, grid: Grid1D, left, right, gradient, epsilon, *, positive=False):
    """The two van Albada-limited reconstructions at every face.

    The face value is reconstructed from the upwind cell ``C`` as ``C_f = C_C
    + s (x_f - x_C)``, where ``s`` is the :func:`van_albada_slope` of the
    gradient toward the downwind node, ``b = (C_D - C_C) / (x_D - x_C)``, and
    the upwind-side gradient recovered from the cell's Green--Gauss gradient,
    ``a = 2 g_C - b``. On a uniform grid ``a`` is the backward difference
    ``(C_C - C_U) / dx``, and the reconstruction is the classical limited
    second-order upwind (MUSCL) one: second order where the solution is
    smooth and monotone, falling toward first order at extrema and steep
    fronts, so it does not oscillate (gradients below ``epsilon`` are taken
    as flat and reconstructed centrally, which can over- or undershoot by no
    more than about ``epsilon`` times the cell width). A boundary face's
    reconstruction from outside the line is the boundary value itself.

    That undershoot can take a face value below zero beside a cell that is
    empty or nearly so (a species consumed along a steep front), so the cell
    sends out more than it holds and its steady value is negative.
    ``positive=True`` bounds each increment ``d = s (x_f - x_C)`` by
    :func:`positivity_bounded_increment`, which keeps ``|d| < |C_C|``: both of
    a cell's reconstructions then lie between zero and twice its value, and an
    empty cell carries nothing out.

    :func:`limited_upwind_flux` picks one of the two by the face velocity; an
    operator that has to adjust the face values first (to hold several
    species to a common total, say) calls this and picks itself.

    Parameters
    ----------
    cells : jnp.ndarray
        Cell concentrations, shape ``(n_cells, n_species)``.
    grid : Grid1D
        The cells.
    left, right : jnp.ndarray
        Values on the left and right boundary faces, shape ``(n_species,)``.
    gradient : jnp.ndarray
        Cell gradients, shape ``(n_cells, n_species)``, normally
        :func:`green_gauss_gradient` with the same boundary values.
    epsilon : float or jnp.ndarray
        The limiter's flat-gradient scale in each cell, broadcastable to
        ``(n_cells, n_species)`` and positive (see :func:`van_albada_slope`).
    positive : bool, optional
        Bound each increment to keep the reconstructions of a non-negative
        cell non-negative (above). Default ``False``.

    Returns
    -------
    tuple of jnp.ndarray
        ``(from_left, from_right)``, each shape ``(n_cells + 1, n_species)``:
        the value at every face reconstructed from the node on its left (what
        flow toward increasing index carries) and from the node on its right.
    """
    nodes = jnp.concatenate([left[None, :], cells, right[None, :]], axis=0)
    # Gradient across each face, from the node on its left to the one on its right.
    across = (nodes[1:] - nodes[:-1]) / _per_row(grid.face_spacing)
    # Reconstructed from the cell on the left of faces 1..n (flow toward +x) ...
    to_right = _per_row(grid.edges[1:] - grid.centres)
    toward_right = van_albada_slope(2.0 * gradient - across[1:], across[1:], epsilon)
    right_step = toward_right * to_right
    # ... and from the cell on the right of faces 0..n-1 (flow toward -x).
    to_left = _per_row(grid.edges[:-1] - grid.centres)
    toward_left = van_albada_slope(2.0 * gradient - across[:-1], across[:-1], epsilon)
    left_step = toward_left * to_left
    if positive:
        right_step = positivity_bounded_increment(right_step, cells)
        left_step = positivity_bounded_increment(left_step, cells)
    from_left = cells + right_step
    from_right = cells + left_step
    from_left = jnp.concatenate([left[None, :], from_left], axis=0)
    from_right = jnp.concatenate([from_right, right[None, :]], axis=0)
    return from_left, from_right


def limited_upwind_flux(
    cells, velocity, grid: Grid1D, left, right, gradient, epsilon, *, positive=False
):
    """Second-order upwind advective flux at every face, van Albada limited.

    Each face carries its velocity times the :func:`limited_face_values`
    reconstruction from its upwind side: second order where the solution is
    smooth and monotone, falling toward first order at extrema and steep
    fronts, so it does not oscillate. A face whose upwind side is a boundary
    carries the boundary value.

    Parameters
    ----------
    cells : jnp.ndarray
        Cell concentrations, shape ``(n_cells, n_species)``.
    velocity : jnp.ndarray
        Velocity at every face, shape ``(n_cells + 1,)``, positive toward
        increasing index.
    grid : Grid1D
        The cells.
    left, right : jnp.ndarray
        Values on the left and right boundary faces, shape ``(n_species,)``.
    gradient : jnp.ndarray
        Cell gradients, shape ``(n_cells, n_species)``, normally
        :func:`green_gauss_gradient` with the same boundary values.
    epsilon : float or jnp.ndarray
        The limiter's flat-gradient scale in each cell, broadcastable to
        ``(n_cells, n_species)`` and positive (see :func:`van_albada_slope`).
    positive : bool, optional
        Bound each reconstruction so a cell with a non-negative value never
        carries a negative face value or more out than it holds (see
        :func:`limited_face_values`). Default ``False``.

    Returns
    -------
    jnp.ndarray
        Face fluxes, shape ``(n_cells + 1, n_species)``, positive toward
        increasing index, ready for :func:`divergence`.
    """
    from_left, from_right = limited_face_values(
        cells, grid, left, right, gradient, epsilon, positive=positive
    )
    v = velocity[:, None]
    return jnp.where(v > 0, v * from_left, v * from_right)
