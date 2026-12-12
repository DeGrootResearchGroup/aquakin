"""Biofilm growth with a moving boundary: advection, detachment and thickness.

A biofilm whose thickness is a fixed parameter can only redistribute solubles;
it cannot represent a film that thickens as it grows, thins when decay outruns
growth, or sorts its species by depth. All three need the mechanism this module
supplies, the one-dimensional multispecies biofilm of Wanner & Gujer (1986):

- The biofilm is **incompressible** -- the particulate species fill it at a
  constant total density ``rho``. Net production anywhere inside therefore has
  to push material outward, since the carrier wall is impermeable.
- That displacement is an **advective velocity** ``u(z)``, fixed by
  incompressibility alone: ``du/dz = (sum_i r_i) / rho`` with ``u = 0`` at the
  wall, so ``u(z)`` is the production integrated from the wall out to ``z``.
  Species are carried along at that velocity, which is what makes them
  stratify -- a fast grower near the surface stays near the surface, while
  whatever is produced deep down is conveyed outward through its neighbours.
- The **thickness** then moves at the difference between the velocity arriving
  at the surface and the velocity at which detachment strips it:
  ``dL_f/dt = u(L_f) - u_det``.
- Displacement alone sorts the species as sharply as their growth rates
  differ, since nothing carries a population back against it. A film that
  spreads sideways blunts that front, and a one-dimensional model stands in for
  that with a **Fickian flux** down each species' own gradient
  (:func:`matrix_diffusion`), which is optional and off by default.
- The particulate fluxes are **first-order upwind** by default, which smears
  the stratification by about half a layer: a numerical diffusion that is
  largest at the surface, where the velocity is. ``scheme="limited"`` takes
  the face values from a limited second-order reconstruction instead, so the
  same film needs far fewer layers for the same answer
  (:func:`advection_transport`).

Discretization. The film is divided into a fixed number of layers spanning the
*current* thickness, so the grid stretches and shrinks with ``L_f``. Writing the
balance on that moving grid (an arbitrary Lagrangian--Eulerian form) adds the
grid's own velocity to the flux: material crosses a face at ``w = u - sigma *
dL_f/dt``, where ``sigma`` is the face's fractional depth. The two ends are then
exactly what the physics requires and need no special-casing -- ``w = 0`` at the
wall (nothing crosses an impermeable surface) and ``w = u_det`` at the biofilm
surface (what leaves is exactly what detaches).

Layer arrays here follow the convention of
:mod:`aquakin.integrate.biofilm`: index 0 is the **surface** layer and the last
index sits against the carrier wall.

References
----------
Wanner, O. & Gujer, W. (1986). A multispecies biofilm model. Biotechnology and
Bioengineering 28(3), 314-328.
"""

from __future__ import annotations

import jax.numpy as jnp

from aquakin.integrate.finite_volume import (
    Grid1D,
    diffusive_flux,
    divergence,
    green_gauss_gradient,
    limited_face_values,
    upwind_flux,
)

#: Detachment laws, as the exponent of ``L_f`` in ``u_det = rate * L_f**power``.
#: Constant erosion (0) strips a fixed velocity; linear (1) is proportional to
#: thickness; quadratic (2) is the common erosion closure, whose restoring force
#: grows fastest and so pins the thickness most tightly.
DETACHMENT_POWERS = {"constant": 0.0, "linear": 1.0, "quadratic": 2.0}

#: The law that holds the thickness at its specified value instead of letting a
#: rate decide it: detachment is set to exactly the velocity arriving at the
#: surface, so ``dL_f/dt`` is zero by construction while the film grows. Species
#: still grow, advect and stratify, and biomass still leaves at the surface --
#: only the total thickness is pinned. This is what a benchmark means by a
#: specified average thickness "maintained by detachment", and it takes no
#: detachment rate. Detachment cannot run backwards, so a film whose decay
#: outruns its growth thins (see :func:`balanced_detachment_velocity`).
BALANCED_DETACHMENT = "balance"

#: Every accepted ``detachment_law``.
DETACHMENT_LAWS = (*sorted(DETACHMENT_POWERS), BALANCED_DETACHMENT)

#: The particulate advection schemes :func:`advection_transport` accepts:
#: first-order upwind, and the van Albada-limited second-order upwind (MUSCL)
#: reconstruction held to the film's total.
ADVECTION_SCHEMES = ("upwind", "limited")

#: The limited scheme's flat-gradient scale, as a fraction of the film density
#: per layer: a change between neighbouring layers below this counts as flat
#: and is reconstructed centrally. It keeps the limiter differentiable on a
#: uniform film; a value a hundred times smaller moves BM3's coverages by under
#: 0.05% and doubles the solve time.
LIMITER_FLATNESS = 1.0e-4


def detachment_velocity(rate, thickness, law: str = "quadratic"):
    """Velocity at which detachment strips the biofilm surface (m / time).

    Parameters
    ----------
    rate : float or jnp.ndarray
        Detachment coefficient. Its units follow ``law`` so that the product is
        a velocity: m/d for ``"constant"``, 1/d for ``"linear"``, 1/(m d) for
        ``"quadratic"``.
    thickness : float or jnp.ndarray
        Current biofilm thickness ``L_f`` (m).
    law : {"quadratic", "linear", "constant"}
        Dependence on thickness. ``"balance"`` is not handled here -- it has no
        rate of its own, being defined by the arriving velocity, so a caller
        resolves it with :func:`balanced_detachment_velocity`.

    Returns
    -------
    jnp.ndarray
        The detachment velocity.
    """
    try:
        power = DETACHMENT_POWERS[law]
    except KeyError:
        raise ValueError(f"law must be one of {sorted(DETACHMENT_POWERS)}; got {law!r}.") from None
    return rate * thickness**power


def advection_velocity(production, density, dz):
    """Displacement velocity at each layer face, from incompressibility.

    Integrates ``du/dz = (sum_i r_i)/rho`` outward from the wall, where nothing
    crosses, so the velocity at a face is the net particulate production below
    it. Returns the velocity at every face, surface first, matching the layer
    ordering.

    Parameters
    ----------
    production : jnp.ndarray
        Net particulate production per unit biofilm volume in each layer,
        summed over species, shape ``(n_layers,)``, surface first.
    density : float
        Total particulate density ``rho`` of the biofilm.
    dz : float or jnp.ndarray
        Layer thickness.

    Returns
    -------
    jnp.ndarray
        Face velocities, shape ``(n_layers + 1,)``. Entry 0 is the biofilm
        surface and the last entry is the wall, which is always zero.
    """
    # Accumulate from the wall outward, then restore the surface-first order.
    from_wall = jnp.flip(production) * (dz / density)
    faces_from_wall = jnp.concatenate(
        [jnp.zeros((1,), dtype=from_wall.dtype), jnp.cumsum(from_wall)]
    )
    return jnp.flip(faces_from_wall)


def balanced_detachment_velocity(face_velocities):
    """Detachment that exactly absorbs the velocity arriving at the surface.

    Holds the thickness at whatever it was specified to be: growth inside the
    film still displaces material outward and still carries the species with it,
    but everything that reaches the surface detaches, so ``dL_f/dt`` is zero to
    the last bit rather than to a tolerance.

    When decay outruns growth the arriving velocity is inward, and detachment
    stops at zero rather than turning into attachment: an inward detachment
    would draw the bulk's particulates (about none) in at the surface, emptying
    the film at a pinned thickness and breaking its incompressibility. The film
    instead thins at the arriving velocity, staying at its density.

    Parameters
    ----------
    face_velocities : jnp.ndarray
        Displacement velocity at each face, surface first, from
        :func:`advection_velocity`.

    Returns
    -------
    jnp.ndarray
        ``max(u(L_f), 0)``.
    """
    return jnp.maximum(face_velocities[0], 0.0)


def surface_detachment(face_velocities, rate, thickness, law: str = "quadratic"):
    """The detachment velocity under any accepted law, balanced or rate-driven."""
    if law == BALANCED_DETACHMENT:
        return balanced_detachment_velocity(face_velocities)
    return detachment_velocity(rate, thickness, law)


def thickness_derivative(face_velocities, detach_velocity):
    """``dL_f/dt``: what arrives at the surface, less what detaches."""
    return face_velocities[0] - detach_velocity


def advection_transport(
    layers, bulk, face_velocities, dLdt, dz, advect_mask, *, scheme="upwind", density=None
):
    """Particulate advection on the stretching grid, plus what reaches the bulk.

    Material crosses face ``f`` at ``w_f = u_f - sigma_f * dL_f/dt`` where
    ``sigma_f`` is the face's fractional depth, so the grid's own motion is
    taken out of the flux. The value a face carries comes from its upwind side,
    which keeps the scheme positive: an outward velocity carries what lies
    beneath the face, an inward one (a shrinking film, or attachment at the
    surface) what lies outside it.

    Parameters
    ----------
    layers : jnp.ndarray
        Layer concentrations, shape ``(n_layers, n_species)``, surface first.
    bulk : jnp.ndarray
        Bulk concentrations, shape ``(n_species,)`` -- the upwind value for flux
        entering the biofilm from outside.
    face_velocities : jnp.ndarray
        Displacement velocity at each face, shape ``(n_layers + 1,)``, from
        :func:`advection_velocity`.
    dLdt : float or jnp.ndarray
        Rate of change of the thickness.
    dz : float or jnp.ndarray
        Layer thickness.
    advect_mask : jnp.ndarray
        Boolean ``(n_species,)``: which species the biofilm matrix carries.
        Solubles are excluded -- they move by diffusion, not with the matrix.
    scheme : {"upwind", "limited"}
        How a face's value is taken from its upwind side. ``"upwind"`` (the
        default) carries the upwind layer itself: first order, so the
        stratification is smeared over about half a layer.
        ``"limited"`` reconstructs it to second order with
        :func:`limited_face_values` (see :func:`limited_advective_flux`).
    density : float, optional
        The film's total particulate density, which scales the limiter's
        flat-gradient threshold. Required for ``"limited"``; unused otherwise.

    Returns
    -------
    tuple
        ``(d_layers, surface_flux)``. ``d_layers`` is the advective contribution
        to each layer's rate, shape ``(n_layers, n_species)``. ``surface_flux``
        is what crosses the outer face per unit biofilm area (positive leaving
        the film), shape ``(n_species,)``; scale it by the area-to-volume ratio
        to add it to the bulk.

    Raises
    ------
    ValueError
        If ``scheme`` is not one of :data:`ADVECTION_SCHEMES`, or it is
        ``"limited"`` without a positive ``density``.
    """
    if scheme not in ADVECTION_SCHEMES:
        raise ValueError(f"scheme must be one of {list(ADVECTION_SCHEMES)}; got {scheme!r}.")
    n_layers = layers.shape[0]
    # Fractional depth of each face, surface first: 1 at the surface, 0 at the wall.
    sigma = jnp.flip(jnp.arange(n_layers + 1, dtype=layers.dtype)) / n_layers
    # Velocity relative to the moving grid, positive toward the wall (increasing
    # layer index): the negative of the outward ``w_f``, so the face-flux
    # convention of :mod:`aquakin.integrate.finite_volume` applies directly.
    toward_wall = sigma * dLdt - face_velocities

    if scheme == "limited":
        if density is None or not density > 0:
            raise ValueError(
                f"the limited scheme needs a positive density, the film's total "
                f"particulate density; got {density!r}."
            )
        flux = limited_advective_flux(layers, bulk, toward_wall, density, advect_mask)
    else:
        # Outward flow carries the layer on the wall side of the face; inward flow
        # carries the one outside it, which at the surface is the bulk. Nothing
        # moves through the wall face, so the value beyond it only has to be
        # finite: the wall layer itself.
        flux = upwind_flux(layers, toward_wall, bulk, layers[-1]) * advect_mask[None, :]
    advected = divergence(flux, dz)

    # The cells themselves stretch with the film, and it is the mass in a cell
    # that the fluxes govern, not its concentration: ``d(X*dz)/dt`` carries a
    # ``X * d(dz)/dt`` term that has to come back out. With the layers spanning
    # the thickness, ``d(dz)/dt / dz`` is ``(dL_f/dt) / L_f``. Without this a
    # uniform film drifts off its own density as it grows -- the incompressibility
    # the displacement velocity was derived from.
    dilation = dLdt / (n_layers * dz)
    d_layers = advected - layers * dilation * advect_mask[None, :]
    return d_layers, -flux[0]  # positive leaving the film


def grid_motion_transport(layers, bulk, dLdt, dz, mask):
    """What the moving grid does to species the matrix does not carry.

    The pore-water solubles have no displacement velocity of their own -- they
    move by diffusion -- but the layers that hold them stretch with the film.
    Written on that grid their mass balance takes the same two terms the
    particulates get, at zero material velocity: the flux ``sigma * dL_f/dt``
    the faces sweep through, which at the surface takes in bulk liquid as the
    film grows and returns pore water to the bulk as it thins, and the dilation
    of each cell. Without them soluble mass appears or vanishes at
    ``A_V * (dL_f/dt) * mean(S)`` whenever the thickness moves.

    Parameters
    ----------
    layers : jnp.ndarray
        Layer concentrations, shape ``(n_layers, n_species)``, surface first.
    bulk : jnp.ndarray
        Bulk concentrations, shape ``(n_species,)``.
    dLdt : float or jnp.ndarray
        Rate of change of the thickness.
    dz : float or jnp.ndarray
        Layer thickness.
    mask : jnp.ndarray
        Boolean ``(n_species,)``: the species to move, the solubles.

    Returns
    -------
    tuple
        ``(d_layers, surface_flux)`` as :func:`advection_transport` returns them.
    """
    still = jnp.zeros((layers.shape[0] + 1,), dtype=layers.dtype)
    return advection_transport(layers, bulk, still, dLdt, dz, mask)


def limited_advective_flux(layers, bulk, toward_wall, density, advect_mask):
    """Limited second-order particulate fluxes, held to the film's total.

    The face values are the van Albada-limited reconstructions of
    :func:`limited_face_values`, on the layer grid, which is uniform in the
    fractional depth: the reconstruction is the same whatever the thickness, so
    it is done on cells of unit width. Three things then differ from that
    function's own use.

    - **The species are rescaled to the total the upwind layer carries.** Each
      species is limited on its own, so the reconstructed values no longer sum
      to the film's density, and a face that carries more or less than the
      density makes the film compress -- breaking the incompressibility the
      displacement velocity was derived from. Rescaling the carried species
      at each face to the upwind layer's total (after clipping any undershoot
      at zero) keeps the composition second order and the total exactly what
      first-order upwinding would carry.
    - **The surface face carries the surface layer when material leaves**, as
      upwinding does. Its downwind side is the bulk, not the film, so the
      reconstruction there would be an unlimited extrapolation, and what
      detaches would take a composition outside the range of the layer it
      leaves from. Material entering carries the bulk.
    - **A single layer is upwinded**, having no interior face to reconstruct.

    Parameters
    ----------
    layers : jnp.ndarray
        Layer concentrations, shape ``(n_layers, n_species)``, surface first.
    bulk : jnp.ndarray
        Bulk concentrations, shape ``(n_species,)``.
    toward_wall : jnp.ndarray
        Velocity relative to the moving grid at each face, positive toward the
        wall, shape ``(n_layers + 1,)``.
    density : float
        Total particulate density of the film: it scales the flat-gradient
        threshold, :data:`LIMITER_FLATNESS` of it per layer.
    advect_mask : jnp.ndarray
        Boolean ``(n_species,)``: which species the biofilm matrix carries.

    Returns
    -------
    jnp.ndarray
        Face fluxes, shape ``(n_layers + 1, n_species)``, positive toward the
        wall, zero for the species the matrix does not carry.
    """
    mask = advect_mask[None, :]
    n_layers = layers.shape[0]
    if n_layers < 2:
        return upwind_flux(layers, toward_wall, bulk, layers[-1]) * mask
    grid = Grid1D.uniform(float(n_layers), n_layers)
    # Neither boundary face value is carried by this reconstruction -- the
    # surface face is overridden below and nothing crosses the wall -- but each
    # sets the gradient in the layer beside it, so both are extrapolated from
    # the two layers inside: that keeps the end layers second order as well.
    surface = 1.5 * layers[0] - 0.5 * layers[1]
    wall = 1.5 * layers[-1] - 0.5 * layers[-2]
    gradient = green_gauss_gradient(layers, grid, surface, wall)
    from_left, from_right = limited_face_values(
        layers, grid, surface, wall, gradient, LIMITER_FLATNESS * density
    )
    from_left = from_left.at[0].set(bulk)
    from_right = from_right.at[0].set(layers[0])
    v = toward_wall[:, None]
    face = jnp.maximum(jnp.where(v > 0, from_left, from_right), 0.0)
    upwind = jnp.where(
        v > 0,
        jnp.concatenate([bulk[None, :], layers], axis=0),
        jnp.concatenate([layers, wall[None, :]], axis=0),
    )
    carried = jnp.sum(face * mask, axis=1, keepdims=True)
    target = jnp.sum(upwind * mask, axis=1, keepdims=True)
    held = carried > 0
    scale = jnp.where(held, target / jnp.where(held, carried, 1.0), 1.0)
    return v * (face * scale) * mask


def matrix_diffusion(layers, diffusivity, dz, advect_mask):
    """Spreading of the biofilm matrix itself, with both ends sealed.

    Advection alone sorts the species as sharply as the production profile
    does: nothing moves material against the displacement, so a layer's
    composition is whatever was produced below it, and the front between two
    populations stays a step. Real biofilms blunt that front -- cells divide
    into their neighbours' space, the matrix is pushed about, and the surface
    is rough rather than flat -- and models represent it either by resolving
    the spreading in two dimensions or, in one dimension, by a Fickian flux
    down the gradient of each particulate species. This is the second.

    A single diffusivity for every carried species is what keeps the film
    incompressible: the total particulate concentration is uniform at the
    density, so the fluxes of the individual species sum to zero at every face
    and the mixing moves composition without moving mass. Give each species its
    own and that no longer holds.

    Both boundary faces carry no flux. The wall is impermeable, and the surface
    is where detachment already strips the film at the one velocity the
    thickness balance is written with, so letting the matrix diffuse across it
    as well would shed biomass the thickness never accounted for.

    Parameters
    ----------
    layers : jnp.ndarray
        Layer concentrations, shape ``(n_layers, n_species)``, surface first.
    diffusivity : float or jnp.ndarray
        Biomass diffusivity within the matrix (m^2 / time), one value for every
        carried species. Zero disables the term.
    dz : float or jnp.ndarray
        Layer thickness.
    advect_mask : jnp.ndarray
        Boolean ``(n_species,)``: which species the biofilm matrix carries, the
        same mask :func:`advection_transport` is given. Solubles have their own
        diffusion against the bulk and must not be moved again here.

    Returns
    -------
    jnp.ndarray
        The diffusive contribution to each layer's rate, shape
        ``(n_layers, n_species)``. It sums to zero over the film, weighted by
        the layer thickness, because neither boundary face carries anything.
    """
    per_species = jnp.where(advect_mask, diffusivity, 0.0)
    interior = diffusive_flux(layers, per_species, dz)
    sealed = jnp.zeros((1, layers.shape[1]), dtype=interior.dtype)
    return divergence(jnp.concatenate([sealed, interior, sealed], axis=0), dz)


def layer_thickness(thickness, n_layers, floor: float = 1e-9):
    """Layer thickness ``L_f / n``, floored so a vanishing film cannot divide by zero.

    A film that detaches faster than it grows drives ``L_f`` toward zero. The
    floor keeps the right-hand side finite there; the biofilm simply carries
    negligible mass, and the advective fluxes vanish with it.
    """
    return jnp.maximum(thickness, floor) / n_layers
