"""Unit tests for the moving-boundary biofilm kernel (advection + thickness).

Pure functions, no solve: the displacement velocity implied by
incompressibility, the arbitrary Lagrangian--Eulerian flux on the stretching
grid, and the thickness balance. Checked against cases whose answer is known in
closed form, so the kernel is pinned independently of any reactor built on it.

References
----------
Wanner, O. & Gujer, W. (1986). A multispecies biofilm model. Biotechnology and
Bioengineering 28(3), 314-328.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.integrate.biofilm_growth import (
    ADVECTION_SCHEMES,
    BALANCED_DETACHMENT,
    DETACHMENT_LAWS,
    DETACHMENT_POWERS,
    advection_transport,
    advection_velocity,
    balanced_detachment_velocity,
    detachment_velocity,
    layer_thickness,
    limited_advective_flux,
    matrix_diffusion,
    surface_detachment,
    thickness_derivative,
)

RHO = 1.0e4  # biofilm density, g/m3
N = 8


def test_detachment_velocity_laws():
    assert float(detachment_velocity(3.0, 5e-4, "constant")) == pytest.approx(3.0)
    assert float(detachment_velocity(3.0, 5e-4, "linear")) == pytest.approx(3.0 * 5e-4)
    assert float(detachment_velocity(3.0, 5e-4, "quadratic")) == pytest.approx(3.0 * 5e-4**2)
    with pytest.raises(ValueError, match="law must be one of"):
        detachment_velocity(1.0, 1.0, "exponential")


def test_velocity_is_zero_at_the_wall_and_integrates_production_outward():
    """``u(z)`` is the net production below ``z``, divided by the density.

    With uniform production the velocity must rise linearly from zero at the
    wall to ``mu * L_f`` at the surface.
    """
    thickness = 4.0e-4
    dz = thickness / N
    growth = 0.5  # net specific production, 1/d
    production = jnp.full((N,), growth * RHO)  # g/(m3 d), uniform

    faces = advection_velocity(production, RHO, dz)
    assert faces.shape == (N + 1,)
    assert float(faces[-1]) == pytest.approx(0.0, abs=0)  # wall: impermeable
    assert float(faces[0]) == pytest.approx(growth * thickness)  # surface

    # Linear in depth: face f (surface-first) sits at depth (N - f) * dz.
    depth_from_wall = (N - np.arange(N + 1)) * dz
    np.testing.assert_allclose(np.asarray(faces), growth * depth_from_wall, rtol=1e-12)


def test_no_production_means_no_displacement():
    faces = advection_velocity(jnp.zeros((N,)), RHO, 1e-5)
    np.testing.assert_allclose(np.asarray(faces), 0.0, atol=0.0)


def test_steady_thickness_matches_the_closed_form():
    """Uniform growth against quadratic detachment settles at ``L_f = mu / lambda``.

    ``dL_f/dt = mu*L_f - lambda*L_f**2`` is zero at ``L_f = mu/lambda``, which is
    the standard closure for an eroding biofilm and the sharpest available check
    that the surface velocity and the detachment law are consistent.
    """
    growth, lam = 0.5, 800.0  # 1/d and 1/(m d)
    expected = growth / lam

    def dLdt(thickness):
        dz = layer_thickness(thickness, N)
        faces = advection_velocity(jnp.full((N,), growth * RHO), RHO, dz)
        return float(thickness_derivative(faces, detachment_velocity(lam, thickness, "quadratic")))

    assert dLdt(expected) == pytest.approx(0.0, abs=1e-15)
    assert dLdt(0.5 * expected) > 0.0  # thin film grows
    assert dLdt(2.0 * expected) < 0.0  # thick film erodes


@pytest.mark.parametrize("scheme", ADVECTION_SCHEMES)
def test_advection_conserves_what_it_moves(scheme):
    """Nothing is created: the change in inventory equals what crossed the surface.

    The wall face is impermeable, so the only exit is the biofilm surface. The
    inventory per unit area is ``sum(X) * dz`` and *both* factors move -- the
    concentrations through the fluxes and ``dz`` because the film is growing --
    so the balance has to be taken on the product, which is the mass.
    """
    thickness, growth = 4.0e-4, 0.5
    dz = layer_thickness(thickness, N)
    rng = np.random.default_rng(0)
    layers = jnp.asarray(rng.uniform(100.0, 5000.0, size=(N, 2)))
    bulk = jnp.asarray([10.0, 2.0])
    mask = jnp.asarray([True, True])

    faces = advection_velocity(jnp.full((N,), growth * RHO), RHO, dz)
    rate = thickness_derivative(faces, detachment_velocity(300.0, thickness, "quadratic"))
    assert float(rate) != 0.0  # the film must actually be moving for this to bite
    d_layers, surface_flux = advection_transport(
        layers, bulk, faces, rate, dz, mask, scheme=scheme, density=RHO
    )

    # d/dt sum(X*dz) = sum(dX/dt)*dz + sum(X)*d(dz)/dt, with d(dz)/dt = dL/dt / N.
    inventory_rate = np.asarray(jnp.sum(d_layers, axis=0) * dz + jnp.sum(layers, axis=0) * rate / N)
    np.testing.assert_allclose(inventory_rate, -np.asarray(surface_flux), rtol=1e-10)


@pytest.mark.parametrize("scheme", ADVECTION_SCHEMES)
def test_a_growing_uniform_film_holds_its_density(scheme):
    """Advection plus stretching must leave a film at its density exactly.

    This is the premise the displacement velocity is derived from: production
    anywhere inside is pushed outward precisely so that the total particulate
    concentration never moves. Growth and stretching cancel only if the cells'
    changing volume is accounted for, so this is what catches a missing
    dilation term.
    """
    growth, lam = 0.5, 300.0
    thickness = 4.0e-4  # deliberately away from the steady thickness, so dL/dt != 0
    dz = layer_thickness(thickness, N)
    layers = jnp.full((N, 1), RHO)

    faces = advection_velocity(jnp.full((N,), growth * RHO), RHO, dz)
    rate = thickness_derivative(faces, detachment_velocity(lam, thickness, "quadratic"))
    assert float(rate) != 0.0
    d_layers, _ = advection_transport(
        layers, jnp.zeros((1,)), faces, rate, dz, jnp.asarray([True]), scheme=scheme, density=RHO
    )
    # Production is uniform at growth*RHO; the transport must cancel it exactly.
    np.testing.assert_allclose(np.asarray(d_layers) + growth * RHO, 0.0, atol=1e-9 * RHO)


@pytest.mark.parametrize("scheme", ADVECTION_SCHEMES)
def test_only_masked_species_are_carried(scheme):
    """Solubles move by diffusion, not with the biofilm matrix."""
    dz = layer_thickness(4.0e-4, N)
    layers = jnp.asarray(np.stack([np.linspace(2000.0, 500.0, N), np.linspace(10.0, 50.0, N)], 1))
    faces = advection_velocity(jnp.full((N,), 0.5 * RHO), RHO, dz)
    d_layers, surface_flux = advection_transport(
        layers, jnp.zeros((2,)), faces, 0.0, dz, jnp.asarray([True, False]), scheme=scheme,
        density=RHO,
    )
    assert np.all(np.asarray(d_layers)[:, 1] == 0.0)
    assert float(surface_flux[1]) == 0.0


@pytest.mark.parametrize("scheme", ADVECTION_SCHEMES)
def test_a_uniform_film_in_steady_state_does_not_restratify(scheme):
    """A single species at the biofilm density is already at its steady profile.

    Uniform growth, uniform composition and a thickness that is holding steady:
    advection must then leave every layer alone, because what each layer passes
    outward is exactly what it receives from within.
    """
    growth, lam = 0.5, 800.0
    thickness = growth / lam
    dz = layer_thickness(thickness, N)
    layers = jnp.full((N, 1), RHO)

    faces = advection_velocity(jnp.full((N,), growth * RHO), RHO, dz)
    rate = thickness_derivative(faces, detachment_velocity(lam, thickness, "quadratic"))
    d_layers, surface_flux = advection_transport(
        layers, jnp.zeros((1,)), faces, rate, dz, jnp.asarray([True]), scheme=scheme, density=RHO
    )
    # Production exactly balances the divergence, so the net is the growth term.
    np.testing.assert_allclose(np.asarray(d_layers), -growth * RHO, rtol=1e-10)
    assert float(surface_flux[0]) == pytest.approx(
        detachment_velocity(lam, thickness, "quadratic") * RHO, rel=1e-10
    )


@pytest.mark.parametrize("scheme", ADVECTION_SCHEMES)
def test_inward_velocity_draws_from_the_bulk(scheme):
    """A film eroding faster than it grows takes its surface flux from the bulk.

    The upwind switch has to pick the value outside the face when flow is
    inward, or a shrinking film would manufacture material at its surface.
    """
    dz = layer_thickness(4.0e-4, N)
    layers = jnp.full((N, 1), RHO)
    bulk = jnp.asarray([7.0])
    faces = advection_velocity(jnp.zeros((N,)), RHO, dz)  # no growth at all
    # Positive dL/dt with no production means the grid is stretching faster than
    # material arrives, so the surface face draws inward.
    d_layers, surface_flux = advection_transport(
        layers, bulk, faces, 1.0e-4, dz, jnp.asarray([True]), scheme=scheme, density=RHO
    )
    assert float(surface_flux[0]) < 0.0  # into the film
    assert float(surface_flux[0]) == pytest.approx(-1.0e-4 * 7.0, rel=1e-10)


# --- the limited second-order scheme -----------------------------------------


def _two_species_film(heterotroph_fraction):
    """Layers of two carried species that sum to the density in every layer."""
    het = np.asarray(heterotroph_fraction) * RHO
    return jnp.asarray(np.stack([het, RHO - het], axis=1))


def _growing_faces(n=N, growth=0.5):
    """Uniform growth, so every interior face carries material outward."""
    dz = layer_thickness(4.0e-4, n)
    faces = advection_velocity(jnp.full((n,), growth * RHO), RHO, dz)
    return dz, faces


def test_the_limited_scheme_reconstructs_a_linear_composition_exactly():
    """Second order: the composition at an interior face is the linear profile's.

    A heterotroph fraction falling linearly with depth is smooth and monotone,
    where the limiter must leave the reconstruction alone; every interior face
    then carries exactly the value of the line at the face. First-order
    upwinding carries the layer below it, half a layer's change away, which
    this tolerance rejects by eleven orders of magnitude.
    """
    fraction = np.linspace(0.9, 0.2, N)  # cell centres, surface first
    layers = _two_species_film(fraction)
    _, faces = _growing_faces()
    toward_wall = -faces  # dL/dt = 0, so only the displacement crosses a face
    flux = np.asarray(
        limited_advective_flux(layers, jnp.zeros(2), toward_wall, RHO, jnp.asarray([True, True]))
    )
    step = fraction[1] - fraction[0]
    at_faces = fraction[0] - 0.5 * step + step * np.arange(1, N)  # interior faces 1..N-1
    expected = -np.asarray(faces)[1:N] * at_faces * RHO
    # The limiter's flat-gradient constant leaves an error of order
    # (eps / gradient)^2 = (1e-4 / 0.1)^2 = 1e-6 of the slope correction.
    np.testing.assert_allclose(flux[1:N, 0], expected, rtol=1e-6)


def test_the_limited_scheme_holds_a_stratified_film_at_its_density():
    """Every face carries exactly the film's total, however the species are limited.

    Each species is limited on its own, so where the limiter treats them
    differently -- here one has a peak, flattened to its layer value there,
    while the other two fall and rise smoothly -- the reconstructed values no
    longer sum to the density. The rescaling must restore it, or a stratified
    film compresses and the displacement velocity, derived from
    incompressibility, is wrong. Under uniform production the transport of the
    total must cancel the production in every layer, as it does for a single
    species. (Two species summing to the density would not test this: their
    gradients are opposite, and the limiter is odd, so their sum survives
    unaided.)
    """
    depth = np.linspace(0.0, 1.0, N)
    het = 0.8 - 0.6 * depth
    nit = 0.1 + 0.3 * np.exp(-(((depth - 0.4) / 0.15) ** 2))
    layers = jnp.asarray(np.stack([het, nit, 1.0 - het - nit], axis=1) * RHO)
    growth = 0.5
    dz, faces = _growing_faces(growth=growth)
    rate = thickness_derivative(faces, detachment_velocity(300.0, 4.0e-4, "quadratic"))
    assert float(rate) != 0.0
    d_layers, _ = advection_transport(
        layers, jnp.zeros(3), faces, rate, dz, jnp.asarray([True, True, True]),
        scheme="limited", density=RHO,
    )
    np.testing.assert_allclose(np.asarray(d_layers).sum(axis=1), -growth * RHO, rtol=1e-12)


def test_the_limited_scheme_never_carries_a_negative_amount():
    """A species absent from the outer film is carried as zero, never below it.

    Beside a step the limiter's flat-gradient constant lets the reconstruction
    dip a hair below the layer's value -- for a layer at zero, below zero -- and
    a negative face value carried outward would hollow out a species that is
    not there. Every face must carry a non-negative amount of every species.
    """
    nit = np.r_[np.zeros(N // 2), np.full(N - N // 2, 0.4)]
    layers = jnp.asarray(np.stack([1.0 - nit, nit], axis=1) * RHO)
    _, faces = _growing_faces()
    toward_wall = -faces
    flux = np.asarray(
        limited_advective_flux(layers, jnp.zeros(2), toward_wall, RHO, jnp.asarray([True, True]))
    )
    carried = flux[1:N] / np.asarray(toward_wall)[1:N, None]
    assert np.all(carried >= 0.0)
    assert np.all(carried[: N // 2 - 1, 1] == 0.0)  # the outer faces carry no nitrifiers


def test_the_limited_scheme_draws_the_bulk_composition_inward():
    """Material entering at the surface carries the bulk, species by species.

    The bulk here differs from the surface layer in composition, not only in
    total, so a face value reconstructed from the film and rescaled to the
    bulk's total would carry the wrong mix.
    """
    layers = _two_species_film(np.linspace(0.9, 0.2, N))
    bulk = jnp.asarray([3.0, 5.0])
    dz = layer_thickness(4.0e-4, N)
    faces = advection_velocity(jnp.zeros((N,)), RHO, dz)
    _, surface_flux = advection_transport(
        layers, bulk, faces, 1.0e-4, dz, jnp.asarray([True, True]), scheme="limited",
        density=RHO,
    )
    np.testing.assert_allclose(np.asarray(surface_flux), -1.0e-4 * np.asarray(bulk), rtol=1e-12)


def test_the_limited_scheme_sheds_the_surface_layer_itself():
    """What detaches carries the surface layer's composition, as upwinding does.

    The surface face's downwind side is the bulk, so a reconstruction there
    would extrapolate unlimited beyond the layer; the scheme sheds the layer's
    own average instead, at the detachment velocity.
    """
    layers = _two_species_film(np.linspace(0.9, 0.2, N))
    dz, faces = _growing_faces()
    u_det = 1.5 * float(faces[0])  # thinning, so the surface face carries outward
    rate = thickness_derivative(faces, u_det)
    _, surface_flux = advection_transport(
        layers, jnp.asarray([3.0, 4.0]), faces, rate, dz, jnp.asarray([True, True]),
        scheme="limited", density=RHO,
    )
    np.testing.assert_allclose(np.asarray(surface_flux), u_det * np.asarray(layers[0]), rtol=1e-12)


def test_the_limited_scheme_upwinds_a_single_layer():
    """One layer has no interior face, so there is nothing to reconstruct."""
    layers = jnp.asarray([[6000.0, 4000.0]])
    dz, faces = _growing_faces(n=1)
    mask = jnp.asarray([True, True])
    rate = thickness_derivative(faces, 2.0 * float(faces[0]))
    upwind = advection_transport(layers, jnp.zeros(2), faces, rate, dz, mask)
    limited = advection_transport(
        layers, jnp.zeros(2), faces, rate, dz, mask, scheme="limited", density=RHO
    )
    for a, b in zip(upwind, limited, strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_the_limited_scheme_gradient_matches_a_finite_difference():
    """Reverse-mode AD through the limiter and the rescaling gives the right value.

    The loss weights every layer's rate so no entry of the Jacobian can hide,
    and the film has a flat stretch, where the limiter's flat-gradient constant
    is what keeps it differentiable. The limiter bends on the scale of that
    constant (1 g/m3 per layer here), so the difference step has to sit well
    below it: at 1e-3 g/m3 the truncation error measures 3e-7 and round-off
    1e-9, under the 1e-5 tolerance; a step of 10 g/m3 misses by 14%.
    """
    import jax

    layers = _two_species_film(np.r_[np.full(3, 0.85), np.linspace(0.85, 0.15, N - 3)])
    dz, faces = _growing_faces()
    rate = thickness_derivative(faces, detachment_velocity(300.0, 4.0e-4, "quadratic"))
    weights = jnp.asarray(np.random.default_rng(1).normal(size=(N, 2)))
    mask = jnp.asarray([True, True])

    def loss(x):
        d_layers, surface = advection_transport(
            x, jnp.zeros(2), faces, rate, dz, mask, scheme="limited", density=RHO
        )
        return jnp.sum(weights * d_layers) + jnp.sum(surface)

    grad = np.asarray(jax.grad(loss)(layers))
    h = 1.0e-3
    fd = np.zeros_like(grad)
    for i in range(N):
        for j in range(2):
            bump = jnp.zeros_like(layers).at[i, j].set(h)
            fd[i, j] = (float(loss(layers + bump)) - float(loss(layers - bump))) / (2 * h)
    np.testing.assert_allclose(grad, fd, rtol=1e-5)


def test_advection_refuses_an_unknown_scheme():
    dz, faces = _growing_faces()
    with pytest.raises(ValueError, match="scheme must be one of"):
        advection_transport(
            jnp.full((N, 1), RHO), jnp.zeros(1), faces, 0.0, dz, jnp.asarray([True]),
            scheme="central",
        )


@pytest.mark.parametrize("density", [None, 0.0])
def test_the_limited_scheme_needs_the_film_density(density):
    dz, faces = _growing_faces()
    with pytest.raises(ValueError, match="limited scheme needs a positive density"):
        advection_transport(
            jnp.full((N, 1), RHO), jnp.zeros(1), faces, 0.0, dz, jnp.asarray([True]),
            scheme="limited", density=density,
        )


def test_layer_thickness_floors_a_vanishing_film():
    assert float(layer_thickness(0.0, N)) > 0.0
    assert float(layer_thickness(8.0e-4, N)) == pytest.approx(1.0e-4)


# --- a specified total thickness ---------------------------------------------


def test_balanced_detachment_holds_the_thickness_exactly():
    """``"balance"`` sets detachment to the velocity arriving at the surface.

    A thickness that is specified rather than predicted has to stay put to the
    last bit, not to a tolerance, or a long solve drifts off the value the
    problem was posed with.
    """
    dz = layer_thickness(5.0e-4, N)
    faces = advection_velocity(jnp.full((N,), 0.5 * RHO), RHO, dz)
    u_det = surface_detachment(faces, 0.0, 5.0e-4, "balance")

    assert float(u_det) == float(faces[0])
    assert float(thickness_derivative(faces, u_det)) == 0.0


def test_balanced_detachment_velocity_is_the_surface_face_velocity():
    """While the film grows, the balanced law returns the velocity at the
    surface face (entry 0), so the thickness does not move."""
    faces = jnp.array([3.0e-5, 2.0e-5, 0.0])
    u_det = balanced_detachment_velocity(faces)
    assert float(u_det) == float(faces[0])
    assert float(thickness_derivative(faces, u_det)) == 0.0


def test_balanced_detachment_lets_a_decaying_film_thin():
    """Decay outrunning growth gives an inward surface velocity (#1333).

    Detachment stops at zero rather than turning into attachment of the
    bulk's particulates, so the thickness falls at the arriving velocity and,
    with nothing crossing the surface, a uniform film keeps its density.
    """
    dz = layer_thickness(5.0e-4, N)
    faces = advection_velocity(jnp.full((N,), -0.2 * RHO), RHO, dz)
    u_det = surface_detachment(faces, 0.0, 5.0e-4, "balance")
    dLdt = thickness_derivative(faces, u_det)
    assert float(u_det) == 0.0
    assert float(dLdt) == pytest.approx(-0.2 * 5.0e-4, rel=1e-12)

    d_layers, surface_flux = advection_transport(
        jnp.full((N, 1), RHO), jnp.zeros((1,)), faces, dLdt, dz, jnp.asarray([True])
    )
    assert float(surface_flux[0]) == pytest.approx(0.0, abs=1e-12 * RHO * 1e-4)
    # The decay (-0.2 * RHO in every layer) is offset exactly by the cells'
    # shrinking: the reaction plus this transport leaves the density unchanged.
    np.testing.assert_allclose(np.asarray(d_layers), 0.2 * RHO, rtol=1e-10)


def test_balanced_detachment_still_sheds_biomass_at_the_surface():
    """Pinning the thickness must not pin the film: growth still leaves.

    With no grid motion the whole displacement crosses the outer face, so what
    detaches is the surface concentration carried at the arriving velocity.
    """
    dz = layer_thickness(5.0e-4, N)
    layers = jnp.full((N, 1), RHO)
    faces = advection_velocity(jnp.full((N,), 0.5 * RHO), RHO, dz)
    u_det = surface_detachment(faces, 0.0, 5.0e-4, "balance")
    d_layers, surface_flux = advection_transport(
        layers,
        jnp.zeros((1,)),
        faces,
        thickness_derivative(faces, u_det),
        dz,
        jnp.asarray([True]),
    )
    assert float(surface_flux[0]) == pytest.approx(float(faces[0]) * RHO, rel=1e-12)
    # Uniform production is exactly cancelled, so the film holds its density.
    np.testing.assert_allclose(np.asarray(d_layers), -0.5 * RHO, rtol=1e-10)


@pytest.mark.parametrize("dLdt", [3.0e-6, -3.0e-6])
def test_grid_motion_leaves_a_uniform_soluble_unchanged(dLdt):
    """Pore water at the bulk's concentration stays there as the film moves.

    The surface face sweeps ``dL_f/dt * S`` of liquid in (growing) or out
    (thinning) and each cell dilates, which cancel exactly for a uniform
    profile, so the layers keep their concentration and what crosses the
    surface is the swept liquid.
    """
    from aquakin.integrate.biofilm_growth import grid_motion_transport  # new with #1333

    S = 12.5
    dz = layer_thickness(4.0e-4, N)
    layers = jnp.full((N, 2), S)
    d_layers, surface_flux = grid_motion_transport(
        layers, jnp.full((2,), S), dLdt, dz, jnp.asarray([True, False])
    )
    np.testing.assert_allclose(np.asarray(d_layers), 0.0, atol=1e-12 * S * abs(dLdt) / 4.0e-4)
    assert float(surface_flux[0]) == pytest.approx(-dLdt * S, rel=1e-12)
    assert float(surface_flux[1]) == 0.0  # the masked species is not moved


def test_grid_motion_conserves_soluble_mass_on_a_shrinking_film():
    """The film's soluble mass ``sum(S) * dz`` changes only by what crosses the
    surface, for any profile (#1333): without the grid terms it moved by
    ``(dL_f/dt) * mean(S)`` with nothing crossing."""
    from aquakin.integrate.biofilm_growth import grid_motion_transport  # new with #1333

    thickness, dLdt = 4.0e-4, -5.0e-6
    dz = layer_thickness(thickness, N)
    layers = jnp.linspace(30.0, 2.0, N)[:, None]
    d_layers, surface_flux = grid_motion_transport(
        layers, jnp.asarray([40.0]), dLdt, dz, jnp.asarray([True])
    )
    # d/dt of sum(S_i * L_f / n) = (dL_f/dt / n) sum(S) + dz sum(dS/dt).
    d_mass = dLdt / N * float(jnp.sum(layers)) + float(dz * jnp.sum(d_layers))
    assert d_mass == pytest.approx(-float(surface_flux[0]), rel=1e-12)
    # A thinning film returns its surface layer's pore water to the bulk.
    assert float(surface_flux[0]) == pytest.approx(-dLdt * 30.0, rel=1e-12)


def test_surface_detachment_dispatches_the_rate_driven_laws():
    """The shared resolver must agree with the plain law for every other case."""
    faces = advection_velocity(jnp.full((N,), 0.5 * RHO), RHO, layer_thickness(4e-4, N))
    for law in ("constant", "linear", "quadratic"):
        assert float(surface_detachment(faces, 3.0, 4.0e-4, law)) == pytest.approx(
            float(detachment_velocity(3.0, 4.0e-4, law))
        )


def test_every_accepted_law_is_listed():
    """``DETACHMENT_LAWS`` is what the unit validates against, so it must cover
    the rate-driven powers and the balanced case."""
    assert set(DETACHMENT_LAWS) == set(DETACHMENT_POWERS) | {BALANCED_DETACHMENT}


# --- mixing within the matrix -------------------------------------------------


def test_matrix_diffusion_matches_the_discrete_laplacian_eigenvalue():
    """A cosine mode is an exact eigenvector of the sealed-end operator.

    With both boundary faces carrying no flux, ``cos(k*pi*z/L)`` sampled at the
    cell centres satisfies the operator exactly, with eigenvalue
    ``-4 D sin^2(k*pi/(2n)) / dz**2`` -- the discrete counterpart of
    ``-D (k*pi/L)**2``. That is a closed form for every layer including the two
    at the ends, so it pins the boundary treatment as well as the interior.
    """
    thickness, diffusivity = 4.0e-4, 2.5e-9
    dz = layer_thickness(thickness, N)
    centres = (np.arange(N) + 0.5) / N  # fractional depth of each layer
    for mode in (1, 2, 3):
        profile = np.cos(mode * np.pi * centres)
        d_layers = matrix_diffusion(
            jnp.asarray(profile)[:, None], diffusivity, dz, jnp.asarray([True])
        )
        eigenvalue = -4.0 * diffusivity * np.sin(mode * np.pi / (2 * N)) ** 2 / float(dz) ** 2
        np.testing.assert_allclose(np.asarray(d_layers)[:, 0], eigenvalue * profile, rtol=1e-11)


def test_matrix_diffusion_moves_no_mass_out_of_the_film():
    """Both faces are sealed, so the depth-integrated inventory cannot change."""
    dz = layer_thickness(4.0e-4, N)
    rng = np.random.default_rng(3)
    layers = jnp.asarray(rng.uniform(100.0, 5000.0, size=(N, 2)))
    d_layers = np.asarray(matrix_diffusion(layers, 3.0e-9, dz, jnp.asarray([True, True])))
    assert np.max(np.abs(d_layers)) > 0.0  # the term is actually doing something
    # The sum telescopes to the two sealed faces, so all that is left is the
    # round-off of adding the layer rates up: a few ulp of their own magnitude.
    scale = np.sum(np.abs(d_layers), axis=0) * float(dz)
    np.testing.assert_allclose(d_layers.sum(axis=0) * float(dz), 0.0, atol=1e-15 * scale.max())


def test_matrix_diffusion_leaves_an_incompressible_film_incompressible():
    """One diffusivity for every carried species moves composition, not mass.

    The species sum to the density at every depth, so their gradients cancel at
    every face: the mixing may rearrange who is where, but the total each layer
    holds must not move, or the film would stop being incompressible and the
    displacement velocity would no longer follow from its production.
    """
    dz = layer_thickness(4.0e-4, N)
    heterotrophs = np.linspace(0.9, 0.1, N) * RHO
    stratified = jnp.asarray(np.column_stack([heterotrophs, RHO - heterotrophs]))
    d_layers = matrix_diffusion(stratified, 5.0e-9, dz, jnp.asarray([True, True]))
    assert np.max(np.abs(np.asarray(d_layers))) > 0.0  # the two species do move
    np.testing.assert_allclose(np.asarray(jnp.sum(d_layers, axis=1)), 0.0, atol=1e-9)


def test_matrix_diffusion_flattens_a_step_toward_the_mean():
    """Mixing must run down the gradient, which is the point of the term.

    A step profile has to lose from the rich side and gain on the poor side,
    and nowhere overshoot: the sign of the rate is the sign of the distance to
    the film's mean.
    """
    dz = layer_thickness(4.0e-4, N)
    step = np.where(np.arange(N) < N // 2, 4000.0, 1000.0)
    d_layers = np.asarray(
        matrix_diffusion(jnp.asarray(step)[:, None], 4.0e-9, dz, jnp.asarray([True]))
    )[:, 0]
    assert np.all(np.sign(d_layers) * np.sign(step.mean() - step) >= 0)
    assert d_layers[N // 2 - 1] < 0 < d_layers[N // 2]  # the step itself is being eroded


def test_matrix_diffusion_carries_only_the_masked_species():
    """Solubles diffuse against the bulk already; moving them here double-counts."""
    dz = layer_thickness(4.0e-4, N)
    rng = np.random.default_rng(5)
    layers = jnp.asarray(rng.uniform(10.0, 100.0, size=(N, 2)))
    d_layers = np.asarray(matrix_diffusion(layers, 1.0e-9, dz, jnp.asarray([True, False])))
    assert np.max(np.abs(d_layers[:, 0])) > 0.0
    np.testing.assert_allclose(d_layers[:, 1], 0.0, atol=0.0)


def test_zero_matrix_diffusivity_changes_nothing():
    """The default must be exactly inert, not merely small."""
    dz = layer_thickness(4.0e-4, N)
    rng = np.random.default_rng(7)
    layers = jnp.asarray(rng.uniform(10.0, 100.0, size=(N, 2)))
    d_layers = matrix_diffusion(layers, 0.0, dz, jnp.asarray([True, True]))
    np.testing.assert_allclose(np.asarray(d_layers), 0.0, atol=0.0)
