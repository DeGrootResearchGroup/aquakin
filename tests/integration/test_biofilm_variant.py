"""Validation of the layered-biofilm variant of the stiff sewer test model.

The ``wats_sewer_khalil_paper_balanced_biofilm`` test fixture is the stiff
sewer test model (``stiff_sewer_model``) with its
three composite bulk+biofilm reactions (fermentation, fast/slow hydrolysis) split
into explicit ``_bulk``/``_biofilm`` halves, for use with
:class:`aquakin.BiofilmReactor`. These tests check that the split is
mass-consistent (the two halves reproduce the lumped composite rate exactly) and
that the depth-resolved solve produces the expected stratification --
methanogenesis concentrated toward the wall with acetate drawn down with depth --
the structure a lumped area-to-volume reactor cannot represent.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml

import aquakin
from tests.conftest import FIXTURES
from tests.finite_difference import central_fd

A_V_LUMPED = 56.7
L_F = 8e-4   # biofilm thickness (m); A_V (areal->volumetric) per layer = 1/L_F


@pytest.fixture(scope="module")
def multispecies_sewer_model():
    """The sewer model with per-layer SRB / MA / SOB biomass, once per module."""
    return aquakin.load_model_from_file(
        FIXTURES / "wats_sewer_khalil_paper_balanced_biofilm_multispecies.yaml"
    )


@pytest.fixture(scope="module")
def lumped(stiff_sewer_model):
    return stiff_sewer_model


@pytest.fixture(scope="module")
def variant():
    return aquakin.load_model_from_file(
        FIXTURES / "wats_sewer_khalil_paper_balanced_biofilm.yaml"
    )


@pytest.fixture(scope="module")
def biofilm_rxns():
    # Biofilm reactions are exactly those carrying the {A_V} area factor.
    y = yaml.safe_load(
        (FIXTURES / "wats_sewer_khalil_paper_balanced_biofilm.yaml").read_text()
    )
    return [r["name"] for r in y["reactions"] if "{A_V}" in r["rate"]]


def test_variant_compiles_with_split_reactions(variant, biofilm_rxns):
    # 28 balanced reactions, 3 split into two -> 31; 12 original biofilm + 3 new
    # _biofilm halves -> 15 reactions carrying {A_V}.
    assert variant.n_reactions == 31
    assert len(biofilm_rxns) == 15
    for base in ("fermentation", "hydrolysis_fast", "hydrolysis_slow"):
        assert base + "_bulk" in variant.reaction_names
        assert base + "_biofilm" in variant.reaction_names


def test_split_reactions_sum_to_lumped(lumped, variant):
    # The _bulk + _biofilm halves must reproduce the original composite rate
    # exactly at the same state/conditions (bio_hf = [X_BH] + eps*{X_BF}*{A_V}).
    C0 = jnp.asarray(lumped.default_concentrations()).at[
        lumped.species_index["S_NO"]
    ].set(15.0)
    cond = aquakin.SpatialConditions.uniform(1, A_V=A_V_LUMPED, X_BF=10.0, pH=7.5).fields
    rl = lumped.rates(C0, lumped.default_parameters(), cond, 0)
    rv = variant.rates(C0, variant.default_parameters(), cond, 0)
    for base in ("fermentation", "hydrolysis_fast", "hydrolysis_slow"):
        orig = float(rl[lumped.reaction_names.index(base)])
        split = float(
            rv[variant.reaction_names.index(base + "_bulk")]
            + rv[variant.reaction_names.index(base + "_biofilm")]
        )
        assert split == pytest.approx(orig, rel=1e-6)


def test_split_reactions_sum_to_lumped_in_every_parameter(lumped, variant):
    """The split is consistent in its parameter sensitivities too: ``jacfwd`` of
    the ``_bulk`` + ``_biofilm`` rates in every shared parameter equals the
    lumped rate's, so a calibration sees the same gradient from either model.
    Both are forward-mode derivatives of closed-form rates, equal to round-off."""
    assert set(lumped.parameters) == set(variant.parameters)
    names = list(lumped.parameters)
    C0 = jnp.asarray(lumped.default_concentrations()).at[
        lumped.species_index["S_NO"]
    ].set(15.0)
    cond = aquakin.SpatialConditions.uniform(1, A_V=A_V_LUMPED, X_BF=10.0, pH=7.5).fields

    def rates_in(model):
        idx = jnp.asarray([model.param_index[n] for n in names])
        return lambda theta: model.rates(
            C0, model.default_parameters().at[idx].set(theta), cond, 0
        )

    theta = lumped.default_parameters()[jnp.asarray([lumped.param_index[n] for n in names])]
    J_lumped = np.asarray(jax.jacfwd(rates_in(lumped))(theta))
    J_split = np.asarray(jax.jacfwd(rates_in(variant))(theta))
    for base in ("fermentation", "hydrolysis_fast", "hydrolysis_slow"):
        orig = J_lumped[lumped.reaction_names.index(base)]
        split = (
            J_split[variant.reaction_names.index(base + "_bulk")]
            + J_split[variant.reaction_names.index(base + "_biofilm")]
        )
        assert np.count_nonzero(orig) >= 3  # the rate depends on its parameters
        np.testing.assert_allclose(split, orig, rtol=1e-12, atol=0.0)


@pytest.mark.slow  # heavy: about 40 s, the stiff biofilm solve and its adjoint
def test_grad_through_layered_variant_matches_finite_difference(variant, biofilm_rxns):
    """``jax.grad`` of the bulk acetate after one hour in the fermentation rate
    ``q_ferm``, through the depth-resolved solve, matches a central finite
    difference (relative step 1e-4). The solve runs at the default
    ``rtol = 1e-6``; they agree to about 1e-5."""
    C0 = jnp.asarray(variant.default_concentrations()).at[
        variant.species_index["S_NO"]
    ].set(15.0)
    bio = aquakin.BiofilmReactor(
        variant, aquakin.SpatialConditions.uniform(1, A_V=1.0 / L_F, X_BF=10.0, pH=7.5),
        n_layers=3, thickness=L_F, area_per_volume=A_V_LUMPED,
        diffusivity=1e-4, boundary_layer=1e-4, biofilm_reactions=biofilm_rxns,
        fixed_mask=jnp.array([s.startswith("X") for s in variant.species]),
    )

    def bulk_vfa(p):
        return bio.solve(C0, params=p, t_span=(0.0, 1.0 / 24.0)).C_named("S_VFA")[-1]

    p0 = variant.default_parameters()
    i = variant.param_index["q_ferm"]
    g = float(jax.grad(bulk_vfa)(p0)[i])
    assert g == pytest.approx(central_fd(bulk_vfa, p0, i), rel=1e-4, abs=0.0)


@pytest.mark.slow  # heavy: stiff biofilm solve
def test_variant_solves_and_stratifies(variant, biofilm_rxns):
    # Depth-resolved solve at realistic biofilm diffusivity: nitrate is consumed
    # before it penetrates, so methanogenesis runs deep -- methane accumulates
    # toward the wall and acetate is drawn down with depth.
    C0 = jnp.asarray(variant.default_concentrations()).at[
        variant.species_index["S_NO"]
    ].set(15.0)
    cond = aquakin.SpatialConditions.uniform(1, A_V=1.0 / L_F, X_BF=10.0, pH=7.5)
    # This areal {A_V} variant intentionally holds every particulate fixed (the
    # "mature biofilm" lumped approximation); pass it explicitly so the test
    # documents the choice and does not trip the reactive-particulate warning.
    fixed = jnp.array([s.startswith("X") for s in variant.species])
    bio = aquakin.BiofilmReactor(
        variant, cond, n_layers=6, thickness=L_F, area_per_volume=A_V_LUMPED,
        diffusivity=1e-4, boundary_layer=1e-4, biofilm_reactions=biofilm_rxns,
        fixed_mask=fixed, settings=aquakin.SolverSettings(
            integrator=aquakin.IntegratorConfig(dtmax=3e-5),
        ),
    )
    sol = bio.solve(C0, params=variant.default_parameters(), t_span=(0.0, 5.0 / 24.0))
    assert bool(jnp.all(jnp.isfinite(sol.profile)))
    prof = np.asarray(sol.profile[-1])                      # (n_comp, n_species)
    layers = slice(1, None)                                 # biofilm, surface->wall
    ch4 = prof[layers, variant.species_index["S_CH4"]]
    vfa = prof[layers, variant.species_index["S_VFA"]]
    assert ch4[-1] > ch4[0] + 1.0      # more methane at the wall than the surface
    assert vfa[-1] < vfa[0] - 1.0      # less acetate at the wall (diffusion-limited)


@pytest.mark.slow  # heavy: stiff multispecies biofilm solve
def test_multispecies_groups_grow_and_stratify(multispecies_sewer_model):
    # The full multispecies model carries X_SRB / X_MA / X_SOB as per-layer
    # growing/decaying states. Seed each in the biofilm layers and confirm a
    # depth-resolved solve is finite and every functional group grows in the
    # biofilm relative to the (dilute) bulk -- the per-layer-biomass dynamics the
    # interim [X_BH]-coupled model could not represent.
    net = multispecies_sewer_model
    si = net.species_index
    n_layers = 8
    fixed = jnp.array([s == "X_I" for s in net.species])     # only inert solids fixed
    film = {"X_BH": 1000.0, "X_SRB": 300.0, "X_MA": 200.0, "X_SOB": 300.0,
            "X_S1": 50.0, "X_S2": 300.0}
    bulk = np.array(net.default_concentrations(), dtype=float)
    bulk[si["S_NO"]] = 25.0
    bulk[si["sumS"]] = 9.0
    bulk[si["S_SO4"]] = 4.0
    bulk[si["S_VFA"]] = 25.0
    bulk[si["X_BH"]] = 10.0
    y0 = np.tile(bulk, (n_layers + 1, 1))
    for s, v in film.items():
        y0[1:, si[s]] = v
    bio = aquakin.BiofilmReactor(
        net, aquakin.SpatialConditions.uniform(1, pH=7.5),
        n_layers=n_layers, thickness=2e-3, area_per_volume=A_V_LUMPED,
        diffusivity=1e-4, boundary_layer=1e-4, fixed_mask=fixed,
        settings=aquakin.SolverSettings(integrator=aquakin.IntegratorConfig(dtmax=3e-5)),
    )
    sol = bio.solve(jnp.asarray(y0), t_span=(0.0, 5.0 / 24.0),
                    params=net.default_parameters())
    assert bool(jnp.all(jnp.isfinite(sol.profile)))
    prof = np.asarray(sol.profile[-1])                       # (n_comp, n_species)
    # every functional group is denser in the biofilm than the (dilute) bulk
    for g in ("X_BH", "X_SRB", "X_MA", "X_SOB"):
        assert prof[1:, si[g]].max() > 10.0 * prof[0, si[g]]
