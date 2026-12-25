"""Fast-tier coverage for :class:`aquakin.BiofilmReactor`.

A tiny 2-layer solve is sub-second. These fast, no-frills tests cover the
constructor validation, the solve/`t_eval` guards, the reactive-particulate
warning, an AD-through-solve check, the well-mixed limit, and the result
accessors (including the biofilm-specific ``to_dataframe(profile=True)``). The
steady-state root-find, attachment / detachment and the other paths these do not
reach are the fast tests of `tests/integration/test_biofilm.py`, whose
``slow`` tests cover what these do on larger solves, and `solve_sensitivity` is
in `tests/integration/test_forward_sensitivity.py`.
"""

import copy
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from tests.helpers import SECONDS_PER_DAY


def _tiny(net, cond, **kw):
    """A minimal 2-layer biofilm reactor; override any field via kw."""
    d = dict(
        n_layers=2,
        thickness=8e-4,
        area_per_volume=50.0,
        diffusivity=1e-4 * SECONDS_PER_DAY,
        boundary_layer=1e-4,
    )
    d.update(kw)
    return aquakin.BiofilmReactor(net, cond, **d)


@pytest.fixture(scope="module")
def tiny(simple_model, uniform_conditions):
    """One default :func:`_tiny` reactor shared by the read-only tests, so its
    compiled solves are built once per signature rather than once per test.
    Tests that change the reactor or inspect its ``_jit_cache`` build their own."""
    return _tiny(simple_model, uniform_conditions)


@pytest.fixture(scope="module")
def tiny_sol(tiny):
    """The shared reactor's solve from A = 1 over (0, 1), with no ``t_eval``."""
    return tiny.solve(jnp.array([1.0, 0.0]), t_span=(0.0, 1.0))


@pytest.fixture(scope="module")
def tiny_sol_t3(tiny):
    """The shared reactor's solve from A = 1 over (0, 1), at three ``t_eval`` points."""
    return tiny.solve(
        jnp.array([1.0, 0.0]), t_span=(0.0, 1.0), t_eval=jnp.linspace(0.0, 1.0, 3)
    )


def test_64bit_precision_enabled():
    assert jax.config.x64_enabled


def test_build_and_solve_smoke(simple_model, tiny, tiny_sol):
    r, sol = tiny, tiny_sol
    assert isinstance(sol, aquakin.BiofilmSolution)
    assert sol.C.shape == (1, simple_model.n_species)
    assert sol.profile.shape == (1, r.n_layers + 1, simple_model.n_species)
    assert sol.depth.shape == (r.n_layers,)
    assert np.all(np.isfinite(np.asarray(sol.C)))


def test_solve_t_eval_shapes_and_accessors(simple_model, tiny, tiny_sol_t3):
    r, sol = tiny, tiny_sol_t3
    assert sol.C.shape == (3, simple_model.n_species)
    assert sol.profile.shape == (3, r.n_layers + 1, simple_model.n_species)
    assert sol.profile_named("A").shape == (3, r.n_layers + 1)
    # Bulk (C) is compartment 0 of the profile.
    assert np.allclose(np.asarray(sol.C), np.asarray(sol.profile[:, 0, :]))
    assert np.allclose(np.asarray(sol.C_named("A")), np.asarray(sol.profile_named("A")[:, 0]))


def test_c0_broadcast_and_full_profile_accepted(simple_model, tiny):
    r = tiny
    n_comp = r.n_layers + 1
    sol_bc = r.solve(jnp.zeros(simple_model.n_species), t_span=(0.0, 0.5))
    sol_full = r.solve(jnp.zeros((n_comp, simple_model.n_species)), t_span=(0.0, 0.5))
    assert sol_bc.profile.shape[1:] == (n_comp, simple_model.n_species)
    assert sol_full.profile.shape[1:] == (n_comp, simple_model.n_species)


def test_solve_rejects_bad_c0_shape(simple_model, tiny):
    r = tiny
    with pytest.raises(ValueError, match="C0 has shape"):
        r.solve(jnp.zeros(simple_model.n_species + 1), t_span=(0.0, 1.0))


def test_solve_rejects_bad_params_shape(simple_model, tiny):
    r = tiny
    with pytest.raises(ValueError, match="params has shape"):
        r.solve(jnp.zeros(simple_model.n_species), params=jnp.zeros(simple_model.n_params + 1), t_span=(0.0, 1.0))


def test_solve_requires_t_span(tiny):
    r = tiny
    # t_span is a required positional argument, so Python raises TypeError
    # naming it when it is omitted (an explicit t_span=None still raises the
    # curated ValueError -- see test_integrate_raises).
    with pytest.raises(TypeError, match="t_span"):
        r.solve(jnp.array([1.0, 0.0]))


def test_solve_rejects_nonincreasing_t_span(tiny):
    r = tiny
    with pytest.raises(ValueError, match="end must exceed start"):
        r.solve(jnp.array([1.0, 0.0]), t_span=(1.0, 0.0))


def test_solve_rejects_out_of_span_t_eval(tiny):
    r = tiny
    with pytest.raises(ValueError, match="within t_span"):
        r.solve(jnp.array([1.0, 0.0]), t_span=(0.0, 1.0), t_eval=jnp.array([0.0, 2.0]))


_POSITIVE = "thickness, boundary_layer and area_per_volume must be positive"


@pytest.mark.parametrize(
    ("kw", "message"),
    [
        (dict(n_layers=0), "n_layers must be >= 1"),
        (dict(thickness=-1.0), _POSITIVE),
        (dict(area_per_volume=0.0), _POSITIVE),
        (dict(boundary_layer=0.0), _POSITIVE),
    ],
)
def test_constructor_rejects_bad_geometry(simple_model, uniform_conditions, kw, message):
    with pytest.raises(ValueError, match=message):
        _tiny(simple_model, uniform_conditions, **kw)


@pytest.mark.parametrize("mask_name", ["soluble_mask", "fixed_mask", "attach_mask", "detach_mask"])
def test_constructor_rejects_wrong_mask_shape(simple_model, uniform_conditions, mask_name):
    with pytest.raises(ValueError, match="must have shape"):
        _tiny(simple_model, uniform_conditions, **{mask_name: jnp.array([True])})


def test_unknown_biofilm_reaction_name_raises(simple_model, uniform_conditions):
    with pytest.raises(ValueError, match="Unknown biofilm reaction"):
        _tiny(simple_model, uniform_conditions, biofilm_reactions=["not_a_reaction"])


def test_biofilm_reactions_mask_wrong_shape_raises(simple_model, uniform_conditions):
    with pytest.raises(ValueError, match="biofilm_reactions mask must have shape"):
        _tiny(simple_model, uniform_conditions, biofilm_reactions=jnp.array([True, False, True]))


def test_default_fixed_mask_warns_on_reactive_particulate(simple_model, uniform_conditions):
    # Marking B a (reactive) particulate with no explicit fixed_mask should warn.
    with pytest.warns(UserWarning, match="reactive particulate"):
        _tiny(simple_model, uniform_conditions, soluble_mask=jnp.array([True, False]))


def test_grad_flows_through_solve(simple_model, tiny):
    """``jax.grad`` through the biofilm solve matches a central finite difference.

    The initial state is bulk-only, so diffusion into the film is part of what
    is differentiated (a uniform state would have no transport). The step
    ``h = 1e-3`` keeps the difference's truncation error ~1e-6 relative, well
    above the solver noise.
    """
    r = tiny
    ki = simple_model.param_index["A_to_B.k"]
    ai = simple_model.species_index["A"]
    y0 = jnp.zeros((r.n_layers + 1, simple_model.n_species)).at[0, ai].set(1.0)

    def final_bulk_A(k):
        p = simple_model.default_parameters().at[ki].set(k)
        return r.solve(y0, params=p, t_span=(0.0, 1.0)).C_named("A")[-1]

    g = float(jax.grad(final_bulk_A)(0.1))
    assert g < 0.0  # more decay with larger k -> lower final bulk A
    h = 1e-3
    fd = (float(final_bulk_A(0.1 + h)) - float(final_bulk_A(0.1 - h))) / (2.0 * h)
    assert g == pytest.approx(fd, rel=1e-5)


def test_well_mixed_limit_matches_batch(simple_model, uniform_conditions, tiny):
    # A uniform IC with uniform kinetics has zero transport, so the bulk follows
    # the batch decay exactly.
    r = tiny
    batch = aquakin.BatchReactor(simple_model, uniform_conditions)
    C0 = jnp.array([1.0, 0.0])
    t_eval = jnp.linspace(0.0, 5.0, 6)
    bio = r.solve(C0, t_span=(0.0, 5.0), t_eval=t_eval)
    bat = batch.solve(C0, t_span=(0.0, 5.0), t_eval=t_eval, params=simple_model.default_parameters())
    assert np.allclose(
        np.asarray(bio.C_named("A")), np.asarray(bat.C_named("A")), rtol=1e-5, atol=1e-7
    )


def test_profile_named_unknown_species_raises(tiny_sol):
    sol = tiny_sol
    with pytest.raises(KeyError, match="Unknown species 'ZZZ'"):
        sol.profile_named("ZZZ")


def test_to_dataframe_bulk(tiny_sol_t3):
    pytest.importorskip("pandas")
    sol = tiny_sol_t3
    df = sol.to_dataframe()
    assert list(df.columns) == ["A", "B"]
    assert df.index.name == "t"
    assert len(df) == 3


def test_to_dataframe_profile(tiny, tiny_sol_t3):
    pytest.importorskip("pandas")
    r, sol = tiny, tiny_sol_t3
    pdf = sol.to_dataframe(profile=True)
    assert list(pdf.index.names) == ["t", "compartment"]
    assert "depth" in pdf.columns
    assert len(pdf) == 3 * (r.n_layers + 1)


def test_adjoint_change_does_not_reuse_compiled_solve(simple_model, uniform_conditions):
    """Neither a ``with_adjoint`` copy nor a reactor whose ``adjoint`` is
    reassigned may reuse the solve compiled with the old (reverse-mode) adjoint:
    forward-mode differentiation after a plain solve must work, and give the
    right value.

    ``C0`` is spatially uniform, so there is no transport and the bulk follows
    the batch decay: ``A(5) = exp(-5 k)``, ``dA(5)/dk = -5 exp(-5 k)``.
    """
    out = lambda s: s.C_named("A")[-1]
    fwd = aquakin.DifferentiationConfig(mode="forward", method="through_solve")
    r = _tiny(simple_model, uniform_conditions)
    C0 = simple_model.concentrations({"A": 1.0})
    params = simple_model.default_parameters()
    k = float(params[simple_model.param_index["A_to_B.k"]])
    expected = -5.0 * np.exp(-5.0 * k)
    r.solve(C0, (0.0, 5.0))  # compiles with the default reverse-mode adjoint

    # The clone (sensitivity builds it with with_adjoint) gets fresh caches.
    res = aquakin.sensitivity(r, C0, output_fn=out, t_span=(0.0, 5.0), diff=fwd)
    np.testing.assert_allclose(np.asarray(res.doutput_dparams), [expected], rtol=1e-4)

    # Reassigning the adjoint in place: the cache key includes the solver settings.
    r.adjoint = aquakin.forward_adjoint()
    J = jax.jacfwd(lambda p: r.solve(C0, (0.0, 5.0), params=p).C[-1, 0])(params)
    np.testing.assert_allclose(np.asarray(J), [expected], rtol=1e-4)


def test_traced_atol_bypasses_the_compile_cache(simple_model, uniform_conditions):
    """A solve whose ``atol`` is traced (here inside ``jax.jit``) has no
    concrete settings key, so its compiled solve is built fresh and not stored
    in the (shared) cache; it still gives the concrete reactor's result."""
    r = _tiny(simple_model, uniform_conditions)
    C0 = simple_model.concentrations({"A": 1.0})

    def final_A(atol):
        rr = copy.copy(r)  # shares r._jit_cache
        rr.atol = atol
        return rr.solve(C0, (0.0, 5.0)).C_named("A")[-1]

    traced = jax.jit(final_A)(r.atol)
    assert r._jit_cache == {}
    np.testing.assert_allclose(traced, r.solve(C0, (0.0, 5.0)).C_named("A")[-1], rtol=1e-8)
    assert len(r._jit_cache) == 1


def test_a_solve_over_a_new_time_span_reuses_the_compiled_solve(
    simple_model, uniform_conditions, xla_compiles
):
    """The time span is an argument of the compiled solve, not part of its key:
    after one solve, solves over (0, 2), (0, 1) and (1, 2) compile nothing and
    add no cache entry, and the solve over (0, 2) equals the one over (0, 1)
    continued from its final profile over (1, 2)."""
    r = _tiny(simple_model, uniform_conditions, settings=aquakin.SolverSettings(rtol=1e-10, atol=1e-12))
    C0 = simple_model.concentrations({"A": 1.0})
    # The same steps over (0, 0.5) and (0.5, 0.7) first, so the eager slicing and
    # the start from a full profile have run once too.
    r.solve(r.solve(C0, (0.0, 0.5)).profile[-1], (0.5, 0.7))
    xla_compiles.clear()
    whole = r.solve(C0, (0.0, 2.0)).profile
    first = r.solve(C0, (0.0, 1.0)).profile
    second = r.solve(first[-1], (1.0, 2.0)).profile
    assert xla_compiles == [] and len(r._jit_cache) == 1
    # Two adaptive solves at rtol = 1e-10 against one: two decades above it.
    np.testing.assert_allclose(second[-1], whole[-1], rtol=1e-8, atol=1e-12)


def test_construct_and_solve_inside_jit(simple_model, uniform_conditions):
    """The reactor can be built and solved inside ``jax.jit`` with the default
    ``fixed_mask`` and a traced scalar ``atol`` (issue #631), matching the
    eager result."""
    C0 = simple_model.concentrations({"A": 1.0})
    ki = simple_model.param_index["A_to_B.k"]

    def final_A(k, atol=None):
        p = simple_model.default_parameters().at[ki].set(k)
        return _tiny(simple_model, uniform_conditions, settings=aquakin.SolverSettings(atol=atol)).solve(C0, (0.0, 5.0), params=p).C_named("A")[-1]

    eager = final_A(0.1)
    np.testing.assert_allclose(jax.jit(final_A)(0.1), eager, rtol=1e-8)
    np.testing.assert_allclose(
        jax.jit(final_A)(0.1, 1e-10), final_A(0.1, 1e-10), rtol=1e-8
    )


def test_default_fixed_mask_check_inside_jit(simple_model, uniform_conditions):
    # The reactive-particulate check runs on concrete values, so it still warns
    # when the reactor is built under jax.jit from a concrete mask. A mask
    # computed inside the jitted function is traced and the check is skipped.
    C0 = simple_model.concentrations({"A": 1.0})
    mask = np.array([True, False])

    def build(x):
        _tiny(simple_model, uniform_conditions, soluble_mask=mask)
        return x

    with pytest.warns(UserWarning, match="reactive particulate"):
        jax.jit(build)(1.0)

    def solve_traced_mask(x):
        traced = jnp.array([True, False]) & (x > 0.0)
        r = _tiny(simple_model, uniform_conditions, soluble_mask=traced)
        return r.solve(C0, (0.0, 1.0)).C_named("A")[-1]

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        out = jax.jit(solve_traced_mask)(1.0)
    assert np.isfinite(float(out))


def test_dtmax_warns_when_time_unit_rescales(simple_model, uniform_conditions):
    """``dtmax`` caps the step in native time while ``time_unit`` rescales
    t_span / t_eval, so setting both is flagged, as ``BatchReactor.solve`` does."""
    r = _tiny(
        simple_model,
        uniform_conditions,
        settings=aquakin.SolverSettings(integrator=aquakin.IntegratorConfig(dtmax=0.1)),
    )
    # simple_model is in seconds; requesting minutes rescales the times.
    with pytest.warns(UserWarning, match=r"dtmax=0\.1 is in the native time unit \('s'\)"):
        r.solve(jnp.array([1.0, 0.0]), t_span=(0.0, 0.01), time_unit="min")
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # native units: nothing to flag
        r.solve(jnp.array([1.0, 0.0]), t_span=(0.0, 0.6))


def test_an_atol_set_after_construction_is_tiled_over_the_layers(simple_model, uniform_conditions):
    """A per-species ``atol`` set on a built biofilm reactor is resolved to its
    ``(n_layers + 1, n_species)`` state as one given at construction is, and a
    later ``rtol`` change leaves it as set (issue #1486)."""
    r = _tiny(simple_model, uniform_conditions)
    r.atol = [1e-9, 2e-9]
    r.rtol = 1e-3
    np.testing.assert_array_equal(r.atol, np.tile([1e-9, 2e-9], (3, 1)))
