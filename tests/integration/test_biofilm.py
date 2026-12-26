"""Integration tests for the layered biofilm reactor (diffusion--reaction).

Uses only the toy two-species decay fixture (A -> B). The biofilm reactor adds
1-D diffusion and a bulk boundary layer on top of the per-compartment chemistry,
so these check the transport operator (conservation, the well-mixed limit, and
diffusion limitation) and that gradients flow through the layered solve.
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from tests.finite_difference import central_fd
from tests.helpers import per_day

# Each test compiles its own stiff layered solve, most in under 5 s, so most run
# in the fast tier. The four marked ``slow`` (the merge-to-main suite) cost more,
# and what they check is also exercised on the PR gate by
# tests/unit/test_biofilm_fast.py.


def _reactor(net, cond, **kw):
    """A biofilm on the seconds-clock fixture, its transport settings given per
    second (m2/s, 1/s) as the decay rate is, and converted to the per-day
    settings the reactor takes."""
    defaults = dict(
        n_layers=6, thickness=8e-4, area_per_volume=50.0,
        diffusivity=1e-4, boundary_layer=1e-4,
    )
    defaults.update(kw)
    return aquakin.BiofilmReactor(net, cond, **per_day(defaults))


def test_pure_diffusion_conserves_and_equilibrates(simple_model, uniform_conditions):
    # With the reaction switched off (k=0), diffusion alone must conserve the
    # volume-weighted total and relax every compartment to a common value.
    r = _reactor(simple_model, uniform_conditions, diffusivity=1e-3)
    p = simple_model.parameter_values({"A_to_B.k": 0.0})
    n_comp = r.n_layers + 1
    # bulk full of A, biofilm empty.
    y0 = jnp.zeros((n_comp, simple_model.n_species))
    y0 = y0.at[0, simple_model.species_index["A"]].set(1.0)
    sol = r.solve(y0, params=p, t_span=(0.0, 2.0))
    final = np.asarray(sol.profile[-1])  # (n_comp, n_species)
    a = final[:, simple_model.species_index["A"]]
    # all compartments equal at steady state
    assert np.ptp(a) < 1e-4
    # volume-weighted A conserved: bulk weight 1/A_V, each layer weight dz
    dz = r.thickness / r.n_layers
    w = np.array([1.0 / r.area_per_volume] + [dz] * r.n_layers)
    total0 = (1.0 / r.area_per_volume) * 1.0
    total1 = float(np.sum(w * a))
    assert total1 == pytest.approx(total0, rel=1e-4)


def test_boundary_diffusivity_sets_transfer_and_defaults(simple_model, uniform_conditions):
    # The external boundary layer is liquid: its mass-transfer coefficient k_L
    # must come from the supplied (free-water) boundary diffusivity, not the
    # density-reduced in-biofilm value. Passing it equal to ``diffusivity``
    # reproduces the default (None) behaviour; a larger value speeds bulk<->film
    # exchange.
    d_film = 1e-4
    r_default = _reactor(simple_model, uniform_conditions, diffusivity=d_film)
    r_equal = _reactor(simple_model, uniform_conditions, diffusivity=d_film, boundary_diffusivity=d_film)
    r_fast = _reactor(simple_model, uniform_conditions, diffusivity=d_film, boundary_diffusivity=10 * d_film)
    # k_L = D_bl / boundary_layer, applied to solubles only.
    sidx = simple_model.species_index["A"]  # A is soluble in the toy model
    assert float(r_default._kL[sidx]) == pytest.approx(float(r_equal._kL[sidx]))
    assert float(r_fast._kL[sidx]) == pytest.approx(10 * float(r_default._kL[sidx]))

    # A faster boundary layer equilibrates the bulk with the film sooner. Bulk
    # full, film empty, reaction off: the bulk drains faster with the larger k_L.
    p = simple_model.parameter_values({"A_to_B.k": 0.0})
    n_comp = r_default.n_layers + 1
    y0 = jnp.zeros((n_comp, simple_model.n_species)).at[0, sidx].set(1.0)
    bulk_default = float(r_default.solve(y0, params=p, t_span=(0.0, 0.5)).C_named("A")[-1])
    bulk_fast = float(r_fast.solve(y0, params=p, t_span=(0.0, 0.5)).C_named("A")[-1])
    assert bulk_fast < bulk_default


def test_reactive_particulate_evolves_and_conserves(simple_model, uniform_conditions):
    # A reactive particulate does not diffuse (soluble_mask False) but must still
    # react (fixed_mask False) -- the two roles are decoupled. Freezing such a
    # species (the old default) turns it into a non-depleting source/sink and
    # breaks mass balance. Here B is made a non-diffusing reactive product of
    # A -> B; with B reactive it accumulates, frozen it cannot.
    ia, ib = simple_model.species_index["A"], simple_model.species_index["B"]
    soluble = jnp.array([True, False])  # A diffuses, B does not
    p = simple_model.default_parameters()  # A_to_B.k > 0
    n_comp = 5
    y0 = jnp.zeros((n_comp, simple_model.n_species)).at[:, ia].set(1.0)

    reactive = _reactor(simple_model, uniform_conditions, n_layers=n_comp - 1,
                        soluble_mask=soluble, fixed_mask=jnp.array([False, False]))
    frozen = _reactor(simple_model, uniform_conditions, n_layers=n_comp - 1,
                      soluble_mask=soluble, fixed_mask=jnp.array([False, True]))
    sr = reactive.solve(y0, params=p, t_span=(0.0, 1.0))
    sf = frozen.solve(y0, params=p, t_span=(0.0, 1.0))
    # Reactive B grows from zero; frozen B stays put.
    assert float(sr.profile[-1, 0, ib]) > 0.05
    assert float(sf.profile[-1, 0, ib]) == pytest.approx(0.0, abs=1e-12)
    # A -> B is 1:1, so the volume-weighted total A+B is conserved when B reacts.
    dz = reactive.thickness / reactive.n_layers
    w = np.array([1.0 / reactive.area_per_volume] + [dz] * reactive.n_layers)
    tot0 = float(np.sum(w * np.asarray(y0[:, ia] + y0[:, ib])))  # from the IC
    tot1 = float(np.sum(w * (np.asarray(sr.profile[-1, :, ia])
                             + np.asarray(sr.profile[-1, :, ib]))))
    assert tot1 == pytest.approx(tot0, rel=1e-5)


def test_default_fixed_mask_warns_on_reactive_particulate(simple_model, uniform_conditions):
    # The toy model A -> B; mark B a (reactive) particulate via soluble_mask.
    # The DEFAULT fixed_mask freezes every particulate, which would silently turn
    # the reactive B into a non-depleting sink -> the reactor must warn. An
    # explicit fixed_mask is a deliberate choice and must NOT warn.
    #
    # B is ONLY produced (A -> B, B never consumed) -- the same stoichiometric
    # shape as a precipitation sink like X_FeS. The detector must use "any nonzero
    # stoichiometry", NOT "appears with both signs": a both-signs test would miss
    # B (and FeS) and fail to warn about the exact mass-balance break this guards.
    # This test therefore locks the any-nonzero choice in.
    soluble = jnp.array([True, False])  # A diffuses, B is particulate
    with pytest.warns(UserWarning, match="reactive particulate"):
        _reactor(simple_model, uniform_conditions, soluble_mask=soluble)  # fixed_mask defaulted
    import warnings as _w
    with _w.catch_warnings():
        _w.simplefilter("error")  # any warning would raise
        _reactor(simple_model, uniform_conditions, soluble_mask=soluble,
                 fixed_mask=jnp.array([False, False]))  # explicit -> no warning


def test_solve_validates_c0_and_params_shape(simple_model, uniform_conditions):
    # The shared _coerce_y0 / _check_params helpers must reject a wrong-shaped
    # C0 or params uniformly across the solve paths.
    r = _reactor(simple_model, uniform_conditions)
    p = simple_model.default_parameters()
    bad_C0 = jnp.zeros(simple_model.n_species + 1)
    with pytest.raises(ValueError, match="C0 has shape"):
        r.solve(bad_C0, params=p, t_span=(0.0, 1.0))
    with pytest.raises(ValueError, match="params has shape"):
        r.solve(jnp.zeros(simple_model.n_species), params=jnp.zeros(simple_model.n_params + 1), t_span=(0.0, 1.0))
    # Both the (n,) and (n_layers+1, n) C0 shapes are accepted.
    n_comp = r.n_layers + 1
    sol_flat = r.solve(jnp.zeros(simple_model.n_species), params=p, t_span=(0.0, 0.5))
    sol_prof = r.solve(jnp.zeros((n_comp, simple_model.n_species)), params=p, t_span=(0.0, 0.5))
    assert sol_flat.profile.shape[1:] == (n_comp, simple_model.n_species)
    assert sol_prof.profile.shape[1:] == (n_comp, simple_model.n_species)


def test_solve_validates_t_eval(simple_model, uniform_conditions):
    # Diffrax silently returns NaN for save times outside the span; the solve
    # must reject them up front (same guarantee as BatchReactor) rather than
    # produce a silently-corrupt BiofilmSolution.
    r = _reactor(simple_model, uniform_conditions)
    C0 = jnp.array([1.0, 0.0])
    p = simple_model.default_parameters()
    with pytest.raises(ValueError, match="within t_span"):
        r.solve(C0, params=p, t_span=(0.0, 1.0), t_eval=jnp.array([0.0, 2.0]))
    with pytest.raises(ValueError, match="ascending"):
        r.solve(C0, params=p, t_span=(0.0, 1.0), t_eval=jnp.array([0.5, 0.2]))
    # solve_sensitivity guards too.
    with pytest.raises(ValueError, match="within t_span"):
        r.solve_sensitivity(
            C0, params=p, t_span=(0.0, 1.0), t_eval=jnp.array([0.0, 5.0]),
            sens_params=[0],
        )


def test_max_steps_is_enforced(simple_model, uniform_conditions):
    # ``max_steps`` is a construction-time attribute threaded into BOTH solve
    # paths (with and without t_eval). A budget far too small for the adaptive
    # solve makes it fail; the generous default completes finite. (This also
    # guards the no-t_eval path, where the knob was once silently dropped.)
    C0 = jnp.array([1.0, 0.0])
    p = simple_model.default_parameters()
    assert _reactor(
        simple_model, uniform_conditions,
        settings=aquakin.SolverSettings(integrator=aquakin.IntegratorConfig(max_steps=7)),
    ).max_steps == 7

    r_tight = _reactor(simple_model, uniform_conditions, settings=aquakin.SolverSettings(
        integrator=aquakin.IntegratorConfig(max_steps=4),
    ))
    with pytest.raises(RuntimeError, match=r"hit its integrator step budget \(max_steps=4\)"):
        r_tight.solve(C0, params=p, t_span=(0.0, 5.0))     # no t_eval path

    sol = _reactor(
        simple_model, uniform_conditions,
        settings=aquakin.SolverSettings(integrator=aquakin.IntegratorConfig(max_steps=100_000)),
    ).solve(C0, params=p, t_span=(0.0, 5.0))
    assert np.all(np.isfinite(np.asarray(sol.C)))


def test_attachment_detachment_conserve_particulate(simple_model, uniform_conditions):
    # Attachment (bulk -> surface) and detachment (layers -> bulk) are pure
    # transport: with the reaction off they must conserve the volume-weighted
    # total of the particulate they move. B is the particulate here.
    ib = simple_model.species_index["B"]
    soluble = jnp.array([True, False])      # A diffuses, B is particulate
    pmask = jnp.array([False, True])        # move/transport B
    p = simple_model.parameter_values({"A_to_B.k": 0.0})
    n_comp = 1 + 5

    def total_B(sol):
        dz = r.thickness / r.n_layers
        w = np.array([1.0 / r.area_per_volume] + [dz] * r.n_layers)
        return float(np.sum(w * np.asarray(sol.profile[-1, :, ib])))

    for kw in (dict(k_att=2.0, attach_mask=pmask),
               dict(k_det=2.0, detach_mask=pmask)):
        r = _reactor(simple_model, uniform_conditions, n_layers=5, soluble_mask=soluble,
                     fixed_mask=jnp.array([False, False]), **kw)
        # start with B only in the bulk (attachment) or only in the film (detach)
        y0 = jnp.zeros((n_comp, simple_model.n_species))
        if "k_att" in kw:
            y0 = y0.at[0, ib].set(1.0)
        else:
            y0 = y0.at[1:, ib].set(1.0)
        sol = r.solve(y0, params=p, t_span=(0.0, 0.5))
        tot0 = (1.0 / r.area_per_volume) * 1.0 if "k_att" in kw else \
            (r.thickness / r.n_layers) * r.n_layers * 1.0
        assert total_B(sol) == pytest.approx(tot0, rel=1e-5)
        # and transport actually happened: the source compartment lost B (the bulk
        # for attachment, the layers for detachment -- the destination's *concen-
        # tration* is volume-diluted, so check the source, which is unambiguous).
        if "k_att" in kw:
            assert float(np.asarray(sol.profile[-1, 0, ib])) < 0.95   # bulk drained
        else:
            assert float(np.asarray(sol.profile[-1, 1:, ib]).max()) < 0.95  # film drained


def test_density_cap_throttles_growth(simple_model, uniform_conditions):
    # With a max-density cap, growth A->B cannot push the capped species past
    # the packing limit of a layer. Cap B at rho with packing 1.0 so the ceiling
    # is rho; B does not diffuse, so each compartment's B is its own growth.
    # Uncapped, A->B runs to A_0 = 1; capped, a layer's B saturates at rho.
    # The bulk liquid has no packing limit, so its B runs to A_0 (the cap used
    # to throttle the bulk too).
    ib = simple_model.species_index["B"]
    rho = 0.3
    maxd = jnp.array([jnp.inf, rho])        # cap B only
    r = _reactor(simple_model, uniform_conditions, n_layers=3, max_density=maxd,
                 packing_fraction=1.0, soluble_mask=np.array([True, False]),
                 fixed_mask=np.array([False, False]))
    C0 = jnp.array([1.0, 0.0])              # all A; A->B
    sol = r.solve(C0, params=simple_model.default_parameters(), t_span=(0.0, 50.0))
    b_final = np.asarray(sol.profile[-1, :, ib])
    assert np.all(b_final[1:] <= rho + 1e-6)    # no layer exceeds the cap
    assert np.max(b_final[1:]) > 0.5 * rho      # but each fills toward it
    assert b_final[0] > 0.9                     # the bulk is not capped


def test_density_cap_leaves_the_bulk_rate_alone(simple_model, uniform_conditions):
    # A bulk holding a lot of the capped species reacts at its plain rate k*A:
    # the space-availability throttle is the film's, not the liquid's.
    # Every compartment alike, so nothing diffuses and each row is its reaction.
    p = simple_model.default_parameters()
    y = jnp.tile(jnp.array([1.0, 3000.0]), (5, 1))
    kw = dict(n_layers=4, thickness=5e-4, area_per_volume=50.0,
              soluble_mask=np.array([True, False]), fixed_mask=np.array([False, False]))
    capped = _reactor(simple_model, uniform_conditions, max_density=25000.0, **kw)
    d = np.asarray(capped._make_rhs(uniform_conditions.fields, p)(0.0, y, p))
    k = float(p[simple_model.param_index["A_to_B.k"]])
    assert d[0, 0] == pytest.approx(-k, rel=1e-12)
    # A layer is throttled by its solid fraction, (1 + 3000)/25000 of a 0.8 packing
    # (the scalar cap covers both species).
    space = 1.0 - (1.0 + 3000.0) / 25000.0 / 0.8
    assert d[1:, 0] == pytest.approx(np.full(4, -space * k), rel=1e-12)


def test_well_mixed_limit_matches_batch(simple_model, uniform_conditions):
    # Started uniform with a uniform reaction, every compartment stays identical
    # and transport is zero, so the bulk must follow the batch first-order decay.
    r = _reactor(simple_model, uniform_conditions)
    batch = aquakin.BatchReactor(simple_model, uniform_conditions)
    C0 = jnp.array([1.0, 0.0])  # A, B
    p = simple_model.default_parameters()
    t_eval = jnp.linspace(0.0, 5.0, 11)
    bio = r.solve(C0, params=p, t_span=(0.0, 5.0), t_eval=t_eval)  # uniform IC broadcast
    bat = batch.solve(C0, params=p, t_span=(0.0, 5.0), t_eval=t_eval)
    assert np.allclose(np.asarray(bio.C_named("A")), np.asarray(bat.C_named("A")),
                       rtol=1e-5, atol=1e-7)


def test_diffusion_limitation_starves_deep_layers(simple_model, uniform_conditions):
    # Bulk starts full, biofilm empty, reaction on. With fast diffusion A
    # penetrates and fills the deepest layer; with slow diffusion it is consumed
    # in the outer layers before reaching the wall, so the deepest layer stays
    # starved. This depth dependence is the whole point of resolving the biofilm.
    p = simple_model.default_parameters()  # slow reaction (k=0.1): bulk stays ~full
    n_comp = 7
    y0 = jnp.zeros((n_comp, simple_model.n_species)).at[0, simple_model.species_index["A"]].set(1.0)
    fast = _reactor(simple_model, uniform_conditions, diffusivity=1e-3)
    slow = _reactor(simple_model, uniform_conditions, diffusivity=1e-6)
    # Short time: fast diffusion (timescale L^2/D ~ 6e-4 d) fills the deepest
    # layer; slow diffusion (timescale ~0.6 d) has barely penetrated.
    deep_fast = float(fast.solve(y0, params=p, t_span=(0.0, 0.1)).profile_named("A")[-1, -1])
    deep_slow = float(slow.solve(y0, params=p, t_span=(0.0, 0.1)).profile_named("A")[-1, -1])
    assert deep_fast > deep_slow + 0.3


def test_phase_mask_confines_reaction_to_biofilm(simple_model, uniform_conditions):
    # With A_to_B marked biofilm-only, the bulk compartment has no reaction, so
    # the (large) bulk A pool falls only by diffusion into the (small) reacting
    # biofilm -- much slower than when the reaction also runs in the bulk. And
    # bulk B is then produced only in the layers, so it lags.
    p = simple_model.default_parameters()
    C0 = jnp.array([1.0, 0.0])  # uniform A everywhere
    everywhere = _reactor(simple_model, uniform_conditions)                       # runs in every compartment
    film_only = _reactor(simple_model, uniform_conditions, biofilm_reactions=["A_to_B"])
    se = everywhere.solve(C0, params=p, t_span=(0.0, 2.0))
    sf = film_only.solve(C0, params=p, t_span=(0.0, 2.0))
    assert float(sf.C_named("A")[-1]) > float(se.C_named("A")[-1]) + 1e-2
    assert float(sf.C_named("B")[-1]) < float(se.C_named("B")[-1])


def test_unknown_biofilm_reaction_name_raises(simple_model, uniform_conditions):
    with pytest.raises(ValueError, match="Unknown biofilm reaction"):
        _reactor(simple_model, uniform_conditions, biofilm_reactions=["not_a_reaction"])


def test_solution_shapes_and_named_accessors(simple_model, uniform_conditions):
    r = _reactor(simple_model, uniform_conditions)
    p = simple_model.default_parameters()
    t_eval = jnp.linspace(0.0, 1.0, 5)
    sol = r.solve(jnp.array([1.0, 0.0]), params=p, t_span=(0.0, 1.0), t_eval=t_eval)
    assert sol.C.shape == (5, simple_model.n_species)               # bulk trajectory
    assert sol.profile.shape == (5, r.n_layers + 1, simple_model.n_species)
    assert sol.depth.shape == (r.n_layers,)
    assert sol.profile_named("A").shape == (5, r.n_layers + 1)
    # bulk is compartment 0 of the profile
    assert np.allclose(np.asarray(sol.C), np.asarray(sol.profile[:, 0, :]))


def test_reverse_mode_grad_through_a_small_layered_solve(simple_model, uniform_conditions):
    """The fast tier's check of reverse-mode AD through the layered solve (the
    six-layer test below is slow): ``jax.grad`` of the final bulk A in the decay
    constant, on a three-layer film, matches a central finite difference
    (relative step 1e-4). They agree to about 1e-7 at the default
    ``rtol = 1e-6``."""
    r = _reactor(simple_model, uniform_conditions, n_layers=3)
    ki = simple_model.param_index["A_to_B.k"]
    y0 = jnp.zeros((4, simple_model.n_species)).at[0, simple_model.species_index["A"]].set(1.0)

    def final_bulk_A(k):
        p = simple_model.default_parameters().at[ki].set(k)
        return r.solve(y0, params=p, t_span=(0.0, 1.0)).C_named("A")[-1]

    g = float(jax.grad(final_bulk_A)(0.1))
    fd = central_fd(lambda k: final_bulk_A(k[0]), jnp.asarray([0.1]), 0)
    assert g == pytest.approx(fd, rel=1e-5, abs=0.0)


@pytest.mark.slow
def test_grad_flows_through_layered_solve(simple_model, uniform_conditions):
    # jax.grad through the diffusion-reaction solve matches a central
    # finite difference of the same loss.
    r = _reactor(simple_model, uniform_conditions)
    ki = simple_model.param_index["A_to_B.k"]
    n_comp = r.n_layers + 1
    y0 = jnp.zeros((n_comp, simple_model.n_species)).at[0, simple_model.species_index["A"]].set(1.0)

    def final_bulk_A(k):
        p = simple_model.default_parameters().at[ki].set(k)
        return r.solve(y0, params=p, t_span=(0.0, 1.0)).C_named("A")[-1]

    g = jax.grad(final_bulk_A)(0.1)
    assert np.isfinite(float(g))
    # more decay with larger k -> final bulk A decreases
    assert float(g) < 0.0
    fd = central_fd(lambda k: final_bulk_A(k[0]), jnp.asarray([0.1]), 0)
    assert float(g) == pytest.approx(fd, rel=1e-4)


# --- steady_state() root-find ------------------------------------------------

def _fed_reactor(net, cond, **kw):
    """A biofilm with a continuous bulk feed of A, so the bulk has a unique
    feed-driven steady state (steady_state needs the feed to drive the bulk --
    it does not work with clamp_bulk or held-fixed species)."""
    feed = jnp.zeros(net.n_species).at[net.species_index["A"]].set(1.0)
    return _reactor(net, cond, n_layers=4, feed=feed, dilution_rate=2.0, **kw)


@pytest.mark.slow
def test_steady_state_converges_to_a_fixed_point(simple_model, uniform_conditions):
    """steady_state finds y* with RHS(y*) = 0: a short forward solve started from
    the returned profile does not move it. The bulk sits at its feed-driven
    value, and the gradient through the implicit-function-theorem adjoint
    matches a central finite difference."""
    r = _fed_reactor(simple_model, uniform_conditions)
    p = simple_model.default_parameters()
    n_comp = r.n_layers + 1
    C0 = jnp.full((n_comp, simple_model.n_species), 0.5)

    ss = r.steady_state(C0, p, warmup=5.0, rtol=1e-9)
    prof = ss.profile[-1]
    # A fixed point of the dynamics: advancing it barely changes it.
    advanced = r.solve(prof, params=p, t_span=(0.0, 0.5)).profile[-1]
    assert float(jnp.max(jnp.abs(advanced - prof))) < 1e-8
    # The bulk equilibrates near the feed (dilution >> the slow decay loss).
    assert 0.9 < float(prof[0, simple_model.species_index["A"]]) < 1.0

    # Differentiable w.r.t. a rate constant via the implicit-function-theorem
    # adjoint of the pseudo-transient steady state.
    # The loss is the A profile alone: A -> B conserves A + B, which the feed
    # fixes in every compartment, so the whole-profile sum does not depend on k
    # and its gradient is 0 whatever the adjoint does.
    def loss(k):
        pk = p.at[simple_model.param_index["A_to_B.k"]].set(k)
        return jnp.sum(r.steady_state(C0, pk, warmup=5.0).profile[-1][:, simple_model.species_index["A"]])

    k0 = float(p[simple_model.param_index["A_to_B.k"]])
    g = jax.grad(loss)(k0)
    assert np.isfinite(float(g))
    assert float(g) < 0.0  # faster decay leaves less A at steady state
    # The difference quotient converges (to 1e-9 over steps 1e-5..1e-3) to
    # within ~1e-6 of the IFT gradient, the root tolerance of the steady state.
    fd = central_fd(lambda k: loss(k[0]), jnp.asarray([k0]), 0)
    assert float(g) == pytest.approx(fd, rel=1e-4)


def test_a_stalled_steady_state_warns_and_is_not_steady(simple_model, uniform_conditions):
    """The failure mode: given too few iterations (or a poor seed) the solver
    returns the last iterate rather than raising. Here a 1-iteration solve from a
    far seed does not reach the fixed point: it warns, and the returned profile
    is demonstrably not steady -- advancing it moves it substantially."""
    r = _fed_reactor(simple_model, uniform_conditions)
    p = simple_model.default_parameters()
    n_comp = r.n_layers + 1
    far_seed = jnp.full((n_comp, simple_model.n_species), 0.01)   # far from the fed state

    with pytest.warns(RuntimeWarning, match=r"did not converge: 1 iterations"):
        stalled = r.steady_state(far_seed, p, warmup=0.0, newton_steps=1).profile[-1]
    advanced = r.solve(stalled, params=p, t_span=(0.0, 0.5)).profile[-1]
    # NOT a fixed point: the under-iterated result still evolves a lot.
    assert float(jnp.max(jnp.abs(advanced - stalled))) > 0.1


def test_steady_state_reports_whether_it_converged(simple_model, uniform_conditions):
    """As ``Plant.steady_state`` does, the result says whether the PTC
    iteration reached ``rtol``, with its iteration count and final scaled
    residual, so the stalled result above is distinguishable from a steady one."""
    r = _fed_reactor(simple_model, uniform_conditions)
    p = simple_model.default_parameters()
    n_comp = r.n_layers + 1

    with pytest.warns(RuntimeWarning, match=r"did not converge"):
        stalled = r.steady_state(
            jnp.full((n_comp, simple_model.n_species), 0.01), p, warmup=0.0, newton_steps=1
        )
    assert stalled.converged is False
    assert stalled.iterations == 1
    assert stalled.residual > 1e-9

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)  # a converged run does not warn
        steady = r.steady_state(jnp.full((n_comp, simple_model.n_species), 0.5), p, warmup=5.0, rtol=1e-9)
    assert steady.converged is True
    assert 1 <= steady.iterations < 200
    assert steady.residual <= 1e-9


def test_steady_state_convergence_flag_is_a_traced_value_under_jit(simple_model, uniform_conditions):
    """Under an outer ``jit`` the diagnostics cannot be read as Python values;
    they come back traced, and agree with the eager result."""
    r = _fed_reactor(simple_model, uniform_conditions)
    p = simple_model.default_parameters()
    seed = jnp.full((r.n_layers + 1, simple_model.n_species), 0.01)

    def run(params):
        sol = r.steady_state(seed, params, warmup=0.0, newton_steps=1)
        return sol.converged, sol.iterations, sol.residual

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)  # no warning from a traced run
        converged, iterations, residual = jax.jit(run)(p)
    with pytest.warns(RuntimeWarning, match=r"did not converge"):
        eager = r.steady_state(seed, p, warmup=0.0, newton_steps=1)
    assert not bool(converged) and int(iterations) == 1
    assert float(residual) == pytest.approx(eager.residual, rel=1e-12)


def test_a_solve_result_carries_no_convergence_verdict(simple_model, uniform_conditions):
    """The steady-state diagnostics belong to ``steady_state``; a time
    integration leaves them unset rather than claiming a verdict."""
    r = _fed_reactor(simple_model, uniform_conditions)
    sol = r.solve(jnp.full((r.n_layers + 1, simple_model.n_species), 0.5), t_span=(0.0, 0.1))
    assert sol.converged is None and sol.iterations is None and sol.residual is None


def test_64bit_precision_enabled():
    import jax
    assert jax.config.x64_enabled


@pytest.mark.slow  # ~35 s: three eager PTC solves of the layered biofilm and one IFT gradient
def test_steady_state_gradient_reaches_a_condition_field(math_functions_model):
    """The steady bulk's derivative with respect to the depth condition ``z``
    (which attenuates the photolysis of A) matches a central difference (step
    1e-5); it was exactly 0 when the fields were closed over."""
    net = math_functions_model
    feed = jnp.zeros(net.n_species).at[net.species_index["A"]].set(1.0)

    r = _reactor(
        net, aquakin.SpatialConditions.uniform(z=0.25, T=293.15), n_layers=2, feed=feed,
        dilution_rate=2.0,
    )
    C0 = jnp.full((3, net.n_species), 0.5)

    def bulk_A(z):
        cond = aquakin.SpatialConditions.uniform(z=z, T=293.15)
        return r.steady_state(
            C0, net.default_parameters(), conditions=cond, warmup=0.0, rtol=1e-12
        ).C[0, 0]

    h = 1e-5
    fd = (float(bulk_A(0.25 + h)) - float(bulk_A(0.25 - h))) / (2 * h)
    assert abs(fd) > 1e-3  # z does move the bulk, so a zero gradient would fail
    assert float(jax.grad(bulk_A)(0.25)) == pytest.approx(fd, rel=1e-5)


def test_steady_state_non_convergence_under_grad_warns(simple_model, uniform_conditions):
    """Under ``jax.grad`` the diagnostics carry tangents but have concrete values,
    so a stalled run warns and reports as an eager one does, through the report
    the axial-flow reactors share."""
    r = _fed_reactor(simple_model, uniform_conditions)
    seed = jnp.full((r.n_layers + 1, simple_model.n_species), 0.01)
    seen = {}

    def loss(params):
        sol = r.steady_state(seed, params, warmup=0.0, newton_steps=1)
        seen.update(converged=sol.converged, iterations=sol.iterations)
        return sol.profile[-1][0, 0]

    with pytest.warns(RuntimeWarning, match=r"BiofilmReactor.steady_state did not converge: 1 iterations"):
        jax.grad(loss)(simple_model.default_parameters())
    assert seen == {"converged": False, "iterations": 1}
