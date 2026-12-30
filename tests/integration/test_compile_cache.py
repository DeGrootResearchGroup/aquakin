"""Compiled-solver caching: load_model, cross-instance reactor cache, plant cache.

Compiling a stiff solve (trace + lower + XLA) dominates its cost; the run is
comparatively free. These tests check the caching that avoids recompiling an
identical solve -- and, crucially, that it never changes results and is bypassed
safely under tracing.
"""

import gc
import weakref

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.integrate import _cache, _common, trace_release
from tests.conftest import FIXTURES

# ----- load_model caching -----------------------------------------------


def test_load_model_returns_cached_object():
    a = aquakin.load_model("asm1")
    b = aquakin.load_model("asm1")
    assert a is b  # same object -> stable id for the solver cache


def test_clear_model_cache_forces_reload(restored_model_cache):
    from aquakin.schema.loader import clear_model_cache

    a = aquakin.load_model("asm1")
    clear_model_cache()
    b = aquakin.load_model("asm1")
    assert a is not b
    assert aquakin.load_model("asm1") is b  # the new object is cached in turn


# ----- Cross-instance reactor solver cache --------------------------------


def _batch(net):
    cond = aquakin.SpatialConditions.uniform(1, T=293.15)
    return aquakin.BatchReactor(net, cond)


def test_fresh_reactors_share_one_compiled_solver(simple_model):
    """Two fresh reactors for the same model + settings + signature reuse a
    single compiled solve (no second compile entry), with identical results."""
    net = simple_model
    C0, p = net.default_concentrations(), net.default_parameters()
    t_eval = jnp.array([1.0])

    s1 = _batch(net).solve(C0, (0.0, 1.0), t_eval, params=p)
    n_after_first = len(_common._SOLVER_CACHE)
    s2 = _batch(net).solve(C0, (0.0, 1.0), t_eval, params=p)  # fresh reactor, same key
    assert len(_common._SOLVER_CACHE) == n_after_first  # reused, no new compile
    assert np.allclose(np.asarray(s1.C), np.asarray(s2.C))


def test_a_loop_over_reactor_settings_keeps_at_most_solver_limit_programs(
    simple_model, monkeypatch, xla_compiles
):
    """Each tolerance compiles its own solve; without a limit such a loop runs the
    process out of memory maps. The most recently used are kept, so a reactor in
    use beside the loop does not compile again."""
    monkeypatch.setattr(_cache, "_SOLVER_CACHE", {})
    monkeypatch.setattr(_cache, "SOLVER_LIMIT", 2)
    monkeypatch.setattr(trace_release, "_added", 0)
    C0 = simple_model.default_concentrations()

    def solve(rtol):
        settings = aquakin.SolverSettings(rtol=rtol)
        reactor = aquakin.BatchReactor(
            simple_model, conditions=aquakin.SpatialConditions.uniform(1, T=293.15), settings=settings
        )
        return reactor.solve(C0, (0.0, 1.0)).C

    in_use = solve(1e-6)
    for rtol in (1e-7, 1e-8, 1e-9):
        solve(rtol)
        xla_compiles.clear()
        np.testing.assert_array_equal(solve(1e-6), in_use)
        assert xla_compiles == []
        assert len(_cache._SOLVER_CACHE) <= 2

    assert trace_release._added == 4  # one program each, however often it is used


def test_a_solve_over_a_new_time_span_compiles_nothing(simple_model, xla_compiles):
    """The time span is an argument of the compiled solve, not part of its key:
    once a reactor has solved with and without a ``t_eval`` of a shape, solves
    over other spans compile nothing, and each is the closed form
    ``A(t) = exp(-k (t - t0))`` from ``A(t0) = 1``."""
    reactor = aquakin.BatchReactor(
        simple_model,
        aquakin.SpatialConditions.uniform(1, T=293.15),
        settings=aquakin.SolverSettings(rtol=1e-10, atol=1e-12),
    )
    C0, p = jnp.asarray([1.0, 0.0]), simple_model.default_parameters()
    k = float(p[0])

    def final_and_trajectory(t0, t1):
        end = reactor.solve(C0, (t0, t1), params=p).C
        mid = reactor.solve(C0, (t0, t1), jnp.asarray([0.5 * (t0 + t1), t1]), params=p).C
        return np.asarray(end)[-1, 0], np.asarray(mid)[:, 0]

    final_and_trajectory(0.0, 1.0)
    xla_compiles.clear()
    for t0, t1 in ((0.0, 2.0), (0.5, 3.7)):
        end, mid = final_and_trajectory(t0, t1)
        # An adaptive solve at rtol = 1e-10: two decades above it.
        assert end == pytest.approx(np.exp(-k * (t1 - t0)), rel=1e-8)
        np.testing.assert_allclose(mid, np.exp(-k * np.asarray([0.5, 1.0]) * (t1 - t0)), rtol=1e-8)
    assert xla_compiles == []


def test_a_sensitivity_solve_over_a_new_time_span_compiles_nothing(simple_model, xla_compiles):
    """The forward-sensitivity solve takes its span at run time too: once a
    reactor has solved with and without a ``t_eval`` of a shape, sensitivities
    over other spans compile nothing, and each is the closed form
    ``dA/dk = -(t - t0) exp(-k (t - t0))``."""
    reactor = aquakin.BatchReactor(
        simple_model,
        aquakin.SpatialConditions.uniform(1, T=293.15),
        settings=aquakin.SolverSettings(rtol=1e-10, atol=1e-12),
    )
    C0, p = jnp.asarray([1.0, 0.0]), simple_model.default_parameters()
    k = float(p[0])

    def final_and_trajectory(t0, t1):
        def sens(t_eval):
            return reactor.solve_sensitivity(
                C0, (t0, t1), t_eval, params=p, sens_params=["A_to_B.k"]
            )[1]

        end = sens(None)
        mid = sens(jnp.asarray([0.5 * (t0 + t1), t1]))
        return float(np.asarray(end)[-1, 0, 0]), np.asarray(mid)[:, 0, 0]

    def closed_form(dt):
        return -dt * np.exp(-k * dt)

    final_and_trajectory(0.0, 1.0)
    xla_compiles.clear()
    for t0, t1 in ((0.0, 2.0), (0.5, 3.7)):
        end, mid = final_and_trajectory(t0, t1)
        # The step end points carry the solve's rtol = 1e-10 accuracy: two
        # decades above it. A save time inside a step is read from the dense
        # interpolant, which is less accurate (measured: 2.7e-8), so a decade
        # above that.
        assert end == pytest.approx(closed_form(t1 - t0), rel=1e-8)
        np.testing.assert_allclose(mid, closed_form(np.asarray([0.5, 1.0]) * (t1 - t0)), rtol=3e-7)
    assert xla_compiles == []


def test_different_settings_do_not_collide(simple_model):
    """A different tolerance is a different compile (no false cache hit): the
    loose and tight solves differ, and the tight one has the tight solve's
    accuracy against the closed form ``A(1) = exp(-k)``."""
    net = simple_model
    cond = aquakin.SpatialConditions.uniform(1, T=293.15)
    C0, p = net.default_concentrations(), net.default_parameters()
    s_loose = aquakin.BatchReactor(
        net,
        cond,
        settings=aquakin.SolverSettings(
            rtol=1e-4,
        ),
    ).solve(C0, (0.0, 1.0), params=p)
    s_tight = aquakin.BatchReactor(
        net,
        cond,
        settings=aquakin.SolverSettings(
            rtol=1e-9,
        ),
    ).solve(C0, (0.0, 1.0), params=p)
    A_loose = np.asarray(s_loose.C_named("A"))[-1]
    A_tight = np.asarray(s_tight.C_named("A"))[-1]
    exact = np.exp(-float(p[0]))
    # A false hit would hand the tight call the loose call's compiled solve.
    assert A_loose != A_tight
    # An adaptive solve at rtol = 1e-9: two decades above it.
    assert A_tight == pytest.approx(exact, rel=1e-7)


def test_each_compile_affecting_setting_keys_the_cache():
    """Every setting that changes the compiled solve -- rtol, atol, adjoint,
    dtmax, max_steps -- must produce a DISTINCT cache entry. A future edit that
    dropped one from ``settings_cache_key`` would otherwise be a silent
    wrong-result cache hit; here it surfaces as a failure. (The toy A->B model
    keeps the compiles cheap; the cache mechanism is model-agnostic.)"""
    # A model of its own, not the shared ``simple_model`` fixture: the cache is
    # keyed on model identity, so the default-settings keys checked last below
    # could already exist from another test's solve of the shared model.
    simple_model = aquakin.load_model_from_file(FIXTURES / "simple_model.yaml")

    cond = aquakin.SpatialConditions.uniform(1, T=293.15)
    C0 = jnp.asarray([1.0, 0.0])
    p = simple_model.default_parameters()
    R = aquakin.BatchReactor

    def adds_entry(reactor_a, reactor_b):
        # Warm A's key, then assert B introduces a NEW compiled entry.
        reactor_a.solve(C0, (0.0, 1.0), params=p)
        n = len(_common._SOLVER_CACHE)
        reactor_b.solve(C0, (0.0, 1.0), params=p)
        return len(_common._SOLVER_CACHE) > n

    # Distinctive values, so the keys cannot pre-exist from another test.
    S = aquakin.SolverSettings
    assert adds_entry(
        R(simple_model, cond, settings=S(rtol=3.3e-5)),
        R(simple_model, cond, settings=S(rtol=7.7e-5)),
    ), "rtol not in cache key"
    assert adds_entry(
        R(simple_model, cond, settings=S(atol=3.3e-7)),
        R(simple_model, cond, settings=S(atol=7.7e-7)),
    ), "atol not in cache key"
    assert adds_entry(
        R(
            simple_model,
            cond,
            settings=aquakin.SolverSettings(
                integrator=aquakin.IntegratorConfig(dtmax=0.37),
            ),
        ),
        R(
            simple_model,
            cond,
            settings=aquakin.SolverSettings(
                integrator=aquakin.IntegratorConfig(dtmax=0.19),
            ),
        ),
    ), "dtmax not in cache key"
    assert adds_entry(
        R(
            simple_model,
            cond,
            settings=aquakin.SolverSettings(integrator=aquakin.IntegratorConfig(max_steps=51_234)),
        ),
        R(
            simple_model,
            cond,
            settings=aquakin.SolverSettings(integrator=aquakin.IntegratorConfig(max_steps=61_234)),
        ),
    ), "max_steps not in cache key"
    # A custom differentiation config must not reuse the default reactor's
    # compiled solve.
    assert adds_entry(
        R(simple_model, cond),
        R(
            simple_model,
            cond,
            settings=aquakin.SolverSettings(
                diff=aquakin.DifferentiationConfig(mode="forward", method="through_solve"),
            ),
        ),
    ), "adjoint not in cache key"


def test_solver_cache_bypassed_under_tracing(simple_model):
    """A reactor whose ``atol`` is traced (built inside a jitted loss) cannot
    form a cache key, so its solve bypasses the cache: the traced gradient adds
    no cache entry, and it is the closed form ``dA(t)/dk = -t A0 exp(-k t)``."""
    cond = aquakin.SpatialConditions.uniform(1, T=293.15)
    C0 = jnp.asarray([1.0, 0.0])
    p = simple_model.default_parameters()

    def loss(params, atol):
        reactor = aquakin.BatchReactor(
            simple_model,
            cond,
            settings=aquakin.SolverSettings(
                rtol=1e-10,
                atol=atol,
            ),
        )
        return reactor.solve(C0, (0.0, 1.0), jnp.array([1.0]), params=params).C[-1, 0]

    n_before = len(_common._SOLVER_CACHE)
    g = jax.jit(jax.grad(loss))(p, jnp.asarray(1e-12))
    assert len(_common._SOLVER_CACHE) == n_before
    k = float(p[0])
    # An adaptive solve at rtol = 1e-10, differentiated: within 1e-7.
    assert float(g[0]) == pytest.approx(-1.0 * np.exp(-k * 1.0), rel=1e-7)


def test_biofilm_solve_bypasses_its_cache_under_tracing(simple_model):
    """A biofilm reactor built inside a jitted gradient has a traced ``atol``, so
    its solve compiles outside the per-instance cache; the gradient it gives is
    the one the same reactor gives built outside the trace, through the cache."""
    cond = aquakin.SpatialConditions.uniform(T=293.15)
    geometry = dict(
        n_layers=3, thickness=8e-4, area_per_volume=50.0, diffusivity=1e-4, boundary_layer=1e-4
    )
    y0 = jnp.zeros((4, 2)).at[0, 0].set(1.0)
    p = simple_model.default_parameters()

    def final_bulk_A(params, atol):
        reactor = aquakin.BiofilmReactor(
            simple_model, cond, settings=aquakin.SolverSettings(atol=atol), **geometry
        )
        return reactor.solve(y0, (0.0, 1.0), params=params).C[-1, 0]

    g_traced = jax.jit(jax.grad(final_bulk_A))(p, jnp.asarray(1e-8))
    outside = aquakin.BiofilmReactor(
        simple_model, cond, settings=aquakin.SolverSettings(atol=1e-8), **geometry
    )
    g_cached = jax.grad(lambda q: outside.solve(y0, (0.0, 1.0), params=q).C[-1, 0])(p)
    assert len(outside._jit_cache) == 1
    # The same solve and adjoint, compiled in two programs: equal to round-off.
    np.testing.assert_allclose(np.asarray(g_traced), np.asarray(g_cached), rtol=1e-9, atol=0)
    assert abs(float(g_cached[0])) > 1e-3


def _solve_biofilm(model, C0):
    aquakin.BiofilmReactor(
        model, aquakin.SpatialConditions.uniform(T=293.15), n_layers=2, thickness=8e-4,
        area_per_volume=50.0, diffusivity=1e-4, boundary_layer=1e-4,
    ).solve(jnp.tile(C0, (3, 1)), (0.0, 1.0))  # fmt: skip


def _step_cells(model, C0):
    aquakin.CFDReactor(model).step(np.tile(C0, (2, 1)), {"T": np.full(2, 293.15)}, dt=1.0)


def _solve_sensitivity(model, C0):
    p = model.default_parameters()
    _batch(model).solve_sensitivity(C0, (0.0, 1.0), params=p, sens_params=["A_to_B.k"])


@pytest.mark.parametrize("use", [_solve_biofilm, _step_cells, _solve_sensitivity])
def test_a_program_a_reactor_keeps_itself_counts_too(simple_model, monkeypatch, use):
    """These keep their programs on the reactor, not in the shared cache, and a
    sweep over new reactors grows by them all the same."""
    monkeypatch.setattr(trace_release, "_added", 0)

    use(simple_model, simple_model.default_concentrations())

    assert trace_release._added == 1


# ----- Per-instance plant solve cache -------------------------------------


def test_plant_reuses_compiled_solve(make_cstr_plant):
    """Repeat solves of the same plant + signature reuse one compile and match."""
    plant = make_cstr_plant()
    p = plant.default_parameters()
    s1 = plant.solve((0.0, 1.0), t_eval=jnp.array([1.0]), params=p)
    assert len(plant._jit_cache) == 1
    s2 = plant.solve((0.0, 1.0), t_eval=jnp.array([1.0]), params=p * 1.0)
    assert len(plant._jit_cache) == 1  # reused -- no second compile
    assert np.allclose(np.asarray(s1.state), np.asarray(s2.state))


def test_plant_solve_with_traced_t_eval_bypasses_the_cache(make_cstr_plant):
    """A ``t_eval`` traced by an enclosing ``jax.jit`` cannot be turned into a
    cache key, so the solve runs uncached -- and gives the eager result."""
    plant = make_cstr_plant()
    te = jnp.linspace(0.0, 5.0, 4)
    eager = plant.solve((0.0, 5.0), t_eval=te, rtol=1e-8, atol=1e-10).state
    assert len(plant._jit_cache) == 1
    jitted = jax.jit(lambda t: plant.solve((0.0, 5.0), t_eval=t, rtol=1e-8, atol=1e-10).state)
    np.testing.assert_allclose(np.asarray(jitted(te)), np.asarray(eager), rtol=1e-12, atol=0)
    assert len(plant._jit_cache) == 1  # nothing added for the traced call


def test_a_jitted_solve_of_a_plant_with_operating_parameters_gives_the_eager_result(
    make_cstr_plant,
):
    """The same for a plant whose parameter vector holds operating parameters
    (the tank's open-loop kLa): its default parameters are a constant inside
    the trace, so the solve is the forward solve, not the differentiated path."""
    from aquakin.plant import Aeration

    plant = make_cstr_plant(aeration=Aeration(species="A", kla=0.3, do_sat=4.0))
    te = jnp.linspace(0.0, 5.0, 4)
    eager = plant.solve((0.0, 5.0), t_eval=te, rtol=1e-8, atol=1e-10).state
    jitted = jax.jit(lambda t: plant.solve((0.0, 5.0), t_eval=t, rtol=1e-8, atol=1e-10).state)
    np.testing.assert_allclose(np.asarray(jitted(te)), np.asarray(eager), rtol=1e-12, atol=0)


def test_a_tolerance_sweep_keeps_at_most_plant_limit_programs(make_cstr_plant):
    """Each tolerance compiles its own solve, but the plant keeps only the
    PLANT_LIMIT most recent; a tolerance whose program was dropped compiles
    again and gives the same answer. Every solve is the tank's closed form
    ``A(t) = a + (A0 - a) exp(-s t)`` with ``s = 0.1 + k`` and ``a = 0.1 / s``.
    """
    from aquakin.plant.solve_cache import PLANT_LIMIT

    plant = make_cstr_plant()
    p = plant.default_parameters()
    A0 = 0.2
    s = 0.1 + float(p[0])
    a = 0.1 / s
    exact = a + (A0 - a) * np.exp(-s * 2.0)
    rtols = [10.0 ** -(6 + 0.25 * i) for i in range(PLANT_LIMIT + 3)]

    def end(rtol):
        sol = plant.solve((0.0, 2.0), params=p, y0=jnp.array([A0, 0.0]), rtol=rtol, atol=rtol)
        return float(np.asarray(sol.state)[-1, 0])

    for rtol in rtols:
        assert end(rtol) == pytest.approx(exact, rel=100 * rtol)
        assert len(plant._jit_cache) <= PLANT_LIMIT
    assert len(plant._jit_cache) == PLANT_LIMIT
    assert end(rtols[0]) == pytest.approx(exact, rel=100 * rtols[0])
    assert len(plant._jit_cache) == PLANT_LIMIT


def _solve_and_drop(plants):
    """Solve each plant and let it go, returning a weak reference to each."""
    dropped = []
    for plant in plants:
        plant.solve((0.0, 5.0))
        dropped.append(weakref.ref(plant.units["tank"]))
        del plant
    gc.collect()
    return dropped


def test_a_sweep_over_new_plants_lets_the_old_ones_go(make_cstr_plant, monkeypatch, xla_compiles):
    """JAX's tracing caches keep a dropped plant, with its compiled code, until
    they are released, which happens as plants compile; a sweep otherwise holds
    every plant it built. A plant still in use keeps its compiled solve."""
    monkeypatch.setattr(trace_release, "_added", 0)
    monkeypatch.setattr(trace_release, "PROGRAMS_BETWEEN", 100)
    in_use = make_cstr_plant()
    before = in_use.solve((0.0, 5.0)).state
    kept = _solve_and_drop(make_cstr_plant() for _ in range(3))
    assert any(ref() is not None for ref in kept)  # what the release is for

    monkeypatch.setattr(trace_release, "PROGRAMS_BETWEEN", 1)
    _solve_and_drop([make_cstr_plant()])

    assert all(ref() is None for ref in kept)
    in_use.solve((0.0, 5.0))  # what it shares with other solves is traced again
    xla_compiles.clear()
    np.testing.assert_array_equal(in_use.solve((0.0, 5.0)).state, before)
    assert xla_compiles == []


def test_plant_different_signature_compiles_separately(make_cstr_plant):
    plant = make_cstr_plant()
    p = plant.default_parameters()
    plant.solve((0.0, 1.0), t_eval=jnp.array([1.0]), params=p)
    plant.solve((0.0, 2.0), t_eval=jnp.array([1.0, 2.0]), params=p)  # new sig
    assert len(plant._jit_cache) == 2


@pytest.mark.parametrize("forward_fast", [False, True], ids=["diffrax", "forward_fast"])
def test_a_plant_solve_over_a_new_window_compiles_nothing(
    make_cstr_plant, xla_compiles, forward_fast
):
    """A plant solved window by window (a chunked run, a receding horizon)
    compiles once: the span is an argument of the compiled solve, not part of
    its key, so once the plant has solved with and without a ``t_eval`` of a
    length, a solve over another window compiles nothing and adds no cache
    entry. Each window is the closed form of the tank,
    ``A(t) = a + (A0 - a) exp(-s (t - t0))`` with ``s = 0.1 + k``, ``a = 0.1 / s``.
    """
    plant = make_cstr_plant()
    p = plant.default_parameters()
    A0 = 0.2
    s = 0.1 + float(p[0])
    a = 0.1 / s
    opts = dict(params=p, y0=jnp.array([A0, 0.0]), rtol=1e-10, atol=1e-12)

    def window(t0, t1):
        end = plant.solve((t0, t1), forward_fast=forward_fast, **opts).state
        mid = plant.solve(
            (t0, t1), t_eval=jnp.array([0.5 * (t0 + t1), t1]), forward_fast=forward_fast, **opts
        ).state
        return np.asarray(end)[-1, 0], np.asarray(mid)[:, 0]

    window(0.0, 1.0)
    entries = len(plant._jit_cache)
    xla_compiles.clear()
    for t0, t1 in ((1.0, 2.0), (2.0, 3.0), (3.5, 7.0)):
        end, mid = window(t0, t1)
        exact = a + (A0 - a) * np.exp(-s * np.asarray([0.5, 1.0]) * (t1 - t0))
        # An adaptive solve at rtol = 1e-10: two decades above it.
        assert end == pytest.approx(exact[-1], rel=1e-8)
        np.testing.assert_allclose(mid, exact, rtol=1e-8)
    assert xla_compiles == []
    assert len(plant._jit_cache) == entries


def test_a_gradient_of_a_plant_solve_counts_as_a_program(make_cstr_plant, monkeypatch):
    """A gradient keeps nothing in the plant's cache, but outside ``jax.jit`` it
    compiles on every call, so it has to bring the next release nearer too."""
    monkeypatch.setattr(trace_release, "_added", 0)
    plant = make_cstr_plant()

    def loss(params):
        return plant.solve((0.0, 5.0), params=params).state[-1, 0]  # A alone: A + B is conserved

    params = plant.default_parameters()
    gradient = jax.grad(loss)(params)
    assert trace_release._added >= 1

    # Along the vector of the parameters themselves, as a central difference.
    difference = (loss(1.001 * params) - loss(0.999 * params)) / 0.002
    assert abs(difference) > 1e-3
    np.testing.assert_allclose(gradient @ params, difference, rtol=1e-4)


def test_plant_solve_grad_bypasses_cache(make_cstr_plant):
    """A traced plant solve (jax.grad) bypasses the cache: it adds no entry to
    the one the eager solve compiled, and the gradient is the closed form.

    The tank's ``A`` obeys ``dA/dt = 0.1 (1 - A) - k A``, so with
    ``s = 0.1 + k`` and ``a = 0.1 / s``, ``A(t) = a + (A0 - a) exp(-s t)`` and
    ``dA/dk = -(0.1 / s**2) (1 - exp(-s t)) - (A0 - a) t exp(-s t)``.
    """
    plant = make_cstr_plant()
    p = plant.default_parameters()
    A0, t = 0.2, 5.0

    def A_end(params):
        return plant.solve(
            (0.0, t),
            t_eval=jnp.array([t]),
            params=params,
            y0=jnp.array([A0, 0.0]),
            rtol=1e-10,
            atol=1e-12,
        ).state[-1, 0]

    A_end(p)
    assert len(plant._jit_cache) == 1
    g = jax.grad(A_end)(p)
    assert len(plant._jit_cache) == 1  # nothing added for the traced call
    s = 0.1 + float(p[0])
    a = 0.1 / s
    exact = -(0.1 / s**2) * (1.0 - np.exp(-s * t)) - (A0 - a) * t * np.exp(-s * t)
    # An adaptive solve at rtol = 1e-10, differentiated: within 1e-7.
    assert float(g[0]) == pytest.approx(exact, rel=1e-7)
