"""Cached recycle affine-map optimization.

The recycle concentration map ``c -> M c + d`` has ``M`` fixed by the recycle
flows + topology (mixer/splitter/clarifier ratios). For a fixed-pump plant ``M``
is invariant to the state and time, so it is precomputed once per solve and
reused -- skipping the per-RHS per-species probe sweeps (the dominant per-RHS
cost). The temperature map ``MT`` is cached too when it is state-invariant
(heat-balance / no-temperature modes) and re-probed per RHS otherwise (algebraic
mode, where T passes through reactors and rides on the concentration-dependent
recycle flows). A non-affine / flow-coupled topology where ``M`` itself moves
with the state falls back to per-RHS probing. The cached and probed paths give a
bit-identical RHS; these tests pin that, the constancy detection, and the
fallback.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant.cstr import Aeration, CSTRUnit
from aquakin.plant.influent import InfluentSeries
from aquakin.plant.mixer import MixerUnit, RatioSplitter
from aquakin.plant.plant import Plant

# Every test here builds a plant and compiles at least one solve (`_prime`), so
# each is marked slow and runs in the merge-only tier (like the other plant-solve files), so they do not
# pile compile-cache + live JAX buffers onto the single fast-gate process, which
# otherwise exhausts the 16 GB hosted runner and is OOM-reclaimed mid-suite.


def _recycle_plant(asm1, carry_T=False):
    """Mixer (fresh + recycle) -> CSTR -> splitter, splitter.rec back to mixer.
    Fixed-ratio splitter -> fixed recycle flows -> state-invariant M."""
    plant = Plant("recycle", time_unit="d")
    plant.add_unit(MixerUnit("mix", ["fresh", "rec"], asm1))
    plant.add_unit(
        CSTRUnit(
            "tank",
            asm1,
            volume=1000.0,
            input_port_names=["inlet"],
            conditions={"T": 293.15},
            aeration=Aeration(kla=120.0, do_sat=8.0),
        )
    )
    plant.add_unit(RatioSplitter("split", asm1, output_port_ratios={"out": 0.7, "rec": 0.3}))
    T = 291.0 if carry_T else None
    plant.add_influent(
        "feed",
        InfluentSeries.constant(asm1, SS=120.0, SNH=30.0, XS=80.0, XB_H=40.0, Q=1000.0, T=T),
        to="mix.fresh",
    )
    plant.connect("mix", "tank")
    plant.connect("tank", "split")
    plant.connect("split.rec", "mix.rec")
    return plant


def _prime(plant, params=None):
    """A trivial solve to build layouts + run the one-time constancy check."""
    y0 = plant.initial_state()
    plant.solve(
        t_span=(0.0, 0.05),
        t_eval=jnp.array([0.05]),
        params=params,
        y0=y0,
        rtol=1e-4,
        atol=1e-3,
        integrator=aquakin.IntegratorConfig(max_steps=100_000),
    )
    return y0


def _once_through_plant(asm1):
    """A single CSTR fed directly: no recycle edges at all."""
    plant = Plant("once-through", time_unit="d")
    plant.add_unit(
        CSTRUnit("tank", asm1, volume=1000.0, input_port_names=["inlet"], conditions={"T": 293.15})
    )
    plant.add_influent("feed", InfluentSeries.constant(asm1, SS=120.0, Q=1000.0), to="tank.inlet")
    return plant


def test_cached_map_on_a_small_recycle_loop(simple_model):
    """The fast tier's check of the cached recycle map (the ASM1 tests below are
    slow): on the two-species decay model, a mixer and a 30 % splitter form a
    loop with no state in it, so the cached map is ``M = 0.3`` per species rather
    than zero (a loop through a tank has ``M = 0``: its recycle concentration is
    the tank's state, so a wrong ``M`` would go unseen). The map is detected
    constant, ``M`` is 0.3, and the cached and probed RHS agree to the bit and
    with the hand-computed RHS.

    The loop passes the feed through unchanged (``c = (10 [1, 0] + 0.3 Q c) / Q``
    with ``Q = 10 / 0.7`` gives ``c = [1, 0]``), so the tank (V = 100, k = 0.1)
    sees Q = 10 of ``[1, 0]``: at ``A = 0.4, B = 0.1``, ``dA/dt = 0.02`` and
    ``dB/dt = 0.03``.
    """
    plant = Plant("small_recycle", time_unit="s")
    plant.add_unit(MixerUnit("mix", ["fresh", "rec"], simple_model))
    plant.add_unit(
        RatioSplitter("split", simple_model, output_port_ratios={"out": 0.7, "rec": 0.3})
    )
    plant.add_unit(
        CSTRUnit(
            "tank", simple_model, volume=100.0, input_port_names=["inlet"], conditions={"T": 293.15}
        )
    )
    plant.add_influent("feed", InfluentSeries.constant(simple_model, A=1.0, Q=10.0), to="mix.fresh")
    plant.connect("mix", "split")
    plant.connect("split.rec", "mix.rec")
    plant.connect("split.out", "tank.inlet")
    plant.solve(t_span=(0.0, 1.0), t_eval=jnp.array([1.0]))  # runs the constancy check
    assert plant._recycle._recycle_map_constant is True
    assert plant._recycle._recycle_T_map_constant is True

    pf = plant.default_parameters()
    t = jnp.asarray(2.0)
    y = jnp.asarray([0.4, 0.1])
    states = plant._split_state(y)
    sig = plant._compute_signals(t, states, pf)
    flows = plant._recycle._resolve_flows(t, pf, states)
    rmap = plant._recycle._compute_recycle_map(t, states, pf, flows, sig)
    (M,) = rmap[0]
    np.testing.assert_allclose(np.asarray(M).ravel(), [0.3, 0.3], rtol=1e-12, atol=0.0)
    cached = np.asarray(plant._rhs(t, y, pf, recycle_map=rmap))
    probe = np.asarray(plant._rhs(t, y, pf, recycle_map=None))
    assert np.array_equal(cached, probe)
    # The loop's fixed point is solved numerically (a division by 1 - 0.3),
    # which leaves round-off of about 1e-12 relative.
    np.testing.assert_allclose(cached, [0.02, 0.03], rtol=1e-10, atol=0.0)


@pytest.fixture(scope="module")
def primed(asm1):
    """The fixed-ratio recycle plant (no temperature carried), primed once and
    shared as ``(plant, y0)``.

    A test that flips a recycle-map flag to force the probe path restores it in
    a ``finally``, so the next test sees the detected flags again. The flags are
    part of the compiled-solve cache key, so a probe-path compile never serves a
    cached-path solve.
    """
    plant = _recycle_plant(asm1, carry_T=False)
    return plant, _prime(plant)


@pytest.fixture(scope="module")
def primed_once_through(asm1):
    """The no-recycle plant, primed once and shared as ``(plant, y0)``."""
    plant = _once_through_plant(asm1)
    return plant, _prime(plant)


@pytest.mark.slow
def test_M_constant_detected(primed):
    plant, _ = primed
    assert plant._recycle._recycle_map_constant is True  # fixed-pump recycle
    assert plant._recycle._recycle_T_map_constant is True  # no temperature carried


@pytest.mark.slow
def test_cached_rhs_bit_identical_to_probe(primed):
    """The core correctness invariant: at a fixed state, the cached-M RHS equals
    the per-RHS-probed RHS to the bit (the cached M IS the probed M)."""
    plant, y0 = primed
    pf = plant.default_parameters()
    t = jnp.asarray(2.0)
    states = plant._split_state(y0)
    sig = plant._compute_signals(t, states, pf)
    flows = plant._recycle._resolve_flows(t, pf, states)
    rmap = plant._recycle._compute_recycle_map(t, states, pf, flows, sig)
    cached = np.asarray(plant._rhs(t, y0, pf, recycle_map=rmap))
    probe = np.asarray(plant._rhs(t, y0, pf, recycle_map=None))
    assert np.array_equal(cached, probe)  # bit-identical


@pytest.mark.slow
def test_cached_solve_matches_probe(primed):
    plant, y0 = primed
    t_eval = jnp.linspace(0.0, 5.0, 11)
    cached = plant.solve(
        t_span=(0.0, 5.0),
        t_eval=t_eval,
        y0=y0,
        rtol=1e-6,
        atol=1e-8,
        integrator=aquakin.IntegratorConfig(max_steps=1_000_000),
    )
    plant._recycle._recycle_map_constant = False  # force the probe path
    try:
        plant._jit_cache.clear()
        probe = plant.solve(
            t_span=(0.0, 5.0),
            t_eval=t_eval,
            y0=y0,
            rtol=1e-6,
            atol=1e-8,
            integrator=aquakin.IntegratorConfig(max_steps=1_000_000),
        )
    finally:
        plant._recycle._recycle_map_constant = True
    rel = np.max(
        np.abs(np.asarray(cached.state) - np.asarray(probe.state))
        / (np.abs(np.asarray(probe.state)) + 1e-6)
    )
    assert rel < 1e-6
    assert np.all(np.isfinite(np.asarray(cached.state)))


@pytest.mark.slow
def test_temperature_map_constancy_by_mode(asm1):
    """Algebraic mode: MT rides on the (here fixed) flows -> for this fixed-pump
    plant MT is also constant. The key contrast (MT varies in algebraic mode) is
    exercised at BSM2 scale by the steady-state validation; here we pin that a
    temperature-carrying plant still detects M-constant and solves finite."""
    plant = _recycle_plant(asm1, carry_T=True)
    y0 = _prime(plant)
    assert plant._recycle._recycle_map_constant is True
    sol = plant.solve(
        t_span=(0.0, 3.0),
        t_eval=jnp.array([3.0]),
        y0=y0,
        rtol=1e-5,
        atol=1e-3,
        integrator=aquakin.IntegratorConfig(max_steps=1_000_000),
    )
    assert np.all(np.isfinite(np.asarray(sol.state)))


@pytest.mark.slow
def test_no_recycle_plant_trivially_constant(primed_once_through):
    """A plant with no recycle edges: the maps are trivially constant and the
    resolver returns no seeds -- the optimization is a no-op."""
    plant, y0 = primed_once_through
    assert plant._recycle._recycle_map_constant is True
    assert plant._recycle._recycle_T_map_constant is True
    sol = plant.solve(
        t_span=(0.0, 2.0),
        t_eval=jnp.array([2.0]),
        y0=y0,
        rtol=1e-5,
        atol=1e-3,
        integrator=aquakin.IntegratorConfig(max_steps=100_000),
    )
    assert np.all(np.isfinite(np.asarray(sol.state)))


@pytest.mark.slow
def test_grad_through_cached_maps_matches_central_difference(primed):
    """``jax.grad`` through a solve that closes over the cached recycle
    concentration map ``M`` and flow map ``A`` matches a central finite
    difference of the same loss in a scale on every parameter."""
    plant, y0 = primed
    assert plant._recycle._recycle_map_constant is True
    assert plant._recycle._flow_map_constant is True
    base = plant.default_parameters()

    def loss(scale):
        sol = plant.solve(
            t_span=(0.0, 2.0),
            t_eval=jnp.array([2.0]),
            params=base * scale,
            y0=y0,
            diff=aquakin.DifferentiationConfig(method="through_solve"),
            rtol=1e-7,
            atol=1e-5,
            integrator=aquakin.IntegratorConfig(max_steps=1_000_000),
        )
        return jnp.sum(sol.state[-1] ** 2)

    g = float(jax.grad(loss)(1.0))
    h = 1e-3
    fd = (float(loss(1.0 + h)) - float(loss(1.0 - h))) / (2.0 * h)
    # The scale moves the tanks' temperatures too, whose curvature sets the
    # truncation: measured with the solve at rtol = 1e-8, about 5e-3 relative at
    # h = 1e-2 and 5e-5 at h = 1e-3 (quadratic). The solve at rtol = 1e-7 adds
    # ~1e-5 of noise at this step, so 1e-3 sits a decade above both.
    assert g == pytest.approx(fd, rel=1e-3)


@pytest.mark.slow
def test_outputs_at_cached_matches_probe(primed):
    """Single-instant stream reconstruction: the cached-map and probed sweeps
    return bit-identical streams (the cached M IS the probed M)."""
    plant, y0 = primed
    pf = plant.default_parameters()
    assert plant._recycle._recycle_map_constant is True
    cached = plant.outputs_at(2.0, y0, pf)
    plant._recycle._recycle_map_constant = False  # force probing
    try:
        probe = plant.outputs_at(2.0, y0, pf)
    finally:
        plant._recycle._recycle_map_constant = True
    assert set(cached) == set(probe)
    for k in cached:
        assert np.array_equal(np.asarray(cached[k].C), np.asarray(probe[k].C))
        assert np.array_equal(np.asarray(cached[k].Q), np.asarray(probe[k].Q))


@pytest.mark.slow
def test_stream_reconstruction_cached_matches_probe(primed):
    """Whole-trajectory stream reconstruction (_cached_streams) over a solved
    run is bit-identical with the cached map vs per-time probing."""
    plant, y0 = primed
    t_eval = jnp.linspace(0.0, 4.0, 9)
    sol = plant.solve(
        t_span=(0.0, 4.0),
        t_eval=t_eval,
        y0=y0,
        rtol=1e-5,
        atol=1e-3,
        integrator=aquakin.IntegratorConfig(max_steps=1_000_000),
    )
    eff_cached = plant.stream(sol, "split.out")
    # force probing: clear the per-solution stream cache + flip the flag
    sol.__dict__.pop("_stream_cache", None)
    plant._recycle._recycle_map_constant = False
    try:
        eff_probe = plant.stream(sol, "split.out")
    finally:
        plant._recycle._recycle_map_constant = True
    assert np.array_equal(np.asarray(eff_cached.C), np.asarray(eff_probe.C))
    assert np.array_equal(np.asarray(eff_cached.Q), np.asarray(eff_probe.Q))


@pytest.mark.slow
def test_events_cached_matches_probe(primed):
    """The located-event segmented solve reuses the cached map across segments;
    a never-resetting time event reproduces the probe-path trajectory."""
    plant, y0 = primed
    assert plant._recycle._recycle_map_constant is True
    ev = [aquakin.Event(at_times=[1.5, 3.0])]  # land steps, no reset
    t_eval = jnp.linspace(0.0, 4.0, 9)
    cached = plant.solve(
        t_span=(0.0, 4.0),
        t_eval=t_eval,
        y0=y0,
        events=ev,
        rtol=1e-6,
        atol=1e-8,
        integrator=aquakin.IntegratorConfig(max_steps=1_000_000),
    )
    plant._recycle._recycle_map_constant = False  # force probing
    try:
        probe = plant.solve(
            t_span=(0.0, 4.0),
            t_eval=t_eval,
            y0=y0,
            events=ev,
            rtol=1e-6,
            atol=1e-8,
            integrator=aquakin.IntegratorConfig(max_steps=1_000_000),
        )
    finally:
        plant._recycle._recycle_map_constant = True
    rel = np.max(
        np.abs(np.asarray(cached.state) - np.asarray(probe.state))
        / (np.abs(np.asarray(probe.state)) + 1e-6)
    )
    assert rel < 1e-9
    assert np.all(np.isfinite(np.asarray(cached.state)))


# --- the recycle FLOW map A (the (I-A) back-edge flow response) -----------------
# Same caching idea as M, for the flow solve: A is fixed by the recycle flows +
# topology, so for a fixed-pump plant it is precomputed once per solve and reused,
# skipping the per-RHS flow probe. The cached-A RHS, Jacobian and steady state are
# bit-identical to the probe; on a sensitive time-varying run the two valid solves
# may separate by FP because the probe recomputes A every step (a ~1e-16
# cancellation residual that wobbles with the influent) while the cache holds A at
# its exact constant value -- the cached path being the cleaner one.


@pytest.mark.slow
def test_flow_map_constant_detected(primed):
    plant, _ = primed
    assert plant._recycle._flow_map_constant is True  # fixed-ratio recycle -> A const


@pytest.mark.slow
def test_cached_flow_rhs_bit_identical_to_probe(primed):
    """At a fixed state, the cached-A RHS equals the per-RHS-probed RHS to the
    bit (the cached A IS the probed A)."""
    plant, y0 = primed
    pf = plant.default_parameters()
    t = jnp.asarray(2.0)
    fmap = plant._recycle._compute_flow_map(t, pf, plant._split_state(y0))
    cached = np.asarray(plant._rhs(t, y0, pf, flow_map=fmap))
    probe = np.asarray(plant._rhs(t, y0, pf, flow_map=None))
    assert np.array_equal(cached, probe)  # bit-identical


@pytest.mark.slow
def test_cached_flow_jacobian_bit_identical_to_probe(primed):
    """The implicit solver differentiates the RHS; the cached-A (constant) and
    probe-A (recomputed) stage Jacobians must match -- A is state-invariant, so
    dA/dy = 0 in both."""
    plant, y0 = primed
    pf = plant.default_parameters()
    t = jnp.asarray(2.0)
    fmap = plant._recycle._compute_flow_map(t, pf, plant._split_state(y0))
    Jc = jax.jacfwd(lambda y: plant._rhs(t, y, pf, flow_map=fmap))(y0)
    Jp = jax.jacfwd(lambda y: plant._rhs(t, y, pf, flow_map=None))(y0)
    assert np.array_equal(np.asarray(Jc), np.asarray(Jp))


@pytest.mark.slow
def test_cached_flow_steady_state_matches_probe(primed):
    """Under a constant influent the dynamics converge to a fixed point, where
    the cached-A and probe-A solves are bit-identical (no chaotic FP
    amplification)."""
    plant, y0 = primed
    assert plant._recycle._flow_map_constant is True
    t_eval = jnp.linspace(0.0, 30.0, 7)
    cached = plant.solve(
        t_span=(0.0, 30.0),
        t_eval=t_eval,
        y0=y0,
        rtol=1e-6,
        atol=1e-8,
        integrator=aquakin.IntegratorConfig(max_steps=2_000_000),
    )
    plant._recycle._flow_map_constant = False  # force the flow probe path
    try:
        plant._jit_cache.clear()
        probe = plant.solve(
            t_span=(0.0, 30.0),
            t_eval=t_eval,
            y0=y0,
            rtol=1e-6,
            atol=1e-8,
            integrator=aquakin.IntegratorConfig(max_steps=2_000_000),
        )
    finally:
        plant._recycle._flow_map_constant = True
    d = np.max(np.abs(np.asarray(cached.state[-1]) - np.asarray(probe.state[-1])))
    assert d < 1e-9  # bit-identical at steady state
    assert np.all(np.isfinite(np.asarray(cached.state)))


@pytest.mark.slow
def test_no_recycle_flow_trivially_constant(primed_once_through):
    plant, _ = primed_once_through
    assert plant._recycle._flow_map_constant is True  # no recycle edges
