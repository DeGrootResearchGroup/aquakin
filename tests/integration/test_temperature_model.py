"""Selectable plant TemperatureModel: algebraic (default) vs heat-balance state.

The heat-balance model gives each finite-volume unit a temperature state with the
completely-mixed first-order balance ``V dT/dt = Q_in (T_in - T)`` (the BSM2
protocol treatment), where the algebraic default takes the reactor temperature to
be the instantaneous flow-weighted inlet temperature. These tests pin:

- the default carries no extra state (byte-compatible with the historic plant);
- the heat-balance model tracks the right units and grows the state vector;
- the heat-balance derivative IS the first-order balance, with the right time
  constant ``V/Q`` (the lag is real and correctly sized);
- a constant-influent-temperature plant has the influent temperature as its
  heat-balance fixed point (so it reproduces the algebraic steady temperature);
- ``jax.grad`` flows through the temperature state.

Most checks use single RHS evaluations (``plant.derivative``) -- no stiff solve --
so they run in the fast gate; one ``slow`` test runs an end-to-end integration to
confirm the heat-balance *solve* (the grown state vector + the appended-block atol)
converges to the same steady state as the algebraic-temperature plant.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant.bsm.bsm2 import (
    bsm2_asm1_model,
    bsm2_constant_influent,
    bsm2_parameters,
    build_bsm2,
)
from aquakin.plant.cstr import Aeration, CSTRUnit
from aquakin.plant.influent import InfluentSeries
from aquakin.plant.mixer import MixerUnit
from aquakin.plant.plant import _TEMPERATURE_KEY
from aquakin.plant.separators import IdealThickener
from aquakin.plant.storage import StorageTank
from aquakin.plant.streams import Stream
from aquakin.plant.temperature import with_own_temperature


def _one_cstr_plant(asm1, *, volume, model, T_in_K, Q=1000.0):
    """A minimal single-CSTR plant fed one constant influent (output dangling)."""
    plant = aquakin.Plant("one_cstr", time_unit="d")
    tank = CSTRUnit(name="tank", model=asm1, volume=volume,
                    input_port_names=["inlet"], conditions={"T": 288.15},
                    aeration=Aeration(kla=0.0))
    plant.add_unit(tank)
    infl = asm1.influent({}, Q=Q)
    infl = dataclasses.replace(infl, T=jnp.full_like(infl.Q, T_in_K))
    port = tank.input_ports[0]
    plant.add_influent("feed", infl, to=f"tank.{port}")
    plant.set_temperature_model(model)
    return plant, tank


# ----- default (algebraic) -------------------------------------------------

def test_algebraic_default_carries_no_temperature_state():
    """The default model adds no state -- the plant is unchanged."""
    plant = build_bsm2()
    plant._build_state_layout()
    assert plant._temperature_units == []
    assert plant._temperature_block[1] == 0
    assert _TEMPERATURE_KEY not in plant._split_state(plant.initial_state())


# ----- heat-balance tracked set + state growth -----------------------------

def test_heatbalance_tracks_volume_units_except_digester():
    asm1 = bsm2_asm1_model()
    adm1 = aquakin.load_model("adm1")
    base = build_bsm2(asm1_model=asm1, adm1_model=adm1)
    base._build_state_layout()
    n_base = base._total_state_size

    hb = build_bsm2(asm1_model=asm1, adm1_model=adm1,
                    temperature_model=aquakin.HeatBalanceTemperature())
    hb._build_state_layout()
    # Every finite-volume liquid unit (5 reactors + primary + settler), NOT the
    # heated digester.
    assert set(hb._temperature_units) == {
        "primary", "tank1", "tank2", "tank3", "tank4", "tank5", "settler"}
    assert "digester" not in hb._temperature_units
    # The state grew by exactly one slot per tracked unit (tail append).
    assert hb._total_state_size == n_base + len(hb._temperature_units)


# ----- the heat balance + its time constant --------------------------------

def test_heatbalance_derivative_is_first_order_balance():
    """dT/dt for a single tracked CSTR equals (Q/V)(T_in - T)."""
    asm1 = bsm2_asm1_model()
    V, Q, T_in = 1500.0, 1000.0, 283.15      # 10 C influent
    plant, tank = _one_cstr_plant(
        asm1, volume=V, model=aquakin.HeatBalanceTemperature(), T_in_K=T_in, Q=Q)
    plant._build_state_layout()
    assert plant._temperature_units == ["tank"]
    y0 = plant.initial_state()               # tank temp seeded at its 15 C condition
    ts, tn = plant._temperature_block
    T_state = float(y0[ts])
    d = plant.derivative(y0, params=plant.default_parameters())
    dT = float(d[ts])
    assert dT == pytest.approx((Q / V) * (T_in - T_state), rel=1e-6)
    # Time constant tau = V/Q: the lag is real and correctly sized.
    tau = V / Q
    assert dT == pytest.approx((T_in - T_state) / tau, rel=1e-6)


def test_heatbalance_ignores_a_temperature_agnostic_inlet():
    """A side stream that carries no temperature is left out of the balance.

    It used to make the whole inlet temperature ``None``, which froze the tank
    at its seed temperature for good. Now dT/dt is the first-order balance over
    the inlets that carry a temperature, as the unit mixers combine them."""
    asm1 = bsm2_asm1_model()
    V, Q, T_in = 1500.0, 1000.0, 283.15
    plant = aquakin.Plant("side", time_unit="d")
    plant.add_unit(CSTRUnit(name="tank", model=asm1, volume=V,
                            input_port_names=["inlet", "side"], conditions={"T": 293.15},
                            aeration=Aeration(kla=0.0)))
    plant.add_influent("feed", InfluentSeries.constant(asm1, {"SS": 60.0}, Q=Q, T=T_in),
                       to="tank.inlet")
    plant.add_influent("dose", InfluentSeries.constant(asm1, {"SS": 1000.0}, Q=5.0),
                       to="tank.side")
    plant.set_temperature_model(aquakin.HeatBalanceTemperature())
    plant._build_state_layout()
    y0 = plant.initial_state()
    ts, _ = plant._temperature_block
    d = plant.derivative(y0, params=plant.default_parameters())
    assert float(d[ts]) == pytest.approx((Q / V) * (T_in - float(y0[ts])), rel=1e-9)
    assert float(d[ts]) < -1.0


def _storage(model, *, inflow, release, level, T_in):
    """A 1000 m³ storage tank ``level`` full at 293.15 K, fed at ``T_in``."""
    plant = aquakin.Plant("store", time_unit="d")
    plant.set_temperature_model(aquakin.HeatBalanceTemperature())
    plant.add_unit(StorageTank("store", model, 1000.0, output_flow=release, initial_fraction=level))
    plant.add_influent("feed", InfluentSeries.constant(model, {"SS": 60.0}, Q=inflow, T=T_in), to="store.in")
    y0 = plant.initial_state()
    y0 = y0.at[plant._temperature_block[0]].set(293.15)
    return plant, y0


@pytest.mark.parametrize("inflow, release", [(200.0, 100.0), (100.0, 200.0)], ids=["filling", "draining"])
def test_a_storage_tanks_heat_balance_is_of_the_water_it_holds(asm1, inflow, release):
    """``V dT/dt = Q_in (T_in - T)`` with ``V = V0 + (Q_in - Q_out) t`` gives
    ``T = T_in + (T0 - T_in) (V0 / V)^(Q_in / (Q_in - Q_out))``. The tank's
    capacity stood in for ``V``: a nearly empty tank answered far too slowly."""
    T_in, V0 = 283.15, 400.0
    plant, y0 = _storage(asm1, inflow=inflow, release=release, level=0.4, T_in=T_in)
    t = jnp.linspace(0.0, 2.0, 5)
    sol = plant.solve((0.0, 2.0), y0=y0, t_eval=t, rtol=1e-9)
    V = V0 + (inflow - release) * np.asarray(t)
    np.testing.assert_allclose(sol.unit_state("store")[:, -1], V, rtol=1e-6)
    expected = T_in + (293.15 - T_in) * (V0 / V) ** (inflow / (inflow - release))
    np.testing.assert_allclose(sol.stream("store.out").T, expected, atol=1e-4)


def test_feed_a_full_storage_tank_bypasses_keeps_its_temperature(asm1):
    """A full tank sends its whole feed past itself: that leaves at the feed's
    temperature, and the water held is not warmed or cooled by it."""
    plant, y0 = _storage(asm1, inflow=2000.0, release=100.0, level=0.9, T_in=283.15)
    sol = plant.solve((0.0, 1.0), y0=y0, t_eval=jnp.asarray([0.0, 1.0]))
    bypass, out = sol.stream("store.bypass"), sol.stream("store.out")
    np.testing.assert_allclose(bypass.Q, 2000.0, rtol=1e-12)
    np.testing.assert_allclose(bypass.T, 283.15, rtol=1e-12)
    np.testing.assert_allclose(out.T, 293.15, rtol=1e-12)


def test_a_bypassed_feed_without_a_temperature_still_has_none(asm1):
    """What passes a full tank by keeps what its feed carries: with no temperature
    on the feed the tank warms its own outlet only."""
    tank = StorageTank("store", asm1, 1000.0, output_flow=100.0)
    state = jnp.append(asm1.default_concentrations(), 900.0)
    feed = {"in": Stream(Q=jnp.asarray(2000.0), C=asm1.default_concentrations(), model=asm1)}
    outputs = with_own_temperature(
        tank, tank.compute_outputs(0.0, state, feed, None), 293.15, state, feed, None)
    assert outputs["out"].scalars == {"T": 293.15}
    assert outputs["bypass"].scalars == {}


def test_what_a_tank_above_full_spills_leaves_over_the_bypass(asm1):
    """The excess over the full level leaves with the feed that passes by, at the
    tank's concentration and temperature: water, substrate and heat balance, and
    the closed release stays at exactly zero."""
    plant, y0 = _storage(asm1, inflow=2000.0, release=0.0, level=0.98, T_in=283.15)
    SS = asm1.species_index["SS"]
    t = jnp.linspace(0.0, 0.1, 401)
    sol = plant.solve((0.0, 0.1), y0=y0, t_eval=t, rtol=1e-9)
    bypass, held = sol.stream("store.bypass"), float(y0[SS])
    assert float(jnp.max(jnp.abs(sol.stream("store.out").Q))) == 0.0
    np.testing.assert_allclose(sol.unit_state("store")[-1, -1], 900.0, rtol=1e-6)
    spilled = jnp.trapezoid(bypass.Q - 2000.0, t)
    np.testing.assert_allclose(spilled, 80.0, rtol=1e-3)
    np.testing.assert_allclose(
        jnp.trapezoid(bypass.Q * bypass.C[:, SS] - 2000.0 * 60.0, t), 80.0 * held, rtol=1e-3)
    np.testing.assert_allclose(
        jnp.trapezoid(bypass.Q * bypass.T - 2000.0 * 283.15, t), 80.0 * 293.15, rtol=1e-3)


def test_constant_influent_temperature_is_the_fixed_point():
    """At the influent temperature, every tracked unit's dT/dt is ~0 -- so the
    heat-balance steady temperature is the influent T, reproducing the algebraic
    instantaneous value (the no-regression-at-steady-state guarantee)."""
    asm1 = bsm2_asm1_model()
    adm1 = aquakin.load_model("adm1")
    T_in = 287.0
    # carbon=None so the only influent is the feed -> a single uniform inlet
    # temperature, whose fixed point is exactly that temperature (the external
    # carbon dose is a second influent at a different T, a tiny separate offset).
    plant = build_bsm2(asm1_model=asm1, adm1_model=adm1, carbon=None,
                       temperature_model=aquakin.HeatBalanceTemperature())
    infl = bsm2_constant_influent(asm1)
    infl = dataclasses.replace(infl, T=jnp.full_like(infl.Q, T_in))
    plant.add_influent("feed", infl, to=plant.influent_endpoint)
    plant._build_state_layout()
    from aquakin.plant.bsm import bsm2_warm_start
    y0 = bsm2_warm_start(plant)
    ts, tn = plant._temperature_block
    # Put every tracked temperature AT the influent temperature.
    y0 = y0.at[ts:ts + tn].set(T_in)
    d = plant.derivative(y0, params=bsm2_parameters(asm1, adm1))
    dT = d[ts:ts + tn]
    assert jnp.max(jnp.abs(dT)) < 1e-6      # influent T is the fixed point


# ----- end-to-end solve (the backward-compat guarantee) --------------------

@pytest.mark.slow
def test_heatbalance_solve_reaches_algebraic_steady_state():
    """An end-to-end stiff solve with the heat-balance temperature STATE converges
    to the same steady state as the algebraic-temperature plant: the tank
    temperature relaxes (from its 15 C seed) to the constant 10 C influent, and the
    reactor concentrations then match the algebraic plant. This exercises the grown
    state vector and the appended-block atol through a real integration, which the
    single-RHS fixed-point checks cannot."""
    asm1 = bsm2_asm1_model()
    V, Q, T_in = 1500.0, 1000.0, 283.15           # 10 C influent, seed condition 15 C
    span, t_eval = (0.0, 60.0), jnp.array([60.0])
    alg, _ = _one_cstr_plant(asm1, volume=V, model=aquakin.AlgebraicTemperature(),
                             T_in_K=T_in, Q=Q)
    hb, _ = _one_cstr_plant(asm1, volume=V, model=aquakin.HeatBalanceTemperature(),
                            T_in_K=T_in, Q=Q)
    sol_alg = alg.solve(t_span=span, t_eval=t_eval)
    sol_hb = hb.solve(t_span=span, t_eval=t_eval)
    # the heat-balance temperature state relaxed to the influent temperature
    ts, _ = hb._temperature_block
    assert float(sol_hb.state[-1, ts]) == pytest.approx(T_in, abs=1e-3)
    # and the reactor concentrations match the algebraic plant (same steady
    # chemistry once T has settled -> no regression from the grown state vector)
    n = asm1.n_species
    s_alg = alg._state_layout["tank"][0]
    s_hb = hb._state_layout["tank"][0]
    C_alg = jnp.asarray(sol_alg.state[-1, s_alg:s_alg + n])
    C_hb = jnp.asarray(sol_hb.state[-1, s_hb:s_hb + n])
    assert jnp.allclose(C_alg, C_hb, rtol=1e-3, atol=1e-3)


# ----- AD ------------------------------------------------------------------

def test_grad_flows_through_temperature_state():
    """jax.grad of a reactor output w.r.t. the influent temperature flows through
    the heat-balance state without NaNs."""
    asm1 = bsm2_asm1_model()
    V, Q = 1500.0, 1000.0
    plant, tank = _one_cstr_plant(
        asm1, volume=V, model=aquakin.HeatBalanceTemperature(), T_in_K=283.15, Q=Q)
    plant._build_state_layout()
    params = plant.default_parameters()
    y0 = plant.initial_state()
    ts, _ = plant._temperature_block

    def loss(T_state):
        y = y0.at[ts].set(T_state)
        d = plant.derivative(y, params=params)
        return d[ts]                          # dT/dt = (Q/V)(T_in - T_state)

    g = jax.grad(loss)(float(y0[ts]))
    assert jnp.isfinite(g)
    assert float(g) == pytest.approx(-Q / V, rel=1e-6)   # d/dT_state of (Q/V)(T_in-T)


def test_set_temperature_model_clears_colored_builders():
    """Switching the temperature model changes the flat state length (the
    heat-balance model appends a temperature block), so the colored-Jacobian
    builders -- which cache seed matrices / patterns sized for the concrete state
    -- must be reset alongside the compiled-solve caches, or a later colored solve
    would hit a dimension-mismatched stale builder."""
    plant = build_bsm2()
    # Simulate previously-built colored builders (and a compiled solve).
    plant._colored._root_finder = ("stale",)
    plant._colored._adjoint_builder = ("stale",)
    plant._colored._steady_builder = ("stale",)
    plant._jit_cache["k"] = object()

    plant.set_temperature_model(aquakin.HeatBalanceTemperature())

    assert plant._colored._root_finder is None
    assert plant._colored._adjoint_builder is None
    assert plant._colored._steady_builder is None
    assert plant._jit_cache == {}


def test_set_temperature_model_forgets_the_recycle_map_verdicts():
    """Whether the recycle temperature map is state-invariant depends on the
    temperature model (constant under a heat balance, whose tank temperatures
    break the loop; not in general under the algebraic model), so switching the
    model must forget the verdicts a previous solve reached."""
    plant = build_bsm2()
    # Simulate the verdicts a heat-balance solve leaves behind.
    plant._recycle._recycle_map_constant = True
    plant._recycle._recycle_T_map_constant = True
    plant._recycle._flow_map_constant = True

    plant.set_temperature_model(aquakin.AlgebraicTemperature())

    assert plant._recycle.cache_flags() == (None, None, None)


def _two_temperature_loop(asm1, model):
    """A tank in a recycle loop that a second, warmer influent joins: the loop's
    temperature mix moves with the flows, so the algebraic model's recycle
    temperature map is not state-invariant."""
    t = jnp.linspace(0.0, 2.0, 41)
    C = jnp.tile(asm1.concentrations(
        {"SS": 200.0, "XS": 150.0, "SNH": 30.0, "SALK": 7.0, "XB_H": 500.0}), (t.size, 1))

    def influent(T_K, Q):
        series = InfluentSeries(t=t, Q=Q, C=C, model=asm1)
        return dataclasses.replace(series, T=jnp.full_like(t, T_K))

    plant = aquakin.Plant("loop", time_unit="d")
    plant.add_unit(MixerUnit("mix", input_port_names=["fresh", "ret"], model=asm1))
    plant.add_unit(CSTRUnit(name="tank", model=asm1, volume=1000.0,
                            input_port_names=["inlet"], conditions={"T": 293.15},
                            aeration=Aeration(kla=100.0)))
    plant.add_unit(IdealThickener("thick", asm1, target_tss_percent=1.0,
                                  nominal_underflow_fraction=0.3))
    plant.add_unit(MixerUnit("mix2", input_port_names=["a", "b"], model=asm1))
    plant.add_influent("cold", influent(283.15, 1000.0 * (1.0 + 0.5 * jnp.sin(2 * jnp.pi * t))),
                       to="mix.fresh")
    plant.add_influent("warm", influent(303.15, jnp.full_like(t, 300.0)), to="mix2.b")
    plant.connect("mix.out", "tank.inlet")
    plant.connect("tank.out", "thick.inlet")
    plant.connect("thick.underflow", "mix2.a")
    plant.connect("mix2.out", "mix.ret")
    plant.set_temperature_model(model)
    return plant


@pytest.mark.slow
def test_switching_the_temperature_model_solves_as_a_plant_built_with_it():
    """A plant solved under the heat balance, then switched to the algebraic
    model, solves exactly as one built algebraic from the start. It used to keep
    the heat balance's verdict that the recycle temperature map is constant, and
    so integrated a map frozen at the initial state (states off by ~1e-4)."""
    asm1 = bsm2_asm1_model()
    t_eval = jnp.linspace(0.0, 2.0, 9)
    switched = _two_temperature_loop(asm1, aquakin.HeatBalanceTemperature())
    switched.solve(t_span=(0.0, 2.0), t_eval=t_eval)
    switched.set_temperature_model(aquakin.AlgebraicTemperature())
    fresh = _two_temperature_loop(asm1, aquakin.AlgebraicTemperature())

    got = switched.solve(t_span=(0.0, 2.0), t_eval=t_eval).state
    want = fresh.solve(t_span=(0.0, 2.0), t_eval=t_eval).state

    # The same plant and solve: equal up to the order of floating-point sums.
    np.testing.assert_allclose(got, want, rtol=1e-10, atol=0)


# ----- tracing (jax.jit / vmap / monte_carlo) ------------------------------

def test_heatbalance_initial_state_builds_under_jit():
    """The heat-balance initial state is built inside a traced solve (a solve
    without ``y0`` calls ``plant.initial_state()``), so it must not convert a
    traced value to a Python float. It once did (``float(T)`` of each unit's
    reference temperature), and ``jax.jit`` of the solve raised
    ``ConcretizationTypeError``."""
    asm1 = bsm2_asm1_model()
    plant, _ = _one_cstr_plant(
        asm1, volume=1000.0, model=aquakin.HeatBalanceTemperature(), T_in_K=283.15)
    plant._build_state_layout()
    y0 = plant.initial_state()
    ts, _ = plant._temperature_block
    assert float(y0[ts]) == pytest.approx(288.15)        # the tank's declared T
    assert jnp.array_equal(jax.jit(plant.initial_state)(), y0)


def test_monte_carlo_over_heatbalance_plant_matches_closed_form(simple_model):
    """``aquakin.monte_carlo`` jits ``fn`` even with ``batched=False``, so a
    heat-balance plant solve inside it is traced. On the one-tank A -> B plant
    (V = 100, Q = 10, A_in = 1) each sample's effluent must match the closed
    forms ``A(t) = A* + (1 - A*) exp(-(Q/V + k) t)`` with ``A* = (Q/V)/(Q/V + k)``
    and ``T(t) = T_in + (T0 - T_in) exp(-(Q/V) t)``, and the direct (untraced)
    solve at the same samples."""
    plant = aquakin.Plant("one_tank", time_unit="s")
    plant.add_unit(CSTRUnit(name="tank", model=simple_model, volume=100.0,
                            input_port_names=["inlet"], conditions={"T": 293.15}))
    T_in, T0, rate, t_end = 283.15, 293.15, 0.1, 5.0
    plant.add_influent("feed", InfluentSeries(
        t=jnp.asarray([0.0, 100.0]), Q=jnp.asarray([10.0, 10.0]),
        C=jnp.asarray([[1.0, 0.0], [1.0, 0.0]]), T=jnp.asarray([T_in, T_in]),
        model=simple_model), to="tank.inlet")
    plant.set_temperature_model(aquakin.HeatBalanceTemperature())
    p0 = plant.default_parameters()
    i_k = plant.parameter_index("simple_decay.A_to_B.k")

    def effluent(x):
        run = plant.solve(t_span=(0.0, t_end), params=p0.at[i_k].set(x[0]),
                          rtol=1e-10, atol=1e-12)
        out = plant.stream(run, "tank.out")
        return jnp.stack([out.C_named("A")[-1], out.T[-1]])

    mc = aquakin.monte_carlo(effluent, {"k": (0.05, 0.5)}, n_samples=2, batched=False)
    assert mc.n_valid == 2
    k = mc.samples[:, 0]
    a_star = rate / (rate + k)
    A_exact = a_star + (1.0 - a_star) * jnp.exp(-(rate + k) * t_end)
    T_exact = T_in + (T0 - T_in) * jnp.exp(-rate * t_end)
    assert jnp.allclose(mc.outputs[:, 0], A_exact, rtol=1e-7)
    assert jnp.allclose(mc.outputs[:, 1], T_exact, rtol=1e-9)
    direct = jnp.stack([effluent(jnp.asarray(x)) for x in mc.samples])
    assert jnp.allclose(mc.outputs, direct, rtol=1e-8)
