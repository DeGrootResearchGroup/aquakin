"""Per-component structural coupling contract (issue #388).

Every stateful unit emits its structural Jacobian sparsity via
``coupling_pattern()`` (the :class:`CouplingAware` ABC), so the plant assembles
the colored-Jacobian pattern from the equations rather than a single-operating-
point probe -- which goes stale on the nonlinear couplings (Monod kinetics, the
Takacs settling velocity, the ASM<->ADM interface branches) that switch on only
as the influent drives the plant off that point. These tests pin the contract
(shapes, ABC enforcement, the superset property) and -- slow -- that the assembled
plant pattern is a structural superset of the dense Jacobian along a trajectory.
"""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant import CSTRUnit, MixerUnit, Plant
from aquakin.plant.coupling import CouplingAware, CouplingPattern, ad_union
from aquakin.plant.influent import InfluentSeries

# --------------------------------------------------------------------------
# The contract (fast, no solve).
# --------------------------------------------------------------------------

def test_cstr_coupling_pattern():
    from aquakin.integrate.colored_jacobian import structural_sparsity_pattern
    from aquakin.plant.cstr import CSTRUnit

    net = aquakin.load_model("asm1")
    unit = CSTRUnit(name="t", model=net, volume=1000.0,
                    input_port_names=["inlet"], conditions={"T": 293.15})
    cp = unit.coupling_pattern()
    n = net.n_species
    # self = the kinetics' structural pattern; inlet = the dilution diagonal.
    assert cp.self_pattern.shape == (n, n)
    assert cp.inlet_pattern.shape == (n, n)
    assert np.array_equal(cp.inlet_pattern, np.eye(n, dtype=bool))
    assert np.array_equal(cp.self_pattern, structural_sparsity_pattern(net))


def test_stateless_coupling_pattern_is_empty():
    from aquakin.plant.mixer import MixerUnit

    net = aquakin.load_model("asm1")
    mixer = MixerUnit(name="m", model=net, input_port_names=["a", "b"])
    cp = mixer.coupling_pattern()
    assert cp.self_pattern.shape == (0, 0)
    assert cp.inlet_pattern is None


def test_settler_coupling_pattern_is_superset_of_dense_jacobian():
    """The settler's AD-derived pattern must be a structural superset of its
    dense RHS Jacobian at several solids profiles (it is exact at any one)."""
    from aquakin.plant.streams import Stream
    from aquakin.plant.takacs import TakacsClarifier

    net = aquakin.load_model("asm1")
    s = TakacsClarifier(name="s", model=net, area=1500.0, height=4.0,
                        underflow_Q=1.8e4, soluble_holdup=True)
    cp = s.coupling_pattern()
    m = s.state_size
    assert cp.self_pattern.shape == (m, m)
    assert cp.inlet_pattern.shape == (m, net.n_species)

    # dense self-Jacobian at a few random positive states must be covered.
    base_C = np.maximum(np.abs(np.asarray(net.default_concentrations())), 1e-3)
    inlet = {s.input_port: Stream(Q=jnp.asarray(2.0e4),
                                  C=jnp.asarray(base_C), model=net)}
    fj = jax.jit(lambda x: jax.jacfwd(lambda z: s.rhs(jnp.asarray(0.0), z,
                                                      inlet, None))(x))
    rng = np.random.default_rng(1)
    base = np.maximum(np.abs(np.asarray(s.initial_state())), 1e-3)
    for _ in range(8):
        y = jnp.asarray(base * 10.0 ** rng.uniform(-2, 2, size=base.shape))
        J = np.asarray(fj(y))
        active = np.abs(J) > 1e-9 * (np.abs(J).max() + 1e-300)
        assert not (active & ~cp.self_pattern).any()      # superset


@pytest.mark.parametrize("mode", ["lumped_tss", "per_species"])
def test_settler_inlet_pattern_covers_the_feed_coupling_of_every_layer(mode):
    """The feed reaches every layer's settling flux through the non-settleable
    floor ``X_min``, so the inlet pattern must cover ``d(rhs)/d(feed C)`` when the
    layer profile and the feed vary together -- and every particulate row must
    read the feed solids. Derived at a single (uniform-seed) profile, the
    interior layers' flux changes cancel and the pattern kept only the bottom,
    feed and top layers, which the Takács BSM1 trajectory then exceeded."""
    from aquakin.plant.streams import Stream
    from aquakin.plant.takacs import TakacsClarifier

    net = aquakin.load_model("asm1")
    s = TakacsClarifier(name="s", model=net, area=1500.0, height=4.0,
                        underflow_Q=1.8e4, soluble_holdup=True, composition_mode=mode)
    ip = s.coupling_pattern().inlet_pattern
    m = s.state_size

    def rhs_wrt_feed(y, C):
        inlet = {s.input_port: Stream(Q=jnp.asarray(2.0e4), C=C, model=net)}
        return s.rhs(jnp.asarray(0.0), y, inlet, None)

    fj = jax.jit(jax.jacfwd(rhs_wrt_feed, argnums=1))
    rng = np.random.default_rng(3)
    base_y = np.maximum(np.abs(np.asarray(s.initial_state())), 1e-3)
    base_C = np.maximum(np.abs(np.asarray(net.default_concentrations())), 1e-3)
    for _ in range(8):
        y = jnp.asarray(base_y * 10.0 ** rng.uniform(-2, 2, size=base_y.shape))
        C = jnp.asarray(base_C * 10.0 ** rng.uniform(-2, 2, size=base_C.shape))
        J = np.asarray(fj(y, C))
        active = np.abs(J) > 1e-9 * (np.abs(J).max() + 1e-300)
        assert not (active & ~ip).any()                    # superset

    n_part = m - s.n_layers * len(s._soluble_indices)     # particulate head rows
    feed_solids = np.asarray(s._part_indices)
    assert ip[:n_part][:, feed_solids].any(axis=1).all()  # every layer reads X_min


def test_settler_output_pattern_covers_outlets_and_skips_interior_layers():
    """The settler's traced outlet pattern -- which layer states its outlets
    read -- is a superset of d(outlet C)/d(state) at diverse profiles, yet not
    the whole state: the interior layers feed neither outlet, so a downstream
    unit's coupling to the settler stays a few columns wide instead of all of
    them."""
    from aquakin.plant.colored import _output_state_pattern
    from aquakin.plant.streams import Stream
    from aquakin.plant.takacs import TakacsClarifier

    net = aquakin.load_model("asm1")
    s = TakacsClarifier(name="s", model=net, area=1500.0, height=4.0,
                        underflow_Q=1.8e4, soluble_holdup=True)
    base_C = np.maximum(np.abs(np.asarray(net.default_concentrations())), 1e-3)
    inlet = {s.input_port: Stream(Q=jnp.asarray(2.0e4), C=jnp.asarray(base_C), model=net)}
    out = _output_state_pattern(s, s.initial_state(), inlet, None, {}, jnp.asarray(0.0))
    assert out.shape == (net.n_species, s.state_size)

    def outlets(z):
        o = s.compute_outputs(jnp.asarray(0.0), z, inlet, None)
        return jnp.concatenate([o[s.overflow_port].C, o[s.underflow_port].C])

    fj = jax.jit(jax.jacfwd(outlets))
    rng = np.random.default_rng(2)
    base = np.maximum(np.abs(np.asarray(s.initial_state())), 1e-3)
    read = np.zeros(s.state_size, dtype=bool)
    for _ in range(8):
        J = np.asarray(fj(jnp.asarray(base * 10.0 ** rng.uniform(-2, 2, size=base.shape))))
        active = np.abs(J) > 0.0
        both = np.concatenate([out, out])
        assert not (active & ~both).any()                  # superset
        read |= active.any(axis=0)
    unread = ~out.any(axis=0)
    assert unread.sum() > s.state_size // 2               # interior layers are not read
    assert not (read & unread).any()


# --------------------------------------------------------------------------
# The reactive non-BSM units (MBR / SBR / IFAS): contract + superset (#390-392).
# --------------------------------------------------------------------------

_PARTS = ["XI", "XS", "XB_H", "XB_A", "XP", "XND"]


def _superset_holds(unit, make_inputs, *, times=(0.0,), seed=0, n=8):
    """The unit's ``self_pattern`` covers its dense RHS self-Jacobian at diverse
    positive states (and times, for a time-phased unit) -- the superset property."""
    cp = unit.coupling_pattern()
    net = unit.model
    base = np.maximum(np.abs(np.asarray(unit.initial_state())), 1e-3)
    params = net.default_parameters()
    rng = np.random.default_rng(seed)
    # One compile per unit: the time is traced, as it is in a plant solve.
    fj = jax.jit(lambda t, y: jax.jacfwd(
        lambda z: unit.rhs(t, z, make_inputs(), params))(y))
    for t in times:
        for _ in range(n):
            y = jnp.asarray(base * 10.0 ** rng.uniform(-2, 2, size=base.shape))
            J = np.asarray(fj(jnp.asarray(t, dtype=float), y))
            active = np.abs(J) > 1e-9 * (np.abs(J).max() + 1e-300)
            assert not (active & ~cp.self_pattern).any()


def _inlet_is_species_dilution(cp, n):
    """The inlet block is the species dilution diagonal on the head (bulk) rows
    and couples no other state -- the convective ``(Q/V)(C_in - C)`` on species."""
    ip = cp.inlet_pattern
    assert ip.shape[1] == n
    assert np.array_equal(ip[:n, :], np.eye(n, dtype=bool))
    assert not ip[n:, :].any()


def test_mbr_coupling_pattern(asm1):
    from aquakin.integrate.colored_jacobian import structural_sparsity_pattern
    from aquakin.plant import Aeration, MBRUnit
    from aquakin.plant.streams import Stream

    net = asm1
    unit = MBRUnit("mbr", net, volume=1000.0, aeration=Aeration(kla=240.0),
                   waste_flow=20.0, particulate_species=_PARTS,
                   membrane_area=500.0, fouling_rate=1e-3, fouling_relax=1e-2,
                   conditions={"T": 293.15})
    cp = unit.coupling_pattern()
    n, m = net.n_species, unit.state_size
    assert cp.self_pattern.shape == (m, m)
    # species block = the kinetics' structural pattern; R_f only self-couples.
    assert np.array_equal(cp.self_pattern[:n, :n], structural_sparsity_pattern(net))
    assert cp.self_pattern[n, n]
    assert not cp.self_pattern[n, :n].any() and not cp.self_pattern[:n, n].any()
    _inlet_is_species_dilution(cp, n)

    base_C = jnp.asarray(np.maximum(np.abs(np.asarray(
        net.default_concentrations())), 1e-3))
    _superset_holds(unit, lambda: {
        "feed": Stream(Q=jnp.asarray(500.0), C=base_C, model=net)})


def test_sbr_coupling_pattern(asm1):
    from aquakin.plant.sbr import SBRPhase, SBRUnit
    from aquakin.plant.settling import InterfaceSettling, LayeredSettling
    from aquakin.plant.streams import Stream

    net = asm1
    phases = [SBRPhase("fill", 1.0, feed=True), SBRPhase("react", 2.0, kla=200.0),
              SBRPhase("settle", 0.5, settle=True),
              SBRPhase("decant", 0.5, decant=True), SBRPhase("idle", 0.5)]
    base_C = jnp.asarray(np.maximum(np.abs(np.asarray(
        net.default_concentrations())), 1e-3))
    for model in (InterfaceSettling(v_settle=400.0, area=200.0),
                  LayeredSettling(n_layers=5, v_settle=400.0, area=200.0)):
        unit = SBRUnit("sbr", net, phases, full_volume=1000.0, feed_flow=500.0,
                       decant_flow=800.0, settling=model,
                       particulate_species=_PARTS, conditions={"T": 293.15}, feed="batch")
        cp = unit.coupling_pattern()
        n, m = net.n_species, unit.state_size
        assert cp.self_pattern.shape == (m, m)
        _inlet_is_species_dilution(cp, n)
        # union over a representative time in each phase exercises fill/decant/settle.
        times = [s + 0.5 * float(phases[p].duration)
                 for p, s in enumerate(unit._phase_starts)]
        _superset_holds(unit, lambda: {
            "feed": Stream(Q=jnp.asarray(500.0), C=base_C, model=net)},
            times=times, n=6)


def test_storage_sbr_coupling_pattern_feeds_the_holding_volume(asm1):
    """With a holding volume the inlet dilutes the holding volume's species only
    (the tail block), the pattern covers the RHS Jacobian at diverse states in
    every phase (the draw and overflow ramps included: the level is scaled over
    four decades), and the overflow reads the holding volume."""
    from aquakin.plant.colored import _output_state_pattern
    from aquakin.plant.sbr import SBRPhase, SBRUnit
    from aquakin.plant.settling import InterfaceSettling
    from aquakin.plant.streams import Stream

    net = asm1
    phases = [SBRPhase("fill", 1.0, feed=True), SBRPhase("react", 2.0, kla=200.0),
              SBRPhase("settle", 0.5, settle=True),
              SBRPhase("decant", 0.5, decant=True), SBRPhase("idle", 0.5)]
    unit = SBRUnit("sbr", net, phases, full_volume=1000.0, feed_flow=500.0,
                   decant_flow=800.0, settling=InterfaceSettling(v_settle=400.0, area=200.0),
                   particulate_species=_PARTS, conditions={"T": 293.15},
                   feed="storage", storage_volume=800.0)
    cp = unit.coupling_pattern()
    n, m = net.n_species, unit.state_size
    assert m == 2 * n + 4                       # [C, V, clarity, ratio, C_s, V_s]
    expected_inlet = np.zeros((m, n), dtype=bool)
    expected_inlet[n + 3: 2 * n + 3] = np.eye(n, dtype=bool)
    assert np.array_equal(cp.inlet_pattern, expected_inlet)
    base_C = jnp.asarray(np.maximum(np.abs(np.asarray(net.default_concentrations())), 1e-3))
    feed = {"feed": Stream(Q=jnp.asarray(300.0), C=base_C, model=net)}
    out = _output_state_pattern(unit, unit.initial_state(), feed, None, {}, jnp.asarray(0.0))
    assert np.array_equal(out[:, n + 3: 2 * n + 3], np.eye(n, dtype=bool))
    times = [s + 0.5 * float(phases[p].duration) for p, s in enumerate(unit._phase_starts)]
    _superset_holds(unit, lambda: {
        "feed": Stream(Q=jnp.asarray(300.0), C=base_C, model=net)}, times=times, n=6)


def test_ifas_coupling_pattern(asm1):
    from aquakin.integrate.colored_jacobian import structural_sparsity_pattern
    from aquakin.plant import Aeration, IFASUnit
    from aquakin.plant.colored import _output_state_pattern
    from aquakin.plant.streams import Stream

    net = asm1
    unit = IFASUnit("ifas", net, volume=1000.0, input_port_names=["in"],
                    specific_surface_area=500.0, fill_fraction=0.5,
                    biofilm_thickness=8e-4, n_layers=4,
                    aeration=Aeration(kla=200.0), conditions={"T": 293.15})
    cp = unit.coupling_pattern()
    n, m = net.n_species, unit.state_size
    assert cp.self_pattern.shape == (m, m)
    # each compartment's diagonal sub-block covers the reaction kinetics.
    kin = structural_sparsity_pattern(net)
    assert (cp.self_pattern[:n, :n] & kin == kin).all()       # bulk: full kinetics
    _inlet_is_species_dilution(cp, n)
    base_C = jnp.asarray(np.maximum(np.abs(np.asarray(
        net.default_concentrations())), 1e-3))
    # The effluent is the bulk row: the biofilm layers feed no outlet.
    feed = {"in": Stream(Q=jnp.asarray(500.0), C=base_C, model=net)}
    out = _output_state_pattern(unit, unit.initial_state(), feed, None, {}, jnp.asarray(0.0))
    expected_out = np.zeros((n, m), dtype=bool)
    expected_out[:, :n] = np.eye(n, dtype=bool)
    assert np.array_equal(out, expected_out)

    _superset_holds(unit, lambda: {
        "in": Stream(Q=jnp.asarray(500.0), C=base_C, model=net)})


def test_couplingaware_abc_requires_coupling_pattern():
    # A CouplingAware subclass that does not implement coupling_pattern cannot
    # be instantiated (the abstractmethod is unsatisfied).
    class Incomplete(CouplingAware):
        pass

    with pytest.raises(TypeError, match=r"abstract.*coupling_pattern"):
        Incomplete()

    class Complete(CouplingAware):
        def coupling_pattern(self):
            return CouplingPattern(self_pattern=np.zeros((0, 0), dtype=bool))

    Complete()                                            # instantiates fine


def test_reactive_units_are_coupling_aware():
    from aquakin.plant.cstr import CSTRUnit
    from aquakin.plant.digester import ADM1DigesterUnit
    from aquakin.plant.ifas import IFASUnit
    from aquakin.plant.mbr import MBRUnit
    from aquakin.plant.sbr import SBRUnit
    from aquakin.plant.takacs import TakacsClarifier

    for cls in (CSTRUnit, ADM1DigesterUnit, TakacsClarifier,
                MBRUnit, SBRUnit, IFASUnit):
        assert issubclass(cls, CouplingAware)


def test_ad_union_recovers_a_known_pattern():
    # A map y -> [y0*y1, y2] has Jacobian rows {0,1} and {2}; ad_union over
    # diverse states recovers exactly that structural pattern.
    def jac(x):
        return jax.jacfwd(lambda z: jnp.array([z[0] * z[1], z[2]]))(x)

    P = ad_union(jac, np.array([1.0, 1.0, 1.0]), n_states=16)
    expected = np.array([[True, True, False], [False, False, True]])
    assert np.array_equal(P, expected)


def test_ad_union_needs_a_sample():
    """With no sample there is no pattern to union; ad_union says so rather than
    returning ``None`` for an array; one sample already gives the pattern."""
    def jac(x):
        return jax.jacfwd(lambda z: jnp.array([z[0] * z[1], z[2]]))(x)

    with pytest.raises(ValueError, match="needs n_states >= 1 samples; got 0"):
        ad_union(jac, np.array([1.0, 1.0, 1.0]), n_states=0)
    one = ad_union(jac, np.array([1.0, 1.0, 1.0]), n_states=1)
    assert np.array_equal(one, [[True, True, False], [False, False, True]])


# --------------------------------------------------------------------------
# The assembled plant pattern (slow: builds a plant + solves for states).
# --------------------------------------------------------------------------

@pytest.mark.slow
def test_plant_structural_pattern_superset_over_trajectory_bsm1():
    """The assembled plant structural pattern (∪ the IC probe) must cover the
    dense plant Jacobian's strong couplings along a short trajectory -- in
    particular leave *no* within-unit coupling missing (the staleness #388 fixes).
    """
    from aquakin.integrate.colored_jacobian import jacobian_sparsity_pattern
    from aquakin.plant.bsm import bsm1_warm_start, build_bsm1
    from aquakin.plant.bsm.bsm1 import BSM1_Q_AVG
    from aquakin.plant.influent import InfluentSeries
    from aquakin.plant.plant import default_atol

    asm1 = aquakin.load_model("asm1")
    p = build_bsm1(model=asm1, use_takacs=True)
    C0 = asm1.concentrations({
        "SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17,
        "SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0})
    inf = InfluentSeries(t=jnp.array([0.0, 100.0]), Q=jnp.full((2,), BSM1_Q_AVG),
                         C=jnp.tile(C0, (2, 1)), model=asm1)
    p.add_influent("feed", inf, to="inlet_mix.fresh")
    y0 = bsm1_warm_start(p)
    params = p.default_parameters()
    # The trajectory solve also finalizes the state layout the pattern reads.
    te = jnp.linspace(0.0, 5.0, 11)
    atol = default_atol(y0, p.initial_state())
    ys = np.asarray(p.solve(
        t_span=(0.0, 5.0), t_eval=te, params=params, y0=y0,
        rtol=1e-4, atol=atol,
        integrator=aquakin.IntegratorConfig(max_steps=2_000_000)).state)

    t0 = jnp.asarray(0.0)
    rmap = p._recycle._maybe_recycle_map(t0, p._split_state(y0), params)
    rhs_y0 = lambda y: p._rhs(t0, y, params, recycle_map=rmap)
    probe = jacobian_sparsity_pattern(rhs_y0, y0) > 0
    P = probe | p._colored._structural_plant_pattern(coupling_mask=probe)

    # unit block map
    n = y0.shape[0]
    unit_of = np.full(n, -1)
    for k, (_, (off, size)) in enumerate(p._state_layout.items()):
        unit_of[off:off + size] = k

    denseJ = jax.jit(lambda tt, y: jax.jacfwd(lambda z: p._rhs(
        tt, z, params, recycle_map=p._recycle._maybe_recycle_map(
            jnp.asarray(tt), p._split_state(z), params)))(y))
    missing_within = 0
    for i in range(0, len(te), 3):
        J = np.asarray(denseJ(float(te[i]), jnp.asarray(ys[i])))
        active = np.abs(J) > 1e-9 * (np.abs(J).max() + 1e-300)
        miss = active & ~P
        mi, mj = np.nonzero(miss)
        missing_within += int((unit_of[mi] == unit_of[mj]).sum())
    assert missing_within == 0          # no stale within-unit coupling


def test_plant_structural_pattern_places_settler_columns():
    """A unit fed (through the return sludge) by the layered settler gets a
    structural block on the settler's outlet-layer columns -- not left to the
    probe -- and none on the interior layers no outlet reads."""
    from aquakin.plant.bsm import build_bsm1
    from aquakin.plant.bsm.bsm2 import bsm2_constant_influent
    from aquakin.plant.colored import _output_state_pattern
    from aquakin.plant.streams import Stream

    asm1 = aquakin.load_model("asm1")
    p = build_bsm1(model=asm1, use_takacs=True)
    # The assembler traces each unit's outlets with the inputs the plant hands
    # it, so the plant needs its feed.
    p.add_influent("feed", bsm2_constant_influent(asm1), to=p.influent_endpoint)
    p._build_state_layout()
    p._build_parameter_layout()
    settler = next(nm for nm, u in p.units.items() if type(u).__name__ == "TakacsClarifier")
    P = p._colored._structural_plant_pattern(coupling_mask=None)
    s_off, s_size = p._state_layout[settler]
    t_off, t_size = p._state_layout["tank1"]
    block = P[t_off:t_off + t_size, s_off:s_off + s_size]
    s = p.units[settler]
    feed = {s.input_port: Stream(Q=jnp.asarray(2.0e4), C=asm1.default_concentrations(),
                                 model=asm1)}
    out = _output_state_pattern(s, s.initial_state(), feed, None, {}, jnp.asarray(0.0))
    assert block.any()                                     # settler columns placed
    assert not block[:, ~out.any(axis=0)].any()            # only the outlet layers
    assert not out.any(axis=0).all()                       # interior layers exist


def _build_single_unit_plant(kind):
    """A one-reactive-unit plant (MBR / SBR / IFAS) + a constant influent, for the
    assembled-structural-pattern trajectory check. Returns (plant, params, span)."""
    from aquakin.plant import Aeration, IFASUnit, MBRUnit
    from aquakin.plant.influent import InfluentSeries
    from aquakin.plant.plant import Plant
    from aquakin.plant.sbr import SBRPhase, SBRUnit
    from aquakin.plant.settling import InterfaceSettling

    net = aquakin.load_model("asm1")
    inf = InfluentSeries.constant(net, SS=300.0, SNH=40.0, XS=200.0, XB_H=80.0,
                                  Q=1000.0)
    p = Plant(f"{kind}_plant", time_unit="d")
    if kind == "mbr":
        p.add_unit(MBRUnit("u", net, volume=1000.0, aeration=Aeration(kla=240.0),
                           waste_flow=20.0, particulate_species=_PARTS,
                           membrane_area=500.0, fouling_rate=1e-3,
                           fouling_relax=1e-2, conditions={"T": 293.15}))
        p.add_influent("feed", inf, to="u.feed")
        span = 2.0
    elif kind == "ifas":
        p.add_unit(IFASUnit("u", net, volume=1000.0, input_port_names=["in"],
                           specific_surface_area=500.0, fill_fraction=0.5,
                           biofilm_thickness=8e-4, n_layers=4,
                           aeration=Aeration(kla=200.0), conditions={"T": 293.15}))
        p.add_influent("feed", inf, to="u.in")
        span = 2.0
    else:  # sbr -- a full cycle, so the trajectory crosses every phase; the
        # continuous influent fills a holding volume the fill phase draws from.
        phases = [SBRPhase("fill", 0.4, feed=True),
                  SBRPhase("react", 0.6, kla=240.0),
                  SBRPhase("settle", 0.2, settle=True),
                  SBRPhase("decant", 0.2, decant=True), SBRPhase("idle", 0.1)]
        p.add_unit(SBRUnit("u", net, phases, full_volume=1000.0, feed_flow=2000.0,
                          decant_flow=2000.0,
                          settling=InterfaceSettling(v_settle=400.0, area=200.0),
                          particulate_species=_PARTS, conditions={"T": 293.15},
                          feed="storage", storage_volume=2000.0))
        p.add_influent("feed", inf, to="u.feed")
        span = 1.5
    return p, p.default_parameters(), span


# The SBR and IFAS plants take 12-15 s each; the MBR one about 4 s.
@pytest.mark.parametrize(
    "kind", ["mbr", pytest.param("sbr", marks=pytest.mark.slow), pytest.param("ifas", marks=pytest.mark.slow)]
)
def test_single_unit_plant_no_within_unit_coupling_missing(kind):
    """The assembled structural pattern (∪ the IC probe) leaves no within-unit
    coupling missing along a trajectory for a plant built on MBR / SBR / IFAS --
    the per-unit ``coupling_pattern()`` of #390-392 wired through the assembler
    (single unit, so "within-unit" is every coupling in the plant Jacobian)."""
    from aquakin.integrate.colored_jacobian import jacobian_sparsity_pattern
    from aquakin.plant.plant import default_atol

    p, params, span = _build_single_unit_plant(kind)
    y0 = p.initial_state()

    # Solve first: this finalizes the state / parameter layouts the probe and the
    # dense-Jacobian RHS below rely on.
    te = jnp.linspace(0.0, span, 9)
    atol = default_atol(y0, p.initial_state())
    ys = np.asarray(p.solve(
        t_span=(0.0, span), t_eval=te, params=params, y0=y0,
        rtol=1e-4, atol=atol,
        integrator=aquakin.IntegratorConfig(max_steps=2_000_000)).state)

    t0 = jnp.asarray(0.0)
    rmap = p._recycle._maybe_recycle_map(t0, p._split_state(y0), params)
    rhs_y0 = lambda y: p._rhs(t0, y, params, recycle_map=rmap)
    probe = jacobian_sparsity_pattern(rhs_y0, y0) > 0
    P = probe | p._colored._structural_plant_pattern(coupling_mask=probe)
    denseJ = jax.jit(lambda tt, y: jax.jacfwd(lambda z: p._rhs(
        tt, z, params, recycle_map=p._recycle._maybe_recycle_map(
            jnp.asarray(tt), p._split_state(z), params)))(y))
    missing = 0
    for i in range(len(te)):
        J = np.asarray(denseJ(float(te[i]), jnp.asarray(ys[i])))
        active = np.abs(J) > 1e-9 * (np.abs(J).max() + 1e-300)
        missing += int((active & ~P).sum())
    assert missing == 0


# --------------------------------------------------------------------------
# Every AD-derived pattern covers the Jacobian when state and inlet vary together.
# --------------------------------------------------------------------------
#
# ``ad_union`` exercises only the inputs it samples: a branch that depends on an
# input held fixed stays on one side. The settler's pattern once sampled the feed
# at a fixed layer profile and missed couplings that only switch on as both move,
# so each unit is checked here at joint (state, inlet) samples drawn with a seed
# its derivation does not use.


def _sbr_phases():
    from aquakin.plant.sbr import SBRPhase

    return [SBRPhase("fill", 1.0, feed=True), SBRPhase("react", 2.0, kla=200.0),
            SBRPhase("settle", 0.5, settle=True),
            SBRPhase("decant", 0.5, decant=True), SBRPhase("idle", 0.5)]


def _ad_union_units(net):
    """Each unit whose ``coupling_pattern`` calls ``ad_union``, in every
    configuration that changes which blocks it derives: ``(unit, Q, times)``."""
    from aquakin.plant import Aeration, IFASUnit
    from aquakin.plant.sbr import SBRUnit
    from aquakin.plant.settling import InterfaceSettling, LayeredSettling
    from aquakin.plant.takacs import TakacsClarifier

    def sbr(settling, **kw):
        unit = SBRUnit("sbr", net, _sbr_phases(), full_volume=1000.0, feed_flow=500.0,
                       decant_flow=800.0, settling=settling, particulate_species=_PARTS,
                       conditions={"T": 293.15}, **kw)
        times = [s + 0.5 * float(p.duration)
                 for p, s in zip(unit.phases, unit._phase_starts, strict=True)]
        return unit, 500.0, times

    units = {}
    for mode in ("lumped_tss", "per_species"):
        for holdup in (False, True):
            units[f"takacs_{mode}_holdup{holdup}"] = (
                TakacsClarifier(name="s", model=net, area=1500.0, height=4.0,
                                underflow_Q=1.8e4, soluble_holdup=holdup,
                                composition_mode=mode),
                2.0e4, [0.0])
    units["sbr_interface"] = sbr(InterfaceSettling(v_settle=400.0, area=200.0), feed="batch")
    units["sbr_layered"] = sbr(LayeredSettling(n_layers=5, v_settle=400.0, area=200.0),
                               feed="batch")
    units["sbr_storage"] = sbr(InterfaceSettling(v_settle=400.0, area=200.0),
                               feed="storage", storage_volume=800.0)
    units["ifas"] = (
        IFASUnit("ifas", net, volume=1000.0, input_port_names=["in"],
                 specific_surface_area=500.0, fill_fraction=0.5, biofilm_thickness=8e-4,
                 n_layers=4, aeration=Aeration(kla=200.0), conditions={"T": 293.15}),
        500.0, [0.0])
    return units


_AD_UNION_UNITS = [
    "takacs_lumped_tss_holdupFalse", "takacs_lumped_tss_holdupTrue",
    "takacs_per_species_holdupFalse", "takacs_per_species_holdupTrue",
    "sbr_interface", "sbr_layered", "sbr_storage", "ifas",
]


@pytest.mark.parametrize("name", _AD_UNION_UNITS)
def test_ad_union_pattern_covers_joint_state_and_inlet_samples(asm1, name):
    """Both the self and the inlet pattern are supersets of the RHS Jacobian
    when the unit's state and its inlet concentrations vary together over four
    decades, at a representative time in each phase."""
    from aquakin.plant.streams import Stream

    unit, Q, times = _ad_union_units(asm1)[name]
    net = unit.model
    cp = unit.coupling_pattern()
    (port,) = unit.input_ports
    params = net.default_parameters()

    def rhs(t, y, C):
        return unit.rhs(t, y, {port: Stream(Q=jnp.asarray(Q), C=C, model=net)}, params)

    jac = jax.jit(jax.jacfwd(rhs, argnums=(1, 2)))
    base_y = np.maximum(np.abs(np.asarray(unit.initial_state())), 1e-3)
    base_C = np.maximum(np.abs(np.asarray(net.default_concentrations())), 1e-3)
    rng = np.random.default_rng(1234)
    for t in times:
        for _ in range(6):
            y = jnp.asarray(base_y * 10.0 ** rng.uniform(-2, 2, size=base_y.shape))
            C = jnp.asarray(base_C * 10.0 ** rng.uniform(-2, 2, size=base_C.shape))
            for J, pattern, what in zip(jac(jnp.asarray(t, dtype=float), y, C),
                                        (cp.self_pattern, cp.inlet_pattern),
                                        ("self", "inlet"), strict=True):
                J = np.asarray(J)
                active = np.abs(J) > 1e-9 * (np.abs(J).max() + 1e-300)
                missed = np.argwhere(active & ~pattern)
                assert not missed.size, f"{name} {what} pattern misses {missed[:5].tolist()}"


def test_every_ad_union_unit_is_checked_jointly():
    """A unit module that derives its pattern with ``ad_union`` must have a case
    in the joint-sample test above, so a new one cannot skip it."""
    import pathlib

    import aquakin.plant as plant_pkg

    users = {
        p.stem for p in pathlib.Path(plant_pkg.__file__).parent.glob("*.py")
        if p.stem != "coupling" and "ad_union(" in p.read_text()
    }
    covered = {"takacs", "sbr", "ifas"}
    assert users == covered, f"ad_union users without a joint-sample case: {users - covered}"


def _catalogue_sources():
    """Every catalogue unit kind the coloured pattern reads outlets from: a
    unit with a model, a state and an outlet."""
    from aquakin.plant.catalog import build_unit, load_model_file
    from aquakin.plant.units import Unit, unit_model
    from tests.catalog_cases import BUILDABLE, MODEL_FILES

    models = {k: load_model_file(v) for k, v in MODEL_FILES.items()}
    built = {kind: build_unit(kind, "u", s, models=models) for kind, s in BUILDABLE.items()}
    return {
        kind: u
        for kind, u in sorted(built.items())
        if isinstance(u, Unit)
        and unit_model(u) is not None
        and u.state_size > 0
        and list(u.output_ports)
    }


_SOURCES = _catalogue_sources()


def test_the_catalogue_has_the_expected_outlet_sources():
    """The parametrized check below covers the kinds it should: a unit kind
    that gains or loses a stateful outlet changes this list on purpose."""
    assert set(_SOURCES) == {
        "chlorine_contact", "clarifier", "cstr", "delay", "digester",
        "headspace_digester", "ifas", "mbr", "primary_clarifier", "sbr", "storage",
    }


@pytest.mark.parametrize("kind", sorted(_SOURCES))
def test_every_catalogue_unit_outlet_trace_covers_ad(kind):
    """Each source unit's traced outlet pattern contains every entry forward AD
    finds at random states, feeds (flow, concentrations, temperature) and
    times, and the trace needs no conservative fallback."""
    from aquakin.core.jacobian_pattern import jacobian_pattern
    from aquakin.plant.colored import _outlet_arguments, _outlet_concentrations
    from aquakin.plant.plant import Plant
    from aquakin.plant.streams import Stream

    unit = _SOURCES[kind]
    p = Plant("p", time_unit="d")
    p.add_unit(unit)
    p._build_state_layout()
    p._build_parameter_layout()
    params = p._params_for_unit("u", p.default_parameters())
    m = unit.model
    base_C = np.maximum(np.abs(np.asarray(m.default_concentrations())), 1e-3)
    inputs = {k: Stream(Q=jnp.asarray(500.0), C=jnp.asarray(base_C), model=m,
                        scalars={"T": jnp.asarray(293.15)})
              for k in unit.input_ports}
    fn = _outlet_concentrations(unit, inputs)
    s0, flows, concs, scalars, _, _, _ = _outlet_arguments(
        unit.initial_state(), inputs, params, {}, jnp.asarray(0.0))
    res = jacobian_pattern(fn, s0, flows, concs, scalars, params, {}, jnp.asarray(0.0))
    assert res.fallbacks == frozenset()
    traced = res.pattern

    jac = jax.jit(jax.jacfwd(fn))
    rng = np.random.default_rng(0)
    base_s = np.maximum(np.abs(np.asarray(s0)), 1e-3)
    for _ in range(6):
        s = jnp.asarray(base_s * 10.0 ** rng.uniform(-1, 1, base_s.shape))
        fl = {k: jnp.asarray(rng.uniform(10.0, 5e4)) for k in flows}
        cc = {k: jnp.asarray(base_C * 10.0 ** rng.uniform(-1, 1, base_C.shape)) for k in concs}
        sc = {k: {"T": jnp.asarray(rng.uniform(283.0, 308.0))} for k in scalars}
        t = jnp.asarray(rng.uniform(0.0, 5.0))
        J = np.asarray(jac(s, fl, cc, sc, params, {}, t)).reshape(traced.shape)
        missed = (J != 0) & ~traced
        assert not missed.any(), f"{kind}: the trace misses {np.argwhere(missed).tolist()}"


class _GuardedMixer(MixerUnit):
    """A user's mixer that refuses a concentration no plant here reaches."""

    def compute_outputs(self, *args, **kwargs):
        out = super().compute_outputs(*args, **kwargs)
        guarded = {}
        for port, stream in out.items():
            C = eqx.error_if(stream.C, jnp.any(stream.C < -1e3), "far below zero")
            guarded[port] = dataclasses.replace(stream, C=C)
        return guarded


def test_a_units_own_guard_is_not_tripped_by_the_pattern(simple_model):
    """The plant's sweep is traced for its pattern with both sides of every branch."""
    states = []
    for mixer in (MixerUnit, _GuardedMixer):
        plant = Plant("guarded", time_unit="s")
        plant.add_unit(mixer("mix", ["feed"], simple_model))
        plant.add_unit(CSTRUnit("tank", simple_model, volume=100.0, input_port_names=["in"],
                                conditions=simple_model.condition_defaults()))
        plant.add_influent("feed", InfluentSeries.constant(simple_model, {"A": 5.0}, Q=10.0), to="mix.feed")
        plant.connect("mix", "tank")
        solution = plant.solve((0.0, 20.0), integrator=aquakin.IntegratorConfig(colored_jacobian=True))
        states.append(np.asarray(solution.state[-1]))
    np.testing.assert_array_equal(*states)
