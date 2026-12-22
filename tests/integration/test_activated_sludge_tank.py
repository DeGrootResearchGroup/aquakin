"""The activated-sludge tank of zones (``ActivatedSludgeTank``).

The tank stands for a chain of CSTRs, so the central checks compare it with
that chain wired by hand: the same right-hand side bit for bit, and the
tank's steady state a steady state of the hand-wired chain. The mass balance
closes across it, and a spec writes it back as one unit.
"""

import dataclasses
from itertools import pairwise

import jax.numpy as jnp
import numpy as np
import pytest
import yaml

from aquakin.plant import (
    ActivatedSludgeTank,
    Aeration,
    CSTRUnit,
    InfluentSeries,
    Plant,
    SetpointSplitter,
    TankZone,
)
from aquakin.plant.clock_defaults import with_clock_defaults
from aquakin.plant.errors import UnknownPortError, WiringError
from aquakin.plant.spec import SpecError

T = {"T": 288.15}
FEED = dict(SI=30.0, SS=69.5, XI=51.2, XS=202.32, XB_H=28.17, SNH=31.56, SND=6.95, XND=10.59, SALK=7.0)
Q = 1000.0
# Long zones (24 d of retention in all) keep the biomass without a clarifier.
ZONES = (
    TankZone("anox1", 4000.0),
    TankZone("anox2", 4000.0),
    TankZone("aer1", 6000.0, aerated=True, kla=120.0),
    TankZone("aer2", 6000.0, aerated=True),
    TankZone("aer3", 4000.0, aerated=True, kla=60.0),
)
RECYCLE = 3000.0


def _feed(m):
    return InfluentSeries.constant(m, Q=Q, **FEED)


def _tank_plant(m, internal_recycle=RECYCLE, zones=ZONES):
    p = Plant("tank", time_unit="d")
    p.add_unit(
        ActivatedSludgeTank(
            "basin",
            m,
            zones,
            conditions=T,
            aeration=Aeration(kla=240.0, alpha=0.8),
            internal_recycle=internal_recycle,
        )
    )
    p.add_influent("feed", _feed(m), to="basin.in")
    p.register_stream("effluent", "basin.out")
    return p


def _hand_wired_plant(m):
    """The same basin as CSTRs and a recycle pump, wired one by one."""
    p = Plant("chain", time_unit="d")
    aerations = {
        "aer1": Aeration(kla=120.0, alpha=0.8),
        "aer2": Aeration(kla=240.0, alpha=0.8),
        "aer3": Aeration(kla=60.0, alpha=0.8),
    }
    for zone in ZONES:
        inputs = ["in", "internal_recycle"] if zone.name == "anox1" else ["in"]
        p.add_unit(
            CSTRUnit(
                f"basin_{zone.name}",
                m,
                zone.volume,
                inputs,
                conditions=T,
                aeration=aerations.get(zone.name),
            )
        )
    p.add_unit(SetpointSplitter("basin_recycle", m, {"internal_recycle": RECYCLE}, "out"))
    for a, b in pairwise(ZONES):
        p.connect(f"basin_{a.name}", f"basin_{b.name}.in")
    p.connect("basin_aer3", "basin_recycle")
    p.connect("basin_recycle.internal_recycle", "basin_anox1.internal_recycle")
    p.add_influent("feed", _feed(m), to="basin_anox1.in")
    return p


def test_the_tank_is_the_chain_of_cstrs_wired_by_hand(asm1):
    """Same units, same parameters, and a bit-identical right-hand side."""
    tank, chain = _tank_plant(asm1), _hand_wired_plant(asm1)
    assert tank.list_units() == chain.list_units()
    assert tank.parameter_names() == chain.parameter_names()
    y = tank.initial_state()
    np.testing.assert_array_equal(np.asarray(chain.initial_state()), np.asarray(y))
    np.testing.assert_array_equal(np.asarray(tank.derivative(y)), np.asarray(chain.derivative(y)))
    # A zone without its own kla takes the tank's aeration; one with its own keeps alpha.
    # The plant has given the per-day defaults on its day clock (#1590).
    assert tank.units["basin_aer2"].aeration == with_clock_defaults(Aeration(kla=240.0, alpha=0.8), "d")
    assert tank.units["basin_aer1"].aeration == with_clock_defaults(Aeration(kla=120.0, alpha=0.8), "d")
    assert tank.units["basin_anox1"].aeration is None


def test_the_steady_state_of_the_tank_is_one_of_the_chain(asm1):
    """The tank's steady state zeroes the hand-wired chain's right-hand side,
    nitrifies in the aerated zones and denitrifies the recycled nitrate in the
    anoxic ones."""
    tank, chain = _tank_plant(asm1), _hand_wired_plant(asm1)
    ss = tank.steady_state(tol=1e-10)
    y = ss.state
    scale = jnp.maximum(jnp.abs(y), 1.0)
    assert float(jnp.max(jnp.abs(chain.derivative(y)) / scale)) < 1e-8
    sno, snh, so = (asm1.species.index(s) for s in ("SNO", "SNH", "SO"))
    states = tank.states_by_unit(y)
    zone = {z: np.asarray(states[f"basin_{z}"]) for z in ("anox1", "aer3")}
    assert zone["aer3"][snh] < 0.1 * FEED["SNH"]  # nitrified
    assert zone["anox1"][sno] < zone["aer3"][sno]  # nitrate removed where it is anoxic
    assert zone["anox1"][so] < 0.1 < zone["aer3"][so]


def test_the_mass_balance_closes_across_the_tank(asm1):
    """COD and N in = out + accumulated + transferred, across the zones and the recycle."""
    p = _tank_plant(asm1)
    sol = p.solve(t_span=(0.0, 60.0), t_eval=jnp.linspace(40.0, 60.0, 81))
    mb = p.mass_balance(sol)
    # The balance integrates saved flows by the trapezoid rule on a 0.25-day
    # grid; 1e-4 of the inflow holds that quadrature error, as for the MBR.
    for q in ("COD", "N"):
        assert abs(mb[q].imbalance) < 1e-4 * abs(mb[q].inflow)


def test_the_gradient_through_a_zones_kla_matches_a_finite_difference(asm1):
    """d(oxygen in aer1 after 0.5 d)/d(its kla), by AD and by a central
    difference with a relative step of 1e-3, at rtol 1e-9 (they agree to about
    1e-6). Without the internal recycle: through a recycle loop the plant's
    reverse-mode gradient is off by more than that, on any plant (#1263). On
    the basin's first two zones, an anoxic and an aerated one: the same unit
    code as all five, in about 18 s rather than a minute."""
    import jax

    p = _tank_plant(asm1, internal_recycle=None, zones=ZONES[1:3])
    base = p.default_parameters()
    i = p.parameter_index("basin_aer1.kla")
    so = asm1.species.index("SO")
    t_eval = jnp.array([0.5])

    def loss(kla):
        sol = p.solve(t_span=(0.0, 0.5), t_eval=t_eval, params=base.at[i].set(kla), rtol=1e-9)
        return p.states_by_unit(sol.state[-1])["basin_aer1"][so]

    g = float(jax.grad(loss)(120.0))
    h = 120.0 * 1e-3
    fd = (float(loss(120.0 + h)) - float(loss(120.0 - h))) / (2.0 * h)
    assert g > 0.0  # more air, more oxygen
    assert g == pytest.approx(fd, rel=1e-4)


def test_a_spec_writes_the_tank_as_one_unit_and_rebuilds_it(asm1, tmp_path):
    p = _tank_plant(asm1)
    spec = p.to_spec()
    assert list(spec["units"]) == ["feed", "basin"]
    entry = spec["units"]["basin"]
    assert entry["kind"] == "activated_sludge_tank"
    assert [z["name"] for z in entry["zones"]] == ["anox1", "anox2", "aer1", "aer2", "aer3"]
    assert entry["zones"][2] == {
        "name": "aer1",
        "volume": 6000.0,
        "aerated": True,
        "kla": 120.0,
        "do_setpoint": None,
    }
    assert (entry["internal_recycle"], entry["internal_recycle_to"]) == (RECYCLE, None)
    assert spec["connections"] == ["feed.out -> basin.in"]
    assert spec["streams"] == {"effluent": "basin.out"}
    q = Plant.from_spec(spec)
    assert q.to_spec() == spec
    y = p.initial_state()
    np.testing.assert_array_equal(np.asarray(q.derivative(y)), np.asarray(p.derivative(y)))
    p.to_spec(tmp_path / "tank.yaml")
    written = yaml.safe_load((tmp_path / "tank.yaml").read_text())
    assert written["units"]["basin"]["zones"] == entry["zones"]
    assert Plant.from_spec(tmp_path / "tank.yaml").to_spec() == spec


def test_a_tank_feeding_a_clarifier_with_do_control_round_trips(asm1):
    """The tank's ports wire like a unit's; a zone holding its DO gets its own
    controller, which the spec leaves out (it is derived again)."""
    from aquakin.plant import IdealClarifier, MixerUnit

    p = Plant("as", time_unit="d")
    p.add_unit(MixerUnit("front", ["fresh", "ras"], asm1))
    p.add_unit(
        ActivatedSludgeTank(
            "basin",
            asm1,
            [TankZone("anox", 1000.0), TankZone("aer", 3000.0, aerated=True, do_setpoint=2.0)],
            conditions=T,
        )
    )
    p.add_unit(IdealClarifier("clarifier", asm1, underflow_Q=500.0))
    p.add_influent("feed", _feed(asm1), to="front.fresh")
    p.connect("front", "basin")
    p.connect("basin.out", "clarifier")
    p.connect("clarifier.underflow", "front.ras")
    p.initial_state()  # derives the DO controller
    assert "basin_aer_aeration" in p.list_units()
    spec = p.to_spec()
    assert "basin_aer_aeration" not in spec["units"]
    assert spec["connections"] == [
        "feed.out -> front.fresh",
        "front.out -> basin.in",
        "basin.out -> clarifier.inlet",
        "clarifier.underflow -> front.ras",
    ]
    q = Plant.from_spec(spec)
    assert q.to_spec() == spec
    y = p.initial_state()
    np.testing.assert_array_equal(np.asarray(q.derivative(y)), np.asarray(p.derivative(y)))


def test_the_recycle_returns_to_the_zone_named(asm1):
    tank = ActivatedSludgeTank(
        "b", asm1, ZONES, conditions=T, aeration=Aeration(kla=1.0), internal_recycle=5.0,
        internal_recycle_to="anox2",
    )  # fmt: skip
    layout = tank.layout()
    assert ("b_recycle.internal_recycle", "b_anox2.internal_recycle") in layout.connections
    inputs = {u.name: u.input_ports for u in layout.units}
    assert inputs["b_anox1"] == ["in"] and inputs["b_anox2"] == ["in", "internal_recycle"]
    assert dict(layout.outputs) == {"out": "b_recycle.out"}
    assert dict(layout.inputs) == {"in": "b_anox1.in"}
    no_recycle = ActivatedSludgeTank("b", asm1, ZONES[:2], conditions=T).layout()
    assert dict(no_recycle.outputs) == {"out": "b_anox2.out"}
    assert [u.name for u in no_recycle.units] == ["b_anox1", "b_anox2"]


def test_a_zone_holding_its_do_keeps_the_tanks_other_aeration_settings(asm1):
    tank = ActivatedSludgeTank(
        "b",
        asm1,
        [TankZone("aer", 100.0, aerated=True, do_setpoint=1.5)],
        conditions=T,
        aeration=Aeration(kla_signal="kla", alpha=0.6, Kp=10.0),
    )
    (zone,) = tank.layout().units
    assert zone.aeration == Aeration(do_setpoint=1.5, alpha=0.6, Kp=10.0)


@pytest.mark.parametrize(
    ("zones", "kw", "message"),
    [
        ([], {}, "at least one zone"),
        ([TankZone("a", 1.0), TankZone("a", 1.0)], {}, "zone 'a' is named twice"),
        ([TankZone("a.b", 1.0)], {}, "zone name 'a.b'"),
        ([TankZone("aer", 1.0, aerated=True)], {}, "give it a kla or a do_setpoint"),
        ([TankZone("a", 1.0)], {"internal_recycle": 1.0}, "needs two zones or more"),
        ([TankZone("a", 1.0), TankZone("b", 1.0)], {"internal_recycle_to": "a"}, "internal_recycle is not"),
        (
            [TankZone("a", 1.0), TankZone("b", 1.0)],
            {"internal_recycle": 1.0, "internal_recycle_to": "b"},
            r"must be a zone before the last, one of \['a'\]",
        ),
        (
            [TankZone("a", 1.0), TankZone("recycle", 1.0)],
            {"internal_recycle": 1.0},
            "a zone named 'recycle'",
        ),
        (
            [TankZone("a", 1.0), TankZone("b", 1.0)],
            {"internal_recycle": 1.0, "input_port_names": ["internal_recycle"]},
            "is the internal recycle's",
        ),
    ],
)
def test_a_tank_that_cannot_be_built_is_refused(asm1, zones, kw, message):
    with pytest.raises(ValueError, match=message):
        ActivatedSludgeTank("b", asm1, zones, **kw)


@pytest.mark.parametrize(
    ("kw", "message"),
    [
        ({"volume": 0.0}, "volume"),
        ({"kla": 1.0, "do_setpoint": 1.0, "aerated": True}, "not both"),
        ({"kla": 1.0}, "is not aerated"),
    ],
)
def test_a_zone_that_cannot_be_built_is_refused(kw, message):
    with pytest.raises(ValueError, match=message):
        TankZone("z", **{"volume": 1.0, **kw})


def test_names_that_clash_are_refused_and_leave_the_plant_unchanged(asm1):
    p = Plant("p", time_unit="d")
    p.add_unit(CSTRUnit("basin_anox1", asm1, 1.0, ["in"], conditions=T))
    with pytest.raises(ValueError, match="adds the unit 'basin_anox1'"):
        p.add_unit(ActivatedSludgeTank("basin", asm1, ZONES[:2], conditions=T))
    assert p.list_units() == ["basin_anox1"] and p.connections == []
    p.add_unit(ActivatedSludgeTank("other", asm1, ZONES[:2], conditions=T))
    with pytest.raises(ValueError, match="already added"):
        p.add_unit(ActivatedSludgeTank("other", asm1, ZONES[:1], conditions=T))
    with pytest.raises(WiringError, match="is the name of an influent or a tank"):
        p.add_unit(CSTRUnit("other", asm1, 1.0, ["in"], conditions=T))
    with pytest.raises(WiringError, match="must start with a letter"):
        p.add_unit(ActivatedSludgeTank("a.b", asm1, ZONES[:1], conditions=T))
    p.add_influent("feed", _feed(asm1), to="other")
    with pytest.raises(WiringError, match="name of an influent or stream"):
        p.add_unit(ActivatedSludgeTank("feed", asm1, ZONES[:1], conditions=T))


def test_the_tanks_endpoints_are_its_ports(asm1):
    p = Plant("p", time_unit="d")
    p.add_unit(ActivatedSludgeTank("basin", asm1, ZONES[:2], ["a", "b"], conditions=T))
    assert p._parse_endpoint("basin.b", role="destination") == ("basin_anox1", "b")
    assert p._parse_endpoint("basin", role="source") == ("basin_anox2", "out")
    with pytest.raises(WiringError, match="omits the port"):
        p._parse_endpoint("basin", role="destination")
    with pytest.raises(UnknownPortError, match="no source port 'x'"):
        p._parse_endpoint("basin.x", role="source")


def test_a_spec_cannot_wire_a_zone_from_outside_the_tank(asm1):
    """A spec wires a tank through its ports only: a connection from a zone's
    outlet inside the tank cannot be written as the tank's. ``connect`` refuses
    it first, since that outlet already feeds the next zone (#1317); one put in
    the plant's connections another way is still refused by the writer."""
    p = Plant("p", time_unit="d")
    p.add_unit(ActivatedSludgeTank("basin", asm1, ZONES[:2], conditions=T))
    p.add_unit(CSTRUnit("side", asm1, 1.0, ["in"], conditions=T))
    with pytest.raises(WiringError, match=r"'basin_anox1\.out' already feeds 'basin_anox2\.in'"):
        p.connect("basin_anox1", "side")
    inner = next(c for c in p.connections if c.from_unit == "basin_anox1")
    p.connections.append(dataclasses.replace(inner, to_unit="side", to_port="in"))
    with pytest.raises(SpecError, match=r"'basin_anox1\.out' is inside unit 'basin'"):
        p.to_spec()


def test_following_the_zone_messages_advice_builds_the_tank(asm1):
    """An aerated zone with no aeration is told to give a kla or the tank an
    aeration; a kla on an unaerated zone, to set aerated. Doing so builds it."""
    with pytest.raises(ValueError, match="give the tank an aeration"):
        ActivatedSludgeTank("b", asm1, [TankZone("aer", 1.0, aerated=True)], conditions=T)
    tank = ActivatedSludgeTank(
        "b", asm1, [TankZone("aer", 1.0, aerated=True)], conditions=T, aeration=Aeration(kla=50.0)
    )
    assert tank.layout().units[0].aeration == Aeration(kla=50.0)
    with pytest.raises(ValueError, match="set aerated to aerate it"):
        TankZone("z", 1.0, kla=30.0)
    assert ActivatedSludgeTank("b", asm1, [TankZone("z", 1.0, aerated=True, kla=30.0)], conditions=T).layout().units[
        0
    ].aeration == Aeration(kla=30.0)


def test_a_tank_port_the_plant_cannot_address_is_refused(asm1):
    p = Plant("p", time_unit="d")
    with pytest.raises(WiringError, match=r"port of unit 'b': port name 'o\.x'"):
        p.add_unit(ActivatedSludgeTank("b", asm1, ZONES[:1], conditions=T, output_port="o.x"))
    assert p.list_units() == []
