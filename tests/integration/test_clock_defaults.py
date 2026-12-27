"""Defaults stated per day are given on the plant's clock (#1590).

``Aeration``'s PI tuning and kLa bounds, the ``DosingUnit`` PI defaults, the
headspace ``kla`` / ``k_p`` and a settling model's ``remix_rate`` are published
per day. Left unset, each is that value on the plant's clock: on an hour clock
``kla_max`` 360/d is 15/h. They used to be read as the plant's own numbers, so
the same tank held its DO setpoint on an hour clock (kLa allowed to 360/h) and
saturated at 360/d on a day clock. A value the user gives stays as given, and a
day clock reads the per-day defaults bit for bit.
"""

import dataclasses
import importlib
import pkgutil

import jax.numpy as jnp
import numpy as np
import pytest
import yaml

import aquakin.plant
from aquakin.plant import (
    ActivatedSludgeTank,
    CSTRUnit,
    DosingUnit,
    HeadspaceDigesterUnit,
    InfluentSeries,
    InterfaceSettling,
    LayeredSettling,
    Plant,
    Reagent,
    SBRPhase,
    SBRUnit,
    TankZone,
)
from aquakin.plant.catalog import load_model_file
from aquakin.plant.clock_defaults import PER_DAY, fill_mapping, on_clock, with_clock_defaults
from aquakin.plant.cstr import Aeration
from aquakin.plant.spec import spec_fingerprint
from aquakin.plant.units import unit_model
from tests.catalog_cases import MODEL_FILES

PER_CLOCK = {"d": 1.0, "h": 24.0}  # plant time units in a day
FEED = {"SS": 3000.0, "XS": 3000.0, "SNH": 100.0, "XB_H": 3000.0, "SALK": 7.0}
DAY_LOOP = (25.0, 0.002, 0.001, 120.0, 360.0)  # Kp, Ti, Tt, kla_offset, kla_max


def _aerated(asm1, clock, aeration):
    """A 1000 m³ tank fed 20000 m³/d of a feed whose oxygen demand the kLa
    bound limits, on ``clock`` (the feed is on the model's day clock)."""
    p = Plant("t", time_unit=clock)
    p.add_unit(CSTRUnit(name="tank", model=asm1, volume=1000.0, input_port_names=["inlet"],
                        conditions={"T": 293.15}, aeration=aeration))
    p.add_influent("feed", InfluentSeries.constant(asm1, FEED, Q=20000.0), to="tank.inlet")
    return p


def _loop(controller):
    return (controller.Kp, controller.Ti, controller.Tt, controller.offset, controller.out_max)


def test_a_per_day_default_on_another_clock_is_converted():
    """A rate is divided by the units in a day and a time multiplied: 360/d
    is 15/h and 0.25/min, 0.002 d is 0.048 h; on a day clock it is the value."""
    assert on_clock(360.0, -1, "h") == pytest.approx(15.0, rel=1e-15)
    assert on_clock(360.0, -1, "min") == pytest.approx(0.25, rel=1e-15)
    assert on_clock(0.002, 1, "h") == pytest.approx(0.048, rel=1e-15)
    assert on_clock(360.0, -1, "d") == 360.0
    assert on_clock(360.0, -1, None) == 360.0


@pytest.mark.parametrize("clock", ["d", "h"])
def test_a_closed_loop_aerations_defaults_are_on_the_plant_clock(asm1, clock):
    """The DO controller a default ``Aeration(do_setpoint=2)`` derives has the
    BSM2 tuning on the plant's clock: exactly the per-day numbers on a day clock,
    Kp/24, Ti*24, Tt*24, offset/24 and kla_max/24 on an hour clock."""
    p = _aerated(asm1, clock, Aeration(do_setpoint=2.0))
    p._build_state_layout()
    n = PER_CLOCK[clock]
    expected = (25.0 / n, 0.002 * n, 0.001 * n, 120.0 / n, 360.0 / n)
    if clock == "d":
        assert _loop(p.units["tank_aeration"]) == DAY_LOOP  # bit for bit
    np.testing.assert_allclose(_loop(p.units["tank_aeration"]), expected, rtol=1e-15)


def test_the_same_aerated_tank_saturates_alike_on_either_clock(asm1):
    """One physical plant on a day and an hour clock: the kLa bound, 360/d,
    limits the oxygen transfer on both, so the DO ends at the same 0.087
    rather than reaching the setpoint 2.0 on the hour clock (where the bound
    read as 360/h)."""
    end = {}
    for clock, n in PER_CLOCK.items():
        sol = _aerated(asm1, clock, Aeration(do_setpoint=2.0)).solve((0.0, 2.0 * n))
        end[clock] = float(sol.C_named("tank", "SO")[-1])
    # Measured 0.0874 on both clocks; well below the setpoint.
    assert end["d"] == pytest.approx(0.0874, rel=1e-3)
    assert end["h"] == pytest.approx(end["d"], rel=1e-6)


def test_a_given_loop_setting_stays_as_given_on_another_clock(asm1):
    """A value the user gives is on the plant's clock, as before: ``kla_max=360``
    on an hour clock is 360/h; only the settings left unset are converted."""
    p = _aerated(asm1, "h", Aeration(do_setpoint=2.0, kla_max=360.0, Kp=3.0))
    p._build_state_layout()
    c = p.units["tank_aeration"]
    assert (c.out_max, c.Kp) == (360.0, 3.0)
    assert c.Ti == pytest.approx(0.048, rel=1e-15)


@pytest.mark.parametrize("clock", ["d", "h"])
def test_a_feedback_doses_defaults_are_on_the_plant_clock(asm1, clock):
    """A feedback ``DosingUnit``'s derived controller has Kp 1, Ti 0.05 d, Tt
    0.02 d and a flow bound of 1e6 m³/d on the plant's clock."""
    p = Plant("dose", time_unit=clock)
    p.add_unit(DosingUnit("carbon", Reagent.from_species(asm1, SS=4e5), setpoint=1.0,
                          measured_species="SNO", sensor="tank"))
    p.add_unit(CSTRUnit(name="tank", model=asm1, volume=1000.0, input_port_names=["in"],
                        conditions={"T": 293.15}))
    p.add_influent("feed", InfluentSeries.constant(asm1, SNO=5.0, Q=1000.0), to="carbon.in")
    p.connect("carbon", "tank")
    p._build_state_layout()
    c = p.units["carbon_dosing"]
    n = PER_CLOCK[clock]
    np.testing.assert_allclose((c.Kp, c.Ti, c.Tt, c.out_max), (1.0 / n, 0.05 * n, 0.02 * n, 1e6 / n),
                               rtol=1e-15)


@pytest.mark.parametrize("clock", ["d", "h"])
def test_the_headspace_coefficients_are_on_the_plant_clock(plantwide_core, clock):
    """The headspace digester's ``kla`` (200/d) and ``k_p`` (5e4 m³/(d·bar))
    are its plant parameters on the plant's clock; standalone, the unit reads
    the per-day values."""
    unit = HeadspaceDigesterUnit(name="dig", model=plantwide_core, volume=10.0,
                                 conditions={"T": 308.15})
    standalone = unit._setpoint_values()
    assert (standalone["kla"], standalone["k_p"]) == (200.0, 5.0e4)
    p = Plant("hs", time_unit=clock)
    p.add_unit(unit)
    p.add_influent("feed", InfluentSeries.constant(plantwide_core, Q=1.0), to="dig.inlet")
    values = p.parameter_values()
    n = PER_CLOCK[clock]
    assert float(values[p.parameter_index("dig.kla")]) == pytest.approx(200.0 / n, rel=1e-15)
    assert float(values[p.parameter_index("dig.k_p")]) == pytest.approx(5.0e4 / n, rel=1e-15)


def _hour_tank_spec(aeration):
    return {
        "format": 2, "name": "tank", "models": {"asm1": {"source": "shipped"}},
        "options": {"time_unit": "h"},
        "units": {"tank": {"kind": "cstr", "model": "asm1", "volume": 1000.0,
                           "conditions": {"T": 288.15}, "aeration": aeration}},
        "connections": [],
    }


def test_a_spec_writes_the_converted_defaults_and_keeps_its_fingerprint():
    """``to_spec`` of an hour-clock plant writes each unset per-day default as
    the number it runs with (Kp 25/24, ...), and a hand-written spec that
    leaves them out has that saved spec's fingerprint, so its first save keeps
    it. A spec writing the old per-day number on the hour clock is another
    plant."""
    spec = _hour_tank_spec({"do_setpoint": 2.0})
    saved = Plant.from_spec(spec).to_spec()
    aer = saved["units"]["tank"]["aeration"]
    np.testing.assert_allclose([aer["Kp"], aer["Ti"], aer["Tt"], aer["kla_offset"], aer["kla_max"]],
                               [25.0 / 24, 0.048, 0.024, 5.0, 15.0], rtol=1e-15)
    assert spec_fingerprint(saved) == spec_fingerprint(spec)
    assert spec_fingerprint(_hour_tank_spec({"do_setpoint": 2.0, "kla_max": 360.0})) != spec_fingerprint(spec)


def test_a_settling_models_remix_rate_is_on_the_plant_clock(make_small_sbr_plant):
    """A settling model's ``remix_rate`` (1e3/d) is on the plant's clock: an
    SBR on a seconds clock re-mixes at 1e3/86400 per second; given, it stays."""
    plant = make_small_sbr_plant()  # its settling gives remix_rate=1.0
    sbr = plant.units["sbr"]
    sbr.settling = InterfaceSettling(v_settle=2.0, area=10.0)
    plant._build_state_layout()
    assert sbr.settling.remix_rate == pytest.approx(1.0e3 / 86400.0, rel=1e-15)
    given = make_small_sbr_plant()
    given._build_state_layout()
    assert given.units["sbr"].settling.remix_rate == 1.0


def test_a_day_plants_saved_spec_is_unchanged(asm1):
    """On a day clock the filled defaults are the per-day numbers themselves:
    the saved aeration holds 25, 0.002, 0.001, 120 and 360 exactly."""
    saved = _aerated(asm1, "d", Aeration(do_setpoint=2.0)).to_spec()
    aer = saved["units"]["tank"]["aeration"]
    assert (aer["Kp"], aer["Ti"], aer["Tt"], aer["kla_offset"], aer["kla_max"]) == DAY_LOOP



# --- One unit on two plants (#1796) ------------------------------------------

#: Each per-day field's setting left unset, in a unit that holds it. Between them
#: they reach every class with a per-day field (checked below).
def _tank(asm1, **loop):
    return CSTRUnit("u", asm1, 1000.0, ["in"], conditions={"T": 293.15},
                    aeration=Aeration(do_setpoint=2.0, **loop))


def _zoned_tank(asm1):
    return ActivatedSludgeTank("u", asm1, [TankZone("a", 500.0), TankZone("b", 500.0)],
                               conditions={"T": 293.15}, aeration=Aeration(do_setpoint=2.0))


def _sbr(asm1, settling):
    phases = [SBRPhase("fill", 0.1, feed=True, mixed=True), SBRPhase("settle", 0.05, settle=True),
              SBRPhase("decant", 0.05, decant=True)]
    return SBRUnit("u", asm1, phases, full_volume=1000.0, feed_flow=5000.0, decant_flow=10000.0,
                   feed="batch", settling=settling, conditions={"T": 293.15})


def _dose(asm1):
    return DosingUnit("u", Reagent.from_species(asm1, SS=4e5), setpoint=1.0,
                      measured_species="SNO", sensor="sensed")


def _headspace(asm1):
    model = load_model_file(MODEL_FILES["plantwide_core"])
    return HeadspaceDigesterUnit(name="u", model=model, volume=10.0, conditions={"T": 308.15})


REUSED = {
    "tank": _tank,
    "zoned_tank": _zoned_tank,
    "sbr_interface": lambda asm1: _sbr(asm1, InterfaceSettling(v_settle=2.0, area=10.0)),
    "sbr_layered": lambda asm1: _sbr(asm1, LayeredSettling(area=10.0)),
    "dose": _dose,
    "headspace": _headspace,
}


def _plant_of(unit, clock, asm1):
    """``unit`` on a plant of its own; a dose drains into the tank it senses."""
    p = Plant("one", time_unit=clock)
    p.add_unit(unit)
    model = unit_model(unit) if not isinstance(unit, ActivatedSludgeTank) else asm1
    for port in unit.input_ports if not isinstance(unit, ActivatedSludgeTank) else ["in"]:
        p.add_influent("feed", InfluentSeries.constant(model, Q=1000.0), to=f"u.{port}")
    if isinstance(unit, DosingUnit):
        p.add_unit(CSTRUnit("sensed", asm1, 1000.0, ["in"], conditions={"T": 293.15}))
        p.connect("u", "sensed")
    return p


def _clocked(plant):
    """Every setting of ``plant``'s units, derived controllers and groups that is
    a number, those of a nested setting too, with the clock factor of each unit."""
    plant._build_state_layout()
    out = {}
    groups = {f"group {n}": r.group for n, r in plant._unit_groups.items()}
    for name, unit in {**plant.units, **groups}.items():
        out[f"{name} rate factor"] = getattr(unit, "_rate_factor", None)
        for f in dataclasses.fields(unit):
            value = getattr(unit, f.name)
            nested = dataclasses.fields(value) if dataclasses.is_dataclass(value) else ()
            held = {f.name: value} | {f"{f.name}.{g.name}": getattr(value, g.name) for g in nested}
            out |= {f"{name}.{k}": v for k, v in held.items() if isinstance(v, float)}
    return out


def test_the_reused_units_reach_every_per_day_field(asm1):
    """Each class of ``aquakin.plant`` with a per-day field is the class of a unit
    above or of a setting it holds."""
    held = set()
    for build in REUSED.values():
        unit = build(asm1)
        held |= {type(unit)} | {type(getattr(unit, f.name)) for f in dataclasses.fields(unit)}
    declared = {
        cls
        for module in pkgutil.iter_modules(aquakin.plant.__path__, "aquakin.plant.")
        for cls in vars(importlib.import_module(module.name)).values()
        if isinstance(cls, type) and dataclasses.is_dataclass(cls)
        and any(PER_DAY in f.metadata for f in dataclasses.fields(cls))
    }
    assert len(declared) == 5 and declared <= held


@pytest.mark.parametrize("kind", sorted(REUSED))
def test_a_unit_on_a_second_plant_has_that_plants_defaults(asm1, kind):
    """#1796: a unit first on an hour clock kept the hour's defaults on a day-clock
    plant, a kLa bound of 15/d for 360/d. It reads as a new unit does on each
    plant, and on the first one again after the second has used it."""
    build = REUSED[kind]
    new = {clock: _clocked(_plant_of(build(asm1), clock, asm1)) for clock in ("h", "d")}
    assert new["h"] != new["d"]
    unit = build(asm1)
    hours = _plant_of(unit, "h", asm1)
    assert _clocked(hours) == new["h"]
    days = _plant_of(unit, "d", asm1)
    assert _clocked(days) == new["d"]
    assert _clocked(hours) == new["h"]


def test_a_value_the_user_gave_is_kept_on_a_second_plant(asm1):
    """A given setting stays, one equal to a filled default included; and one
    edited on the first plant, in place or in a copy of the filled aeration,
    is given."""
    unit = _tank(asm1, kla_max=15.0)  # the 360/d of an hour clock, given
    hours = _plant_of(unit, "h", asm1)
    hours._build_state_layout()
    unit.aeration = dataclasses.replace(unit.aeration, Kp=3.0)  # keeps the filled Ti, Tt
    hours._build_state_layout()
    assert (hours.units["u_aeration"].Kp, hours.units["u_aeration"].Ti) == (3.0, 0.002 * 24)
    days = _plant_of(unit, "d", asm1)
    days._build_state_layout()
    assert _loop(days.units["u_aeration"]) == (3.0, 0.002, 0.001, 120.0, 15.0)


def test_an_edit_after_adding_reaches_every_plant_the_unit_is_on(asm1):
    """The plant holds the unit given, not a copy: an edit made after both plants
    were built reaches both, its unset settings on each one's clock."""
    unit = _tank(asm1)
    plants = {clock: _plant_of(unit, clock, asm1) for clock in ("h", "d")}
    for plant in plants.values():
        plant._build_state_layout()
        assert plant.units["u"] is unit
    unit.aeration = Aeration(do_setpoint=1.0)
    for clock, plant in plants.items():
        plant._build_state_layout()
        controller, n = plant.units["u_aeration"], PER_CLOCK[clock]
        assert controller.setpoint == 1.0
        np.testing.assert_allclose(controller.out_max, 360.0 / n, rtol=1e-15)


def test_plants_sharing_a_tank_solve_as_plants_of_their_own(asm1):
    """The hour plant solved, then the day plant, then the hour plant again, from
    its compiled solve and from a new one: each gives the dissolved oxygen of a
    plant with its own tank, bit for bit."""
    def end(plant, **kw):
        span = PER_CLOCK[plant.time_unit]
        return float(plant.solve((0.0, span), **kw).C_named("tank", "SO")[-1])

    own = {c: end(_aerated(asm1, c, Aeration(do_setpoint=2.0))) for c in PER_CLOCK}
    hours = _aerated(asm1, "h", Aeration(do_setpoint=2.0))
    assert end(hours) == own["h"]
    days = Plant("t", time_unit="d")
    days.add_unit(hours.units["tank"])
    days.add_influent("feed", InfluentSeries.constant(asm1, FEED, Q=20000.0), to="tank.inlet")
    assert end(days) == own["d"]
    assert end(hours) == own["h"]
    hours._solve_cache.invalidate()  # compiled anew, reading the tank as it is now
    assert end(hours) == own["h"]


def test_a_filled_default_is_written_as_a_plain_number(asm1, tmp_path):
    """The spec of a plant that filled its defaults is plain data: it loads back
    with the numbers it ran with."""
    p = _plant_of(_tank(asm1), "h", asm1)
    p.to_spec(tmp_path / "plant.yaml")
    text = yaml.safe_load((tmp_path / "plant.yaml").read_text())
    aer = text["units"]["u"]["aeration"]
    assert (aer["kla_max"], type(aer["kla_max"])) == (15.0, float)
    assert type(p.to_spec()["units"]["u"]["aeration"]["kla_max"]) is float
    settling = fill_mapping(InterfaceSettling, {"area": 10.0, "remix_rate": None}, "h")
    assert settling == {"area": 10.0, "remix_rate": pytest.approx(1.0e3 / 24, rel=1e-15)}
    assert type(settling["remix_rate"]) is float


def test_a_benchmark_loop_takes_an_aeration_filled_on_another_clock(asm1):
    """BSM1's instruments build tank 5's controller and actuator from the aeration
    given: one an hour plant filled reads as a new one."""
    from aquakin.plant.bsm import bsm1_do_aeration, build_bsm1_closed_loop

    def bounds(aeration):
        p = build_bsm1_closed_loop(
            asm1, use_takacs=False, sensors="benchmark", aeration={"tank5": aeration}
        )
        return _loop(p.units["tank5_aeration"]), p.units["kla5_actuator"].out_max

    aeration = bsm1_do_aeration(Kp=None, Ti=None, Tt=None, kla_offset=None, kla_max=None)
    filled = with_clock_defaults(aeration, "h")
    assert filled.kla_max == 15.0
    assert bounds(filled) == bounds(aeration) == (DAY_LOOP, 360.0)


def _layered_sbr(asm1, clock, settling):
    """An asm1 SBR on ``clock`` with ``settling``, and its hour in clock units: an
    hour's fill, an hour's reaction, an hour's settling and an hour's decant."""
    from aquakin.plant import Plant, SBRPhase, SBRUnit

    per_day = {"d": 1.0, "h": 24.0, "s": 86400.0}[clock]  # clock units in a day
    hour = per_day / 24.0
    phases = [
        SBRPhase("fill", duration=hour, feed=True, kla=100.0 / per_day),
        SBRPhase("react", duration=hour, kla=100.0 / per_day),
        SBRPhase("settle", duration=hour, settle=True),
        SBRPhase("decant", duration=hour, decant=True),
    ]
    sbr = SBRUnit("sbr", asm1, phases=phases, full_volume=1000.0, feed_flow=7200.0 / per_day,
                  decant_flow=7200.0 / per_day, feed="storage", storage_volume=1500.0,
                  settling=settling,
                  conditions={"T": 288.15})  # fmt: skip
    plant = Plant("layered", time_unit=clock)
    plant.add_unit(sbr)
    feed = dict(SI=30.0, SS=70.0, XI=50.0, XS=200.0, XB_H=1500.0, SNH=30.0, SND=7.0, XND=10.0, SALK=7.0)
    plant.add_influent("feed", asm1.influent(feed, Q=3600.0), to="sbr.feed")
    return plant, hour


def _decanted_tss(asm1, plant, hour):
    """The mean TSS (g/m³) the SBR of :func:`_layered_sbr` decants."""
    from aquakin.plant.metrics import derived_TSS

    t = jnp.linspace(3.0 * hour, 4.0 * hour, 21)
    sol = plant.solve((0.0, 4.0 * hour), t_eval=jnp.concatenate([jnp.zeros(1), t]))
    out = sol.stream("sbr.effluent")
    q, tss = np.asarray(out.Q)[1:], np.asarray(derived_TSS(out.C, asm1))[1:]
    return float((q * tss).sum() / q.sum())


def test_a_layered_settlers_default_velocity_is_on_the_plant_clock(asm1):
    """The layered settler's default ``v_settle`` (100 m/d) is on the plant's
    clock (#2060): an SBR decants the same solids whether its plant runs in
    days, hours or seconds. On hours it once settled 24 times too fast. The
    three are adaptive solves of one system on scaled time axes, so they agree
    to a decade above the solver's tolerance."""
    from aquakin.plant import LayeredSettling

    decants = {clock: _decanted_tss(asm1, *_layered_sbr(asm1, clock, LayeredSettling(area=250.0)))
               for clock in ("d", "h", "s")}
    assert decants["h"] == pytest.approx(decants["d"], rel=1e-5)
    assert decants["s"] == pytest.approx(decants["d"], rel=1e-5)


def test_a_settler_edited_after_a_solve_is_the_one_the_plant_uses(asm1):
    """The plant fills the settler's unset defaults in the object it was given, not
    in a copy: an edit of that object after a solve was ignored, with no message.
    It now gives what a plant built with the edited value does."""
    from aquakin.plant import LayeredSettling

    settler = LayeredSettling(area=250.0)
    plant, hour = _layered_sbr(asm1, "h", settler)
    before = _decanted_tss(asm1, plant, hour)
    assert plant.units["sbr"].settling is settler
    settler.v_settle = 200.0
    edited = _decanted_tss(asm1, plant, hour)
    built = _decanted_tss(asm1, *_layered_sbr(asm1, "h", LayeredSettling(area=250.0, v_settle=200.0)))
    assert edited == pytest.approx(built, rel=1e-9)
    assert abs(edited - before) > 1e-3 * before


def test_a_settler_on_two_plants_reads_the_clock_of_the_one_solved(asm1):
    """One settler object on a daily and an hourly plant: each solve puts its
    defaults on that plant's clock, so both decant the same."""
    from aquakin.plant import LayeredSettling

    settler = LayeredSettling(area=250.0)
    daily, hourly = _layered_sbr(asm1, "d", settler), _layered_sbr(asm1, "h", settler)
    first = _decanted_tss(asm1, *daily)
    assert _decanted_tss(asm1, *hourly) == pytest.approx(first, rel=1e-5)
    assert _decanted_tss(asm1, *daily) == pytest.approx(first, rel=1e-9)


#: Defaults with a time in their unit that are not on the plant's clock, each
#: with the reason it need not be (#2060).
PER_DAY_EXEMPT = {
    # The BSM2 builder's settings: build_bsm2 always builds on a day clock.
    "aquakin.plant.bsm.bsm2.ExternalCarbon.flow": "the BSM2 builder's plant runs on days",
    "aquakin.plant.bsm.bsm2.InfluentBypass.threshold": "the BSM2 builder's plant runs on days",
    # The whole biofilm right-hand side, diffusion included, is in the model's
    # time and scaled to the plant's clock with the kinetics (_scale_rates).
    "aquakin.plant.ifas.IFASUnit.diffusivity": "per the model's time, scaled with the biofilm's rates",
}


def test_every_default_with_a_time_in_its_unit_is_on_the_plant_clock():
    """Each setting of a plant class whose help gives a unit with a time in it
    (``m/d``, ``1/d``, ``d``) and whose default is a finite number is declared
    with ``day_default``, so the plant states it on its clock, unless it is
    listed with its reason. The layered settler's ``v_settle`` was missed
    (#2060); a default added the same way fails here."""
    from aquakin.plant.catalog import _docstring_parts
    from tests.one_unit_plants import time_power

    plain = set()
    for module in pkgutil.walk_packages(aquakin.plant.__path__, "aquakin.plant."):
        for cls in vars(importlib.import_module(module.name)).values():
            if not (isinstance(cls, type) and dataclasses.is_dataclass(cls) and cls.__module__ == module.name):
                continue
            help_of = _docstring_parts(cls)[1]
            for f in dataclasses.fields(cls):
                default = f.default
                if PER_DAY in f.metadata or isinstance(default, bool) or not isinstance(default, (int, float)):
                    continue
                if default != 0 and np.isfinite(default) and time_power(help_of.get(f.name, "")):
                    plain.add(f"{cls.__module__}.{cls.__qualname__}.{f.name}")
    assert plain == set(PER_DAY_EXEMPT)
