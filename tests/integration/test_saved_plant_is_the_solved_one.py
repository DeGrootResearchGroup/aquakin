"""A plant changed after it was built is saved as it is solved (#2040).

A user changes a plant in place: a unit's setting assigned, ``set_temperature``,
a zone of an activated-sludge tank. The next solve uses the change, so the file
``to_spec`` writes must hold it, and the plant opened from that file must be the
one that was solved. Each test changes a plant, saves it, opens the file and
compares the two plants' states and time derivatives, which every solve is made of.
"""

import dataclasses
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aquakin import OptimizerConfig
from aquakin.plant import ActivatedSludgeTank, Aeration, MBRUnit, TankZone, evaluate_plant
from aquakin.plant.compiled import CompiledPlant
from aquakin.plant.derived import settings
from aquakin.plant.errors import WiringError
from aquakin.plant.plant import Plant
from aquakin.plant.spec import SpecError
from aquakin.plant.unit_group import group_as_solved
from tests.integration.test_operating_parameters import (  # noqa: F401  (build: the fixture)
    CASES,
    build,
)


def _response(plant):
    """The plant's initial state, its time derivative off that state at two
    times, and its parameter values: what a solve starts from and integrates."""
    y = plant.initial_state()
    moved = y * jnp.linspace(0.7, 1.3, y.shape[0]) + 0.01
    return [np.asarray(v) for v in (y, plant.default_parameters(),
                                    *(plant.derivative(moved, t=t) for t in (0.0, 0.3)))]


def _same(a, b):
    return all(x.shape == z.shape and np.array_equal(x, z) for x, z in zip(a, b, strict=True))


def _reopened(plant, folder):
    plant.to_spec(folder / "flowsheet.yaml")
    return Plant.from_spec(folder / "flowsheet.yaml")


# --- every number of every kind of unit -------------------------------------------


def _edits(unit):
    """``(setting, edited value)`` for each number among a unit's settings, on
    its own or in a mapping, a fifth smaller, so a fraction stays one (a whole
    number one larger)."""
    def changed(v):
        return v + 1 if isinstance(v, int) else 0.8 * v

    def is_number(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v) and v

    for name, value in settings(unit).items():
        if is_number(value):
            yield name, changed(value)
        elif isinstance(value, dict) and len(value) > 1 and sum(value.values()) == pytest.approx(1.0):
            (a, x), (b, y), *_ = value.items()  # shares of one flow: move some between two
            yield f"{name}[{a}]", {**value, a: 0.8 * x, b: y + 0.2 * x}
        elif isinstance(value, dict):
            for key, item in value.items():
                if is_number(item):
                    yield f"{name}[{key}]", {**value, key: changed(item)}
        elif dataclasses.is_dataclass(value) and isinstance(value, Aeration):
            for f in ("kla", "do_setpoint", "do_sat", "alpha", "beta"):
                if is_number(getattr(value, f)):
                    yield f"{name}.{f}", dataclasses.replace(value, **{f: changed(getattr(value, f))})


@pytest.mark.parametrize("case_id", CASES)
def test_a_setting_edited_in_place_is_solved_and_saved_alike(case_id, build, tmp_path):  # noqa: F811  (the fixture)
    """Each number of each unit, edited alone: the plant from the saved file has
    the edited plant's state, parameters and derivative. An edit the unit refuses
    must be refused by the solve and the file alike."""
    moved = 0
    plant = build(CASES[case_id])
    before = _response(plant)
    names = [n for n in plant.units if n not in plant._derived_units]
    for name in names:
        for setting, value in list(_edits(plant.units[name])):
            unit = plant.units[name]
            field = setting.split("[")[0].split(".")[0]
            given = getattr(unit, field)
            setattr(unit, field, value)
            try:
                solved = _response(plant)
            except ValueError as refusal:
                with pytest.raises(ValueError, match=re.escape(str(refusal))):
                    plant.to_spec()
            else:
                assert _same(solved, _response(_reopened(plant, tmp_path))), f"{name}.{setting}"
                moved += not _same(solved, before)
            setattr(unit, field, given)
    assert moved > 0
    assert _same(_response(plant), before)


@pytest.mark.parametrize("case_id", CASES)
def test_a_value_the_constructor_refuses_is_refused_after_an_edit(case_id, build):  # noqa: F811  (the fixture)
    """Each number of each unit made negative, and made a thousand times
    larger: where the constructor refuses the value, so do the solve and the save
    of a plant whose unit was edited to it, until the edit is undone (#2046)."""
    plant = build(CASES[case_id])
    before = _response(plant)
    refused = 0
    for name in [n for n in plant.units if n not in plant._derived_units]:
        for setting, value in settings(plant.units[name]).items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            for impossible in (-abs(value) - 1, 1000 * abs(value) + 1):
                unit = plant.units[name]
                try:
                    dataclasses.replace(unit, **{setting: impossible})
                except ValueError as exc:
                    message = str(exc)
                else:
                    continue
                refused += 1
                setattr(unit, setting, impossible)
                for use in (plant.initial_state, plant.to_spec, plant.initial_state):
                    with pytest.raises(ValueError) as caught:
                        use()
                    assert message in str(caught.value) and name in str(caught.value)
                setattr(unit, setting, value)
    if case_id in {"mbr", "ideal_clarifier", "thickener", "primary_clarifier", "takacs"}:
        assert refused > 0
    assert _same(_response(plant), before)


@pytest.mark.parametrize("case_id", CASES)
def test_a_parameter_meets_the_constructors_limits(case_id, build):  # noqa: F811  (the fixture)
    """What a unit's constructor refuses of a setting, ``parameter_values`` (and
    so a scenario or a sweep, which build their parameters with it) refuses of the
    parameter of that name; a value it accepts passes."""
    plant = build(CASES[case_id])
    for name in plant.parameter_names():
        owner, _, setting = name.partition(".")
        unit = plant.units.get(owner)
        value = getattr(unit, setting, None)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        plant.parameter_values({name: value})
        for given in (-abs(value) - 1, 1000 * abs(value) + 1):
            try:
                dataclasses.replace(unit, **{setting: given})
            except ValueError as exc:
                with pytest.raises(ValueError) as caught:
                    plant.parameter_values({name: given})
                assert str(exc) in str(caught.value)
            else:
                plant.parameter_values({name: given})


@pytest.mark.parametrize(("case_id", "name", "message"), [
    ("aerated_tank", "tank.kla", "Aeration kla must be >= 0"),
    ("aerated_tank", "tank.alpha", "Aeration alpha must be >= 0"),
    ("aerated_sbr", "sbr.beta", "SBRAeration beta must be >= 0"),
    ("ideal_clarifier", "clar.capture_efficiency", r"capture_efficiency must be in \[0, 1\]"),
])
def test_an_impossible_value_in_a_parameter_vector_is_refused(case_id, name, message, build):  # noqa: F811  (the fixture)
    """A kLa of -5 ran without a word and drove the oxygen below zero (#2046). A
    value inside an aeration spec counts, given by name or by its index in the
    vector a solve takes; a vector accepted before is not a way round an edit."""
    plant = build(CASES[case_id])
    with pytest.raises(ValueError, match=message):
        plant.parameter_values({name: -5.0})
    vector = plant.default_parameters().at[plant.parameter_index(name)].set(-5.0)
    for _ in range(2):
        with pytest.raises(ValueError, match=message):
            plant.solve((0.0, 0.1), params=vector)
    with pytest.raises(ValueError, match=message):
        plant.steady_state(vector)


def test_shares_that_no_longer_sum_to_one_are_refused(simple_model):
    plant = CASES["ratio_splitter"].build(simple_model)
    plant.initial_state()
    unit = plant.units["split"]
    unit.output_port_ratios = {k: 2 * v for k, v in unit.output_port_ratios.items()}
    with pytest.raises(ValueError, match="'split' ratios must sum to 1"):
        plant.solve((0.0, 1.0))


# --- an activated-sludge tank's zones ------------------------------------------------


ZONES = [TankZone("anox", 500.0), TankZone("aer1", 800.0, aerated=True),
         TankZone("aer2", 900.0, aerated=True, kla=60.0)]
FEED = {"SS": 60.0, "XS": 100.0, "XB_H": 300.0, "XB_A": 30.0, "SO": 1.0, "SNO": 5.0, "SNH": 30.0,
        "SALK": 7.0}


def _basin(asm1, time_unit="d", **settings):
    plant = Plant("works", time_unit=time_unit)
    tank = ActivatedSludgeTank("basin", asm1, **{
        "zones": ZONES, "conditions": {"T": 293.15}, "aeration": Aeration(kla=120.0, alpha=0.7),
        "internal_recycle": 4000.0, **settings})
    plant.add_unit(tank)
    plant.add_influent("feed", asm1.influent(FEED, Q=2000.0), to="basin.in")
    return plant, tank


def _set(unit, **values):
    def edit(plant):
        for name, value in values.items():
            setattr(plant.units[unit], name, value)
    return edit


def _every_zone(plant):
    for z in ("anox", "aer1", "aer2"):
        plant.units[f"basin_{z}"].conditions["T"] = 283.15


def _share(**changes):
    """Change a setting every aerated zone shares."""
    def edit(plant):
        for z in ("aer1", "aer2"):
            unit = plant.units[f"basin_{z}"]
            unit.aeration = dataclasses.replace(unit.aeration, **changes)
    return edit


ZONE_EDITS = {
    "set_temperature": lambda p: p.set_temperature(10.0),
    "every zone's conditions": _every_zone,
    "a volume": _set("basin_aer1", volume=1500.0),
    "a zone's kla": lambda p: _set("basin_aer1", aeration=dataclasses.replace(
        p.units["basin_aer1"].aeration, kla=200.0))(p),
    "the kla a zone was given": lambda p: _set("basin_aer2", aeration=dataclasses.replace(
        p.units["basin_aer2"].aeration, kla=90.0))(p),
    "a zone's DO control": lambda p: _set("basin_aer1", aeration=dataclasses.replace(
        p.units["basin_aer1"].aeration, kla=None, do_setpoint=1.5))(p),
    "an anoxic zone aerated": _set("basin_anox", aeration=Aeration(kla=30.0, alpha=0.7)),
    "an aerated zone not": _set("basin_aer2", aeration=None),
    "no zone aerated": lambda p: (_set("basin_aer1", aeration=None)(p),
                                  _set("basin_aer2", aeration=None)(p)),
    "alpha in every zone": _share(alpha=0.5),
    "the recycle": _set("basin_recycle", output_port_flows={"internal_recycle": 9000.0}),
    "the recycle on a schedule": _set(
        "basin_recycle", output_port_flows={"internal_recycle": "4000 + 1000*sin(2*pi*t)"}),
    "volumes made parameters": lambda p: [
        setattr(p.units[f"basin_{z}"], "size_parameters", True) for z in ("anox", "aer1", "aer2")],
}


@pytest.mark.parametrize("edit", ZONE_EDITS)
def test_an_edited_zone_is_saved_as_it_is_solved(asm1, edit, tmp_path):
    """A zone, the recycle pump or the temperature changed on the plant: the
    solve had the change and the file the tank as it was first given."""
    plant, _ = _basin(asm1)
    before = _response(plant)
    ZONE_EDITS[edit](plant)
    solved = _response(plant)
    assert not _same(solved, before)
    reopened = _reopened(plant, tmp_path)
    assert _same(solved, _response(reopened))
    assert reopened.to_spec() == plant.to_spec()


def test_the_saved_temperature_gives_the_cold_plants_ammonia(asm1, tmp_path):
    """The report's own case: the plant cooled to 10 °C and the file opened
    again reach one ammonia, well above the 20 °C plant's."""
    def ammonia(plant):
        state = plant.states_by_unit(plant.steady_state().state)["basin_aer2"]
        return float(state[asm1.species_index["SNH"]])

    plant, _ = _basin(asm1)
    warm = ammonia(plant)
    plant.set_temperature(10.0)
    cold = ammonia(plant)
    assert cold > 1.2 * warm
    assert ammonia(_reopened(plant, tmp_path)) == pytest.approx(cold, rel=1e-9)


def test_a_loops_tuning_not_given_is_not_an_edit(asm1, tmp_path):
    """On an hour clock the plant fills in a DO loop's unset tuning; the zones
    then still say what the tank does, and an edited volume is saved."""
    zones = [TankZone("a", 100.0, aerated=True, do_setpoint=2.0), TankZone("b", 100.0)]
    plant, _ = _basin(asm1, "h", zones=zones, aeration=None, internal_recycle=None)
    plant.default_parameters()  # fills them in
    plant.units["basin_b"].volume = 250.0
    solved = _response(plant)
    reopened = _reopened(plant, tmp_path)
    assert reopened.to_spec()["units"]["basin"]["zones"][1]["volume"] == 250.0
    assert _same(solved, _response(reopened))


@pytest.mark.parametrize(("edit", "named"), [
    (lambda p: p.set_temperature(10.0, units=["basin_aer1"]), "basin_aer1.conditions"),
    (lambda p: _set("basin_aer1", aeration=dataclasses.replace(
        p.units["basin_aer1"].aeration, alpha=0.4))(p), "basin_aer1.aeration"),
    (lambda p: _set("basin_aer1", aeration=dataclasses.replace(
        p.units["basin_aer1"].aeration, kla=None, kla_signal="air"))(p), None),
])
def test_what_a_tank_cannot_say_of_a_zone(asm1, edit, named, tmp_path):
    """A difference between zones that a tank has no setting for is refused by
    name, not lost; a zone read from a control signal is one it can say, with the
    other zones giving their own kLa."""
    plant, _ = _basin(asm1)
    edit(plant)
    if named is None:
        zones = plant.to_spec()["units"]["basin"]["zones"]
        assert [z["kla"] for z in zones] == [None, None, 60.0]
        return
    with pytest.raises(SpecError, match=f"'basin' is written to a file as one tank.*{named}"):
        plant.to_spec(tmp_path / "flowsheet.yaml")


# --- edits of what the plant does not solve ----------------------------------------------


@pytest.mark.parametrize("use", ["solve", "to_spec"])
def test_an_edit_of_a_controller_the_plant_made_is_refused(asm1, use):
    """The plant makes ``basin_aer1_aeration`` from the zone's aeration, and used
    to make it again over the edit (#2048). The loop set on the zone is taken, even
    after the refused edit; the controller's parameter still moves the solve."""
    plant, _ = _basin(asm1, aeration=Aeration(do_setpoint=2.0))
    plant.default_parameters()
    act = {"solve": lambda: plant.solve((0.0, 0.01)), "to_spec": plant.to_spec}[use]
    controller = plant.units["basin_aer1_aeration"]
    controller.setpoint = 1.0
    for _ in range(2):
        with pytest.raises(WiringError, match=r"'basin_aer1_aeration'.*setpoint would be undone.*'basin_aer1'"):
            act()
    zone = plant.units["basin_aer1"]
    zone.aeration = dataclasses.replace(zone.aeration, do_setpoint=1.0)
    act()
    assert float(plant.parameter_values()[plant.parameter_index("basin_aer1_aeration.setpoint")]) == 1.0


@pytest.mark.parametrize("use", ["solve", "to_spec"])
def test_an_edit_of_the_tank_object_is_refused_unless_the_zones_have_it(asm1, use):
    plant, tank = _basin(asm1)
    act = {"solve": lambda: plant.solve((0.0, 0.01)), "to_spec": plant.to_spec}[use]
    act()
    tank.internal_recycle = 9000.0
    with pytest.raises(WiringError, match=r"'basin' was changed after.*\(internal_recycle\).*basin_recycle"):
        act()
    plant.units["basin_recycle"].output_port_flows = {"internal_recycle": 9000.0}
    act()  # the tank and the pump now say the same
    assert plant.to_spec()["units"]["basin"]["internal_recycle"] == 9000.0


def test_one_tank_object_changed_between_plants_builds_each_of_them(asm1):
    """A sweep that changes the tank and adds it to a new plant each time: every
    plant runs and saves the tank as it was added. A change made after the last of
    them is in none, so each refuses it."""
    tank, plants = _basin(asm1)[1], []
    recycles = (1000.0, 4000.0, 9000.0)
    for recycle in recycles:
        tank.internal_recycle = recycle
        plant = Plant("works", time_unit="d")
        plant.add_unit(tank)
        plant.add_influent("feed", asm1.influent(FEED, Q=2000.0), to="basin.in")
        plants.append(plant)
    for plant, recycle in zip(plants, recycles, strict=True):
        own, _ = _basin(asm1, internal_recycle=recycle)
        ends = [np.asarray(p.solve((0.0, 0.05)).state[-1]) for p in (plant, own)]
        np.testing.assert_allclose(*ends, rtol=1e-9)
        assert plant.to_spec()["units"]["basin"]["internal_recycle"] == recycle
    tank.internal_recycle = 500.0
    for plant in plants:
        with pytest.raises(WiringError, match=r"'basin' was changed after.*give it a tank .*of its own"):
            plant.solve((0.0, 0.05))
    Plant("next", time_unit="d").add_unit(tank)  # the change was meant for this one
    plants[0].solve((0.0, 0.05))


def test_a_conditions_dict_changed_between_plants_builds_each_of_them(asm1):
    """As with one tank object, though each plant has a tank of its own. A dict
    that is only equal to another tank's is not the same one, and a new dict given
    to a tank already added is a change of that tank."""
    shared = {"T": 293.15}
    (cool, _), warm_dict = _basin(asm1, conditions=shared), dict(shared)
    shared["T"] = 283.15
    with pytest.raises(WiringError, match=r"'basin' was changed after.*\(conditions\)"):
        cool.solve((0.0, 0.05))
    cold, tank = _basin(asm1, conditions=shared)
    for plant, T in ((cool, 293.15), (cold, 283.15)):
        own, _ = _basin(asm1, conditions={"T": T})
        ends = [np.asarray(p.solve((0.0, 0.05)).state[-1]) for p in (plant, own)]
        np.testing.assert_allclose(*ends, rtol=1e-9)
        assert plant.to_spec()["units"]["basin"]["conditions"] == {"T": T}
    tank.conditions = warm_dict
    _basin(asm1, conditions=warm_dict)
    with pytest.raises(WiringError, match=r"'basin' was changed after.*\(conditions\)"):
        cold.solve((0.0, 0.05))


@pytest.mark.parametrize(("setting", "value"), [("Kp", 30.0), ("out_max", 100.0), ("use_antiwindup", False)])
def test_the_refusal_of_a_controller_edit_names_only_what_exists(asm1, setting, value):
    """A parameter is offered only for a setting that is one."""
    plant, _ = _basin(asm1, aeration=Aeration(do_setpoint=2.0))
    names = plant.parameter_names()
    setattr(plant.units["basin_aer1_aeration"], setting, value)
    with pytest.raises(WiringError, match=f"its {setting} would be undone") as caught:
        plant.initial_state()
    offered = re.findall(r"parameter_values\(\{'([^']+)'", str(caught.value))
    assert offered == (["basin_aer1_aeration.Kp"] if setting == "Kp" else [])
    assert set(offered) <= set(names)


def test_a_solution_reads_the_same_after_the_tank_object_is_changed(asm1):
    """It keeps the plant it was solved on, which the change is no part of."""
    plant, tank = _basin(asm1)
    solution = plant.solve((0.0, 0.05), t_eval=np.linspace(0.0, 0.05, 5))
    before = np.asarray(solution.stream("basin.out").C)
    tank.internal_recycle = 9000.0
    np.testing.assert_array_equal(np.asarray(solution.stream("basin.out").C), before)
    evaluate_plant(plant, solution)
    plant.mass_balance(solution)
    solution.plant.solve((0.0, 0.05))
    assert solution.plant.to_spec()["units"]["basin"]["internal_recycle"] == 4000.0


# --- the limits where values are traced, or searched ------------------------------------


def test_the_limits_do_not_stop_a_gradient_or_a_jitted_sweep(asm1):
    """A parameter being differentiated or swept inside ``jax.jit`` holds no
    number to check: the solve of an edited unit runs there, its edit is still
    checked, and the gradient by the zone's kLa is a central difference's."""
    plant, _ = _basin(asm1, internal_recycle=None)
    plant.units["basin_aer1"].volume = 1000.0
    base = plant.default_parameters()
    i = plant.parameter_index("basin_aer1.kla")
    j = asm1.species_index["SO"]

    def oxygen(kla):
        sol = plant.solve((0.0, 0.05), params=base.at[i].set(kla))
        return plant.states_by_unit(sol.state[-1])["basin_aer1"][j]

    slope = float(jax.jit(jax.grad(oxygen))(120.0))
    assert slope == pytest.approx(float(oxygen(121.0) - oxygen(119.0)) / 2.0, rel=1e-3)
    swept = jax.jit(jax.vmap(oxygen))(jnp.array([60.0, 120.0]))
    assert float(swept[1]) == pytest.approx(float(oxygen(120.0)), rel=1e-6)

    plant.units["basin_aer1"].volume = -1.0
    with pytest.raises(ValueError, match="basin_aer1: volume must be a positive number"):
        jax.jit(oxygen)(120.0)


def test_a_fit_bound_a_unit_cannot_run_at_is_refused_before_a_solve(simple_model, monkeypatch):
    """A range that holds no value the unit takes; one that is only too wide is
    narrowed to what it takes."""
    plant = CASES["ideal_clarifier"].build(simple_model)
    name = "clar.capture_efficiency"

    def fit(pair):
        return plant.calibrate(
            jnp.ones((2, 1)), jnp.array([0.5, 1.0]), [name], target="clar.overflow",
            observed_channels=["B"], t_span=(0.0, 1.0), optimizer=OptimizerConfig(bounds={name: pair}))

    def solve(*_, **__):
        raise RuntimeError("solved")

    monkeypatch.setattr(CompiledPlant, "solve", solve)
    for pair in ((1.5, 2.0), (-2.0, -0.5)):
        with pytest.raises(ValueError, match=rf"of '{name}' hold no value .* 0 to 1"):
            fit(pair)
    for pair in ((0.5, 0.9), (-0.2, 1.5)):  # these get as far as a solve
        with pytest.raises(RuntimeError, match="solved"):
            fit(pair)


def test_a_zone_replaced_by_another_kind_of_unit_is_refused(asm1):
    """A tank's zones are plain tanks: a membrane reactor put in place of one is
    named, since the tank's entry in a file cannot hold it."""
    plant, _ = _basin(asm1)
    plant.units["basin_aer2"] = MBRUnit(
        "basin_aer2", asm1, volume=900.0, conditions={"T": 293.15}, particulate_species=["XB_H"])
    with pytest.raises(SpecError, match="cannot say basin_aer2:"):
        plant.to_spec()


def test_a_group_that_cannot_be_read_back_is_given_as_added(asm1):
    """A user's own group without ``read_back`` is taken as it was added."""
    tank = _basin(asm1)[1]

    class Pair:
        name = "pair"
        input_ports, output_ports = ["in"], ["out"]

        def layout(self):
            return dataclasses.replace(tank, name="pair").layout()

    plant = Plant("works", time_unit="d")
    plant.add_unit(Pair())
    plant.units["pair_aer1"].volume = 1.0
    group, lost = group_as_solved(plant, "pair")
    assert isinstance(group, Pair) and lost == []
