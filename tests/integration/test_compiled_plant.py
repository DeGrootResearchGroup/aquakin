"""``Plant.compile``: a plant's structure built once, and never changed.

A compiled plant solves as its plant does, bit for bit; no edit of the plant
reaches it, whatever the edited value is held in; and an edit of the compiled
plant itself is refused.
"""

import copy
import dataclasses
import functools
import threading
import warnings
from collections import deque
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant import (
    ActivatedSludgeTank,
    Aeration,
    CSTRUnit,
    DosingUnit,
    HeatBalanceTemperature,
    HydraulicDelayUnit,
    IdealClarifier,
    InterfaceSettling,
    MixerUnit,
    Plant,
    Reagent,
    SetpointSplitter,
    TankZone,
)
from aquakin.plant.compiled import CompiledPlant
from aquakin.plant.errors import WiringError
from aquakin.plant.influent import InfluentSeries
from aquakin.plant.layout import ReadOnlyMapping
from aquakin.plant.units import StatelessUnit
from tests.one_unit_plants import CASES, one_unit_plant
from tests.tracer_leaks import held_tracers

T_EVAL = jnp.linspace(0.0, 20.0, 5)


def _feed(model, Q=10.0):
    return InfluentSeries(
        t=np.array([0.0, 100.0]),
        Q=np.broadcast_to(Q, 2).astype(float),
        C=np.tile([1.0, 0.0], (2, 1)),
        model=model,
    )


def _tank(model, name="a", volume=100.0, **settings):
    return CSTRUnit(
        name=name,
        model=model,
        volume=volume,
        input_port_names=["inlet"],
        conditions={"T": 293.15},
        **settings,
    )


def _pair(model, first=None):
    """Two tanks in series, fed 10 m3/s of A = 1."""
    plant = Plant("pair", time_unit="s")
    plant.add_unit(_tank(model) if first is None else first)
    plant.add_unit(_tank(model, "b", 300.0))
    plant.connect("a", "b")
    plant.add_influent("feed", _feed(model), to="a")
    return plant


def _states(plant):
    return np.asarray(plant.solve((0.0, 20.0), t_eval=T_EVAL).state)


@pytest.mark.parametrize("kind", sorted(CASES))
def test_a_compiled_plant_evaluates_as_its_plant(kind):
    """For a plant around one unit of each catalogue kind: the initial state,
    the parameters and their names, the right-hand side and its Jacobian."""
    plant = one_unit_plant(kind).plant
    y0, params = plant.initial_state(), plant.default_parameters()
    compiled = plant.compile()
    np.testing.assert_array_equal(np.asarray(compiled.initial_state()), np.asarray(y0))
    np.testing.assert_array_equal(np.asarray(compiled.default_parameters()), np.asarray(params))
    assert compiled.parameter_names() == plant.parameter_names()
    assert compiled.state_names() == plant.state_names()
    assert all(compiled.units[name] is not unit for name, unit in plant.units.items())

    def rhs(p):
        return jax.jit(lambda y: p._rhs(jnp.asarray(0.05), y, params))

    np.testing.assert_array_equal(np.asarray(rhs(compiled)(y0)), np.asarray(rhs(plant)(y0)))
    if y0.size:
        np.testing.assert_array_equal(
            np.asarray(jax.jacfwd(rhs(compiled))(y0)), np.asarray(jax.jacfwd(rhs(plant))(y0))
        )


def test_a_compiled_plant_solves_and_reads_as_its_plant(sbr_model):
    """The solve, a steady state, a gradient and the mass balance are the
    plant's, bit for bit, and its solution holds the compiled plant itself."""
    plant = _pair(sbr_model)
    compiled = plant.compile()
    ours, theirs = (p.solve((0.0, 20.0), t_eval=T_EVAL) for p in (compiled, plant))
    np.testing.assert_array_equal(np.asarray(ours.state), np.asarray(theirs.state))
    assert ours.plant is compiled
    np.testing.assert_array_equal(
        np.asarray(plant.stream(ours, "b.out").C), np.asarray(theirs.stream("b.out").C)
    )
    a, b = (p.mass_balance(s, components=("COD",))["COD"] for p, s in ((compiled, ours), (plant, theirs)))
    assert (a.inflow, a.outflow, a.accumulation) == (b.inflow, b.outflow, b.accumulation)
    np.testing.assert_array_equal(
        np.asarray(compiled.steady_state().state), np.asarray(plant.steady_state().state)
    )

    def loss(p):
        return lambda params: jnp.sum(p.solve((0.0, 5.0), params=params).state[-1] ** 2)

    params = plant.default_parameters()
    np.testing.assert_array_equal(
        np.asarray(jax.grad(loss(compiled))(params)), np.asarray(jax.grad(loss(plant))(params))
    )


def test_a_compiled_plant_has_the_plants_methods():
    """Each method of a compiled plant is ``Plant``'s own function, and the
    public ones it lacks are those that edit or build a plant."""
    own = {"_finalize_topology", "_build_state_layout", "_build_parameter_layout", "_solution_plant", "_settle_inputs",
           "_refuse_edits"}
    ours = {k: v for k, v in vars(CompiledPlant).items() if not k.startswith("__")}
    for name in set(ours) - own:
        theirs = vars(Plant)[name]
        same = theirs.fget is ours[name].fget if isinstance(theirs, property) else theirs == ours[name]
        assert same or theirs.__func__ is ours[name].__func__, name
    assert {k for k in vars(Plant) if not k.startswith("_")} - set(ours) == {
        "add_influent",
        "add_unit",
        "compile",
        "connect",
        "from_spec",
        "register_stream",
        "remove_influent",
        "set_temperature",
        "set_temperature_model",
    }


def test_a_compiled_plant_has_the_plants_attributes(simple_model):
    """The attributes a compiled plant lacks are those that track a plant's
    edits. Any other new one must be handed over in ``CompiledPlant.__init__``:
    a solve that read it would fail on the compiled plant."""
    plant = _pair(simple_model)
    compiled = plant.compile()
    assert set(vars(plant)) - set(vars(compiled)) == {
        "_compiled",
        "_units_as_built",
        "_structure_settled",
        "_time_unit_key",
        "_time_unit_warned",
    }


def _written(plant, folder):
    """Every file ``to_spec`` writes, by its path in the folder."""
    plant.to_spec(folder / "plant.yaml")
    return {str(f.relative_to(folder)): f.read_bytes() for f in folder.rglob("*") if f.is_file()}


@pytest.mark.parametrize("kind", sorted(CASES))
def test_a_compiled_plant_writes_the_plants_spec(kind, tmp_path):
    """The flowsheet written from a compiled plant is the plant's, file for
    file; a tank of zones is one unit in both."""
    plant = one_unit_plant(kind).plant
    assert _written(plant.compile(), tmp_path / "compiled") == _written(plant, tmp_path / "plant")


@pytest.mark.parametrize("project", ["bsm1", "bsm2"])
def test_a_compiled_project_writes_its_flowsheet(project, tmp_path):
    source = Path(aquakin.__file__).parent / "projects" / project / "flowsheet.yaml"
    plant = Plant.from_spec(source)
    assert _written(plant.compile(), tmp_path / "compiled") == _written(plant, tmp_path / "plant")


def test_a_compiled_plant_leaves_its_derived_controllers_out_of_its_spec(asm1):
    """A dissolved-oxygen setpoint adds a controller, which the tank's own
    aeration implies: a spec that listed it would add it twice."""
    plant = Plant("aerated", time_unit="d")
    plant.add_unit(_tank(asm1, volume=1000.0, aeration=Aeration(do_setpoint=2.0)))
    compiled = plant.compile()
    assert len(compiled.units) == 2
    assert list(compiled.to_spec()["units"]) == ["a"]


def test_the_spec_of_a_compiled_plant_is_of_the_plant_as_compiled(tmp_path):
    """Neither an edit of a unit nor one of a tank of zones reaches it."""
    plant = one_unit_plant("activated_sludge_tank").plant
    group = next(iter(plant._unit_groups.values())).group
    compiled = plant.compile()
    before = _written(compiled, tmp_path / "before")
    group.internal_recycle = 1234.0
    plant.recycle_tol = 1e-4
    assert _written(compiled, tmp_path / "after") == before
    assert _written(plant, tmp_path / "plant") != before


def test_compiling_refuses_an_edit_that_a_solve_refuses(asm1):
    """An edit of a tank of zones after it was added, or of a controller the plant
    made, reaches no unit: compiling says so, as solving does, and a plant compiled
    before the edit is not affected."""
    plant = Plant("works", time_unit="d")
    tank = ActivatedSludgeTank(
        "basin", asm1, zones=[TankZone("anox", 500.0), TankZone("aer", 1000.0, aerated=True)],
        conditions={"T": 293.15}, aeration=Aeration(do_setpoint=2.0), internal_recycle=4000.0,
    )
    plant.add_unit(tank)
    plant.add_influent("feed", asm1.influent({"SS": 60.0}, Q=2000.0), to="basin.in")
    compiled = plant.compile()
    y = compiled.initial_state()
    before, written = np.asarray(compiled.derivative(y)), compiled.to_spec()
    controller = plant.units["basin_aer_aeration"]
    controller.setpoint = 1.0
    with pytest.raises(WiringError, match="setpoint would be undone"):
        plant.compile()
    controller.setpoint = 2.0
    tank.internal_recycle = 9000.0
    with pytest.raises(WiringError, match=r"'basin' was changed after.*\(internal_recycle\)"):
        plant.compile()
    np.testing.assert_array_equal(np.asarray(compiled.derivative(y)), before)
    assert compiled.to_spec() == written


# --- compiling again ---------------------------------------------------------


def _replace_connection(plant):
    plant.connections[0] = dataclasses.replace(plant.connections[0])


EDITS = {
    "unit setting": lambda p: setattr(p.units["a"], "volume", 50.0),
    "condition": lambda p: p.units["a"].conditions.update(T=283.15),
    "influent field": lambda p: setattr(p.influents["feed"], "Q", np.full(2, 20.0)),
    "connection": _replace_connection,
    "option": lambda p: setattr(p, "recycle_tol", 1e-4),
    "temperature model": lambda p: p.set_temperature_model(HeatBalanceTemperature()),
    "unit added": lambda p: p.add_unit(_tank(p.units["a"].model, "spare")),
    "colouring gate": lambda p: setattr(p, "_COLORED_MIN_STATES", 2),
}


@pytest.mark.parametrize("edit", EDITS.values(), ids=EDITS.keys())
def test_it_is_compiled_again_only_after_an_edit(simple_model, edit):
    """The same object comes back, also after a solve of the plant, until one
    of its inputs is edited."""
    plant = _pair(simple_model)
    compiled = plant.compile()
    _states(plant)
    assert plant.compile() is compiled
    edit(plant)
    again = plant.compile()
    assert again is not compiled
    assert plant.compile() is again


def test_a_name_given_later_is_read_by_the_same_compiled_plant(simple_model):
    """Stream names and endpoints are not part of the structure."""
    plant = _pair(simple_model)
    compiled = plant.compile()
    sol = compiled.solve((0.0, 20.0), t_eval=T_EVAL)
    plant.register_stream("middle", "a.out")
    plant.effluent_endpoint = "b.out"
    assert plant.compile() is compiled
    np.testing.assert_array_equal(
        np.asarray(sol.stream("middle").C), np.asarray(plant.stream(sol, "a.out").C)
    )
    np.testing.assert_array_equal(
        np.asarray(compiled.effluent_stream(sol).C), np.asarray(sol.stream("b.out").C)
    )


# --- nothing held by reference reaches it --------------------------------------


def test_no_value_a_unit_holds_is_shared(simple_model):
    """An array, a dict and a list, each edited in place after compiling, leave
    the compiled plant's solve as it was; the model is shared."""
    seed = np.array([0.5, 0.25])
    plant = Plant("lagged", time_unit="s")
    plant.add_unit(HydraulicDelayUnit("lag", simple_model, 5.0, initial_concentrations=seed))
    plant.add_unit(_tank(simple_model))
    plant.connect("lag", "a")
    plant.add_influent("feed", _feed(simple_model), to="lag")
    compiled = plant.compile()
    before = _states(compiled)
    seed[:] = 9.0
    plant.units["a"].conditions["T"] = 250.0
    plant.units["a"].input_port_names[0] = "renamed"
    np.testing.assert_array_equal(_states(compiled), before)
    assert compiled.units["a"].conditions == {"T": 293.15}
    assert compiled.units["a"].model is simple_model


def test_a_setting_object_edited_in_place_does_not_reach_it(make_small_sbr_plant):
    settling = InterfaceSettling(v_settle=2.0, area=10.0, remix_rate=1.0)
    plant = make_small_sbr_plant(settling=settling)
    compiled = plant.compile()
    settling.v_settle = 0.01
    assert compiled.units["sbr"].settling.v_settle == 2.0
    assert plant.compile().units["sbr"].settling.v_settle == 0.01


def test_an_influent_edited_after_compiling_does_not_reach_it(simple_model):
    plant = _pair(simple_model)
    compiled = plant.compile()
    before = _states(compiled)
    plant.influents["feed"].Q = np.full(2, 40.0)
    np.testing.assert_array_equal(_states(compiled), before)
    plant.compile()  # takes the array assigned as the series' own, read-only
    with pytest.raises(ValueError, match="read-only"):
        plant.influents["feed"].Q[:] = 1.0


def test_a_shared_influent_edited_through_its_series_does_not_reach_it(simple_model):
    """The series the caller made and still holds."""
    series = _feed(simple_model)
    plant = Plant("one", time_unit="s")
    plant.add_unit(_tank(simple_model))
    plant.add_influent("feed", series, to="a")
    compiled = plant.compile()
    before = _states(compiled)
    series.Q = np.full(2, 40.0)
    np.testing.assert_array_equal(_states(compiled), before)
    assert not np.array_equal(_states(plant.compile()), before)


class _Scale:
    """A user's own translator, a plain class that multiplies by ``factors["all"]``."""

    def __init__(self, model, factor):
        self.source_model = self.target_model = model
        self.factors = {"all": factor}
        self.owner = self  # an object may refer back to itself

    def translate(self, C, digester_pH=None):
        return C * self.factors["all"]


def test_a_users_own_translator_edited_in_place_does_not_reach_it(simple_model):
    """Steady A = f A_in Q / (Q + k V), with k = 0.1 1/s, Q = 10 m3/s and V = 100 m3:
    f / 2. The compiled plant keeps f = 0.5; the plant compiled again takes 0.9."""
    plant = Plant("scaled", time_unit="s")
    plant.add_unit(_tank(simple_model))
    scale = _Scale(simple_model, 0.5)
    plant.add_influent("feed", _feed(simple_model), to="a", translator=scale)
    k = float(simple_model.default_parameters()[0])

    def steady(p):
        return float(p.steady_state(tol=1e-10).state[0])

    compiled = plant.compile()
    assert plant.compile() is compiled
    scale.factors["all"] = 0.9
    share = 10.0 / (10.0 + k * 100.0)
    assert steady(compiled) == pytest.approx(0.5 * share, rel=1e-6)
    again = plant.compile()
    assert again is not compiled
    assert steady(again) == pytest.approx(0.9 * share, rel=1e-6)
    assert steady(plant) == pytest.approx(0.9 * share, rel=1e-6)
    assert compiled.connections[0].translator.source_model is simple_model


# --- a deep copy ------------------------------------------------------------------


@pytest.mark.parametrize("kind", sorted(CASES))
def test_a_deep_copy_evaluates_as_what_it_was_made_of(kind):
    """Of a plant whose layout is built, and of its compiled plant, which still
    refuses an edit of the copy."""
    plant = one_unit_plant(kind).plant
    y = plant.initial_state()
    expected = np.asarray(plant.derivative(y))
    for made in (plant, plant.compile()):
        copied = copy.deepcopy(made)
        np.testing.assert_array_equal(np.asarray(copied.derivative(y)), expected)
    copied.recycle_tol = 1e-3
    with pytest.raises(WiringError, match="changed on a compiled plant"):
        copied.initial_state()


def test_a_deep_copy_of_a_solution_is_read_as_the_solution(simple_model):
    """Also after an edit of the plant, which reaches neither."""
    plant = _pair(simple_model)
    for sol in (p.solve((0.0, 20.0), t_eval=T_EVAL) for p in (plant, plant.compile())):
        expected = np.asarray(sol.stream("b.out").C)
        copied = copy.deepcopy(sol)
        plant.units["b"].volume = 30.0
        np.testing.assert_array_equal(np.asarray(copied.stream("b.out").C), expected)
        plant.units["b"].volume = 300.0


# --- it is never changed --------------------------------------------------------


def test_an_edit_of_the_compiled_plant_is_refused(simple_model):
    """At its next use, naming the unit; and its collections take no assignment."""
    plant = _pair(simple_model)
    compiled = plant.compile()
    sol = compiled.solve((0.0, 20.0), t_eval=T_EVAL)
    compiled.units["b"].volume = 1.0
    for use in (lambda: _states(compiled), lambda: compiled.stream(sol, "b.out"), compiled.initial_state):
        with pytest.raises(WiringError, match="unit 'b' was changed on a compiled plant"):
            use()
    with pytest.raises(TypeError, match="does not support item assignment"):
        compiled.units["c"] = plant.units["a"]
    compiled = _pair(simple_model).compile()
    compiled.recycle_tol = 1e-3
    with pytest.raises(WiringError, match="the plant was changed on a compiled plant"):
        _states(compiled)


# --- the units it refuses ---------------------------------------------------------


class _OnePort(StatelessUnit):
    input_ports = ("in",)
    output_ports = ("out",)

    def flow_outputs(self, input_flows, params, ctx=None):
        return {"out": input_flows["in"]}


@dataclasses.dataclass
class _Percent(_OnePort):
    """A user's unit that multiplies by ``share``, given in percent and converted when built."""

    name: str
    model: object
    share: object

    def __post_init__(self):
        if isinstance(self.share, dict):
            self.share = {k: v / 100.0 for k, v in self.share.items()}
        elif isinstance(self.share, list):
            self.share = [v / 100.0 for v in self.share]
        else:
            self.share = self.share / 100.0

    def factor(self):
        value = self.share["A"] if isinstance(self.share, dict) else self.share
        return value[0] if isinstance(value, list) else value

    def compute_outputs(self, t, state, inputs, params, signals=None):
        s = inputs["in"]
        return {"out": dataclasses.replace(s, C=s.C * self.factor())}


@dataclasses.dataclass
class _Fraction(_OnePort):
    """A user's unit that works out what it multiplies by once, when it is built."""

    name: str
    model: object
    percent: float = 50.0

    def __post_init__(self):
        self.fraction = self.percent / 100.0
        self.weights = np.array([self.fraction, 1.0])

    def compute_outputs(self, t, state, inputs, params, signals=None):
        s = inputs["in"]
        return {"out": dataclasses.replace(s, C=s.C * self.fraction)}


@dataclasses.dataclass
class _Hidden(_Percent):
    """And one that converts its setting and keeps what it multiplies by in private."""

    def __post_init__(self):
        super().__post_init__()
        self._factor = self.share

    def factor(self):
        return self._factor


def _through(unit, model):
    """``unit`` between a feed of A = 1 and a tank: dA/dt of the empty tank is
    Q A / V = 0.1 times the unit's factor."""
    plant = Plant("through", time_unit="s")
    plant.add_unit(unit)
    plant.add_unit(_tank(model))
    plant.connect(unit.name, "a")
    plant.add_influent("feed", _feed(model), to=f"{unit.name}.in")
    return plant


def _factor(plant):
    return float(plant.compile().derivative(jnp.zeros(2))[0]) / 0.1


@pytest.mark.parametrize(
    ("share", "edit"),
    [
        (50.0, lambda u: setattr(u, "share", 0.4)),
        ({"A": 50.0}, lambda u: u.share.update(A=0.4)),
        ([50.0], lambda u: u.share.__setitem__(0, 0.4)),
        (np.array([50.0, 50.0]), lambda u: u.share.__setitem__(slice(None), 0.4)),
        (jnp.array([50.0, 50.0]), lambda u: setattr(u, "share", jnp.array([0.4, 0.4]))),
    ],
    ids=["number", "dict", "list", "numpy", "jax"],
)
def test_a_setting_converted_at_each_construction_is_not_converted_again(
    simple_model, recwarn, share, edit
):
    """Built again, 50 % would become 0.5 %: the unit is copied instead. An edit of
    the setting is used by the next compile, and does not reach the one before."""
    unit = _Percent("p", simple_model, share)
    plant = _through(unit, simple_model)
    compiled = plant.compile()
    assert _factor(plant) == pytest.approx(0.5, rel=1e-12)
    edit(unit)
    assert _factor(plant) == pytest.approx(0.4, rel=1e-12)
    assert float(compiled.derivative(jnp.zeros(2))[0]) == pytest.approx(0.05, rel=1e-12)
    assert not [w for w in recwarn.list if "unit 'p'" in str(w.message)]


def test_an_attribute_set_after_the_unit_was_built_is_used(simple_model):
    """It is not a setting, so building the unit again would lose the value: the
    unit is copied, with a warning of what its settings give. Said once per edit."""
    unit = _Fraction("f", simple_model)
    plant = _through(unit, simple_model)
    assert _factor(plant) == pytest.approx(0.5, rel=1e-12)
    unit.fraction = 0.8
    with pytest.warns(UserWarning, match=r"unit 'f' .*'fraction' is 0\.8, but its settings now give 0\.5"):
        assert _factor(plant) == pytest.approx(0.8, rel=1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the same compiled plant is given, so nothing new is said
        assert _factor(plant) == pytest.approx(0.8, rel=1e-12)
    unit.weights[0] = 0.8  # an array changed in place is seen too
    with pytest.warns(UserWarning, match="unit 'f'"):
        assert _factor(plant) == pytest.approx(0.8, rel=1e-12)


@pytest.mark.parametrize("when", ["before adding", "before compiling", "after compiling"])
def test_a_setting_whose_edit_has_no_effect_is_said(simple_model, when):
    """The unit multiplies by what it worked out from ``percent`` when it was built.
    Setting ``percent`` changes nothing, on the plant as on the compiled plant: the
    warning says so. With both set there is nothing to say."""
    unit = _Fraction("f", simple_model)
    if when == "before adding":
        unit.percent = 80.0
    plant = _through(unit, simple_model)
    if when == "after compiling":
        plant.compile()
    unit.percent = 80.0
    with pytest.warns(UserWarning, match=r"'fraction' is 0\.5, but its settings now give 0\.8"):
        assert _factor(plant) == pytest.approx(0.5, rel=1e-12)
    unit.fraction = 0.8
    unit.weights[0] = 0.8
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _factor(plant) == pytest.approx(0.8, rel=1e-12)


@pytest.mark.parametrize("compiled_first", [False, True])
def test_a_private_value_that_an_edit_leaves_behind_is_said(simple_model, compiled_first):
    """The unit cannot be built again, so its private value cannot be checked: an
    edit of the setting warns that the value stays as it was."""
    unit = _Hidden("h", simple_model, 50.0)
    plant = _through(unit, simple_model)
    if compiled_first:
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # nothing was edited
            assert _factor(plant) == pytest.approx(0.5, rel=1e-12)
    unit.share = 0.4
    with pytest.warns(UserWarning, match=r"unit 'h' .*a setting was changed, but '_factor', which it keeps from before, was not"):
        assert _factor(plant) == pytest.approx(0.5, rel=1e-12)


@dataclasses.dataclass
class _Late(_OnePort):
    """A user's unit that works out what it multiplies by at its first use, and keeps it."""

    name: str
    model: object
    percent: float = 50.0

    def compute_outputs(self, t, state, inputs, params, signals=None):
        if "_factor" not in vars(self):
            self._factor = self.percent / 100.0
        s = inputs["in"]
        return {"out": dataclasses.replace(s, C=s.C * self._factor)}


@dataclasses.dataclass
class _Cached(_Late):
    """And one that keeps it in a ``cached_property``, which is worked out again."""

    @functools.cached_property
    def factor(self):
        return self.percent / 100.0

    def compute_outputs(self, t, state, inputs, params, signals=None):
        s = inputs["in"]
        return {"out": dataclasses.replace(s, C=s.C * self.factor)}


def test_an_attribute_added_to_a_unit_is_copied_along(simple_model):
    """The compiled unit has its own copy; an edit of a setting is still followed,
    and nothing is said."""
    plant = _pair(simple_model)
    before = _states(plant)
    first = plant.compile()
    unit = plant.units["a"]
    unit.note = {"by": ["June"]}
    unit._mark = 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        compiled = plant.compile()
    assert compiled is not first
    assert plant.compile() is compiled
    np.testing.assert_array_equal(_states(compiled), before)
    unit.note["by"].append("July")
    assert compiled.units["a"].note == {"by": ["June"]}
    assert compiled.units["a"]._mark == 1
    assert plant.compile().units["a"].note == {"by": ["June", "July"]}


def test_a_private_attribute_added_after_compiling_is_copied_along(simple_model):
    plant = _pair(simple_model)
    first = plant.compile()
    plant.units["a"]._mark = "x"
    compiled = plant.compile()
    assert compiled is not first
    assert plant.compile() is compiled
    assert compiled.units["a"]._mark == "x"


def test_a_value_kept_from_the_first_use_is_said_when_a_setting_is_edited(simple_model):
    """The plant's own unit keeps 0.5 after ``percent`` is edited, so its compiled copy
    does too, with a warning; kept in a ``cached_property`` it is worked out again."""
    unit = _Late("u", simple_model)
    plant = _through(unit, simple_model)
    plant.derivative(jnp.zeros(2))
    assert unit._factor == 0.5
    plant.compile()
    unit.percent = 80.0
    with pytest.warns(UserWarning, match=r"unit 'u' \(_Late\): a setting was changed, but '_factor'"):
        assert _factor(plant) == pytest.approx(0.5, rel=1e-12)
    unit = _Cached("u", simple_model)
    plant = _through(unit, simple_model)
    plant.derivative(jnp.zeros(2))
    assert unit.factor == 0.5
    compiled = plant.compile()
    plant.derivative(jnp.zeros(2))
    assert plant.compile() is compiled
    unit.percent = 80.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _factor(plant) == pytest.approx(0.8, rel=1e-12)


def test_a_value_kept_from_a_trace_is_not_copied_along(simple_model):
    """A private value worked out inside ``jax.jit`` would fail at its next use."""
    unit = _Late("u", simple_model)
    plant = _through(unit, simple_model)

    @jax.jit
    def f(x):
        unit._factor = 0.5 * x
        plant.compile()
        return x

    f(1.0)
    assert "_factor" not in vars(plant.compile().units["u"])
    assert float(plant.compile().derivative(jnp.zeros(2))[0]) == pytest.approx(0.05, rel=1e-12)


class _Gain(StatelessUnit):
    """A user's unit that is not a dataclass."""

    input_ports = ("in",)
    output_ports = ("out",)

    def __init__(self, model):
        self.name = "gain"
        self.model = model
        self.factors = np.full(2, 0.5)

    def compute_outputs(self, t, state, inputs, params, signals=None):
        s = inputs["in"]
        return {"out": dataclasses.replace(s, C=s.C * jnp.asarray(self.factors))}

    def flow_outputs(self, input_flows, params, ctx=None):
        return {"out": input_flows["in"]}


class _Plain(_OnePort):
    """A user's unit that is not a dataclass: the sum of ``parts``, worked out when it is
    built (``kept``) or at each use."""

    def __init__(self, model, parts, kept):
        self.name, self.model, self.parts = "u", model, parts
        if kept:
            self._sum = sum(parts)

    def compute_outputs(self, t, state, inputs, params, signals=None):
        factor = self._sum if "_sum" in vars(self) else sum(self.parts)
        return {"out": dataclasses.replace(inputs["in"], C=inputs["in"].C * factor)}


@pytest.mark.parametrize("parts", [{0.2, 0.3}, deque([0.2, 0.3])], ids=["set", "deque"])
def test_a_set_or_deque_edited_in_place_is_an_edit(simple_model, parts):
    add = parts.add if isinstance(parts, set) else parts.append
    plant = _through(_Plain(simple_model, parts, kept=False), simple_model)
    before = plant.compile()
    assert _factor(plant) == pytest.approx(0.5, rel=1e-12)
    plant.solve((0.0, 1.0))
    add(0.4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # nothing is kept from before
        assert _factor(plant) == pytest.approx(0.9, rel=1e-12)
    built = _through(_Plain(simple_model, list(parts), kept=False), simple_model)
    np.testing.assert_allclose(
        plant.solve((0.0, 1.0)).state, built.solve((0.0, 1.0)).state, rtol=1e-12
    )
    assert float(before.derivative(jnp.zeros(2))[0]) == pytest.approx(0.05, rel=1e-12)


def test_a_kept_value_of_a_unit_that_is_not_a_dataclass_is_said(simple_model):
    unit = _Plain(simple_model, [0.5], kept=True)
    plant = _through(unit, simple_model)
    plant.compile()
    unit.parts = [0.8]
    with pytest.warns(UserWarning, match=r"unit 'u' \(_Plain\): a setting was changed, but '_sum'"):
        assert _factor(plant) == pytest.approx(0.5, rel=1e-12)
    unit.parts, unit._sum = [0.9], 0.9
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the value was changed with its setting
        assert _factor(plant) == pytest.approx(0.9, rel=1e-12)


class _Lagoon(CSTRUnit):
    """A user's shipped unit with fewer arguments. ``half`` is worked out when it is built."""

    def __init__(self, model, area):
        super().__init__("a", model, volume=2.0 * area, input_port_names=["inlet"], conditions={"T": 293.15})
        self.half = self.volume / 2.0


class _Slow(CSTRUnit):
    """One whose own ``__init__`` passes everything on."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **{"volume": 100.0, **kwargs})


@pytest.mark.parametrize(
    "make",
    [
        lambda model: _Lagoon(model, 50.0),
        lambda model: _Slow("a", model, input_port_names=["inlet"], conditions={"T": 293.15}),
    ],
    ids=["fewer arguments", "any arguments"],
)
def test_a_shipped_unit_with_an_init_of_its_own_compiles(simple_model, make):
    """It cannot be built again from its fields. An edit of a setting the unit reads
    at each use reaches the next compiled plant, and none reaches the first."""
    plant, plain = _with_a_tank(make(simple_model)), _with_a_tank(_tank(simple_model))
    y = jnp.asarray([2.0, 1.0])
    first = plant.compile()
    before = np.asarray(first.derivative(y))
    np.testing.assert_array_equal(before, plain.derivative(y))
    for p in (plant, plain):
        p.units["a"].volume = 200.0
    half = "half" in vars(plant.units["a"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        if half:
            # ``half`` is stale, and has a test of its own below.
            warnings.filterwarnings("ignore", message=".*'half', which it keeps from before")  # said on purpose
        np.testing.assert_array_equal(plant.compile().derivative(y), plain.derivative(y))
    np.testing.assert_array_equal(first.derivative(y), before)


def _with_a_tank(tank):
    plant = Plant("lagoon", time_unit="s")
    plant.add_unit(tank)
    plant.add_influent("feed", _feed(tank.model), to="a")
    return plant


def test_a_value_an_init_of_its_own_worked_out_is_said_when_edited(simple_model):
    plant = _with_a_tank(_Lagoon(simple_model, 50.0))
    plant.units["a"].volume = 200.0
    with pytest.warns(UserWarning, match=r"unit 'a' \(_Lagoon\): .*'half', which it keeps from before"):
        plant.compile()


class _Labelled(CSTRUnit):
    def __init__(self, model, label, **settings):
        super().__init__("a", model, 100.0, ["inlet"], conditions={"T": 293.15}, **settings)
        self.label = label


class _LabelledDosing(DosingUnit):
    def __init__(self, model, label):
        super().__init__("a", Reagent.from_species(model, SS=4e5), flow=2.0)
        self.label = label


@pytest.mark.parametrize("clock", ["d", "h"])
@pytest.mark.parametrize("held_by", ["a setting", "the unit"])
def test_a_default_the_plant_fills_in_is_not_an_edit(asm1, clock, held_by):
    """The per-day defaults are filled in on the plant's clock between adding the unit and
    compiling. An edit of the setting that holds them is still seen."""
    if held_by == "a setting":
        unit = _Labelled(asm1, "north", aeration=Aeration(kla=50.0))
    else:
        unit = _LabelledDosing(asm1, "north")
    plant = Plant("p", time_unit=clock)
    plant.add_unit(unit)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plant.compile()
    if held_by == "a setting":
        assert unit.aeration.kla_max is not None  # it was filled in
        unit.aeration = Aeration(kla=60.0)
    else:
        assert unit.flow_max is not None
        unit.flow = 5.0
    with pytest.warns(UserWarning, match=r"unit 'a' .*a setting was changed, but 'label'"):
        plant.compile()


def test_a_unit_that_holds_an_open_file_compiles(simple_model, tmp_path):
    plant = _pair(simple_model)
    with open(tmp_path / "log", "w") as log:
        plant.units["a"].log = log
        assert plant.compile().units["a"].log is log


def test_a_unit_that_is_not_a_dataclass_is_copied_or_refused(simple_model):
    plant = _pair(simple_model)
    plant.add_unit(_Gain(simple_model))
    plant.connect("b", "gain")
    compiled = plant.compile()
    sol = compiled.solve((0.0, 20.0), t_eval=T_EVAL)
    before = np.asarray(sol.stream("gain.out").C)
    plant.units["gain"].factors[:] = 0.1
    np.testing.assert_array_equal(
        np.asarray(compiled.solve((0.0, 20.0), t_eval=T_EVAL).stream("gain.out").C), before
    )
    plant.units["gain"].lock = threading.Lock()
    with pytest.raises(WiringError, match=r"unit 'gain' .*cannot be copied"):
        plant.compile()


def test_compiling_repeats_no_warning_a_unit_gave_when_built(asm1, recwarn):
    """The unit is built again silently."""
    plant = Plant("w", time_unit="d")
    plant.add_unit(_Warns("c", asm1, underflow_Q=10.0))
    assert [str(w.message) for w in recwarn.list if "check me" in str(w.message)] == ["check me"]
    plant.compile()
    assert len([w for w in recwarn.list if "check me" in str(w.message)]) == 1


@dataclasses.dataclass
class _Warns(IdealClarifier):
    def __post_init__(self):
        import warnings

        super().__post_init__()
        warnings.warn("check me", UserWarning, stacklevel=2)


def test_a_plant_compiled_under_a_trace_keeps_no_tracer(simple_model):
    """An influent traced by ``jax.grad`` compiles, gives the gradient of the
    closed form, and leaves nothing of the trace behind."""
    plant = Plant("traced", time_unit="s")
    plant.add_unit(_tank(simple_model))
    plant.add_influent("feed", _feed(simple_model), to="a")
    given = plant.influents["feed"]

    def tank_a_rate(scale):
        series = copy.copy(given)
        series.C = jnp.asarray(given.C) * scale
        plant.influents["feed"] = series
        return plant.compile().derivative(jnp.zeros(2))[0]

    # dA/dt = Q/V (A_in - A) - k A at A = 0: Q/V * scale.
    assert float(jax.grad(tank_a_rate)(1.0)) == pytest.approx(0.1, rel=1e-12)
    plant.influents["feed"] = given
    with jax.checking_leaks():
        assert float(plant.compile().derivative(jnp.zeros(2))[0]) == pytest.approx(0.1, rel=1e-12)


@dataclasses.dataclass
class _Times(_OnePort):
    """A user's unit that multiplies by a setting."""

    name: str
    model: object
    factor: float

    def compute_outputs(self, t, state, inputs, params, signals=None):
        s = inputs["in"]
        return {"out": dataclasses.replace(s, C=s.C * self.factor)}


@pytest.mark.parametrize("traced", ["unit setting", "translator's factor"])
def test_a_traced_setting_is_differentiated_and_not_kept(simple_model, traced):
    """dA/dt of the tank at A = 0 is u f Q A_in / V, for a unit that multiplies by
    u = 2 and a translator by f = 0.5, with Q = 10, A_in = 1 and V = 100."""
    plant = Plant("traced", time_unit="s")
    times = _Times("times", simple_model, 2.0)
    scale = _Scale(simple_model, 0.5)
    plant.add_unit(times)
    plant.add_unit(_tank(simple_model))
    plant.connect("times", "a")
    plant.add_influent("feed", _feed(simple_model), to="times.in", translator=scale)

    def rate(x):
        if traced == "unit setting":
            times.factor = x
        else:
            scale.factors["all"] = x
        return plant.compile().derivative(jnp.zeros(2))[0]

    at, slope = {"unit setting": (2.0, 0.05), "translator's factor": (0.5, 0.2)}[traced]
    assert float(jax.grad(rate)(at)) == pytest.approx(slope, rel=1e-12)
    assert float(rate(at)) == pytest.approx(0.1, rel=1e-12)


@pytest.mark.parametrize("kind", sorted(CASES))
def test_a_plant_first_compiled_inside_jit_keeps_no_tracer(kind):
    """Under ``jax.jit`` every operation is traced, on constants too, so what a
    unit works out when it is built again must be computed there and then: the
    compiled plant is kept and used after the trace has ended."""
    plant = one_unit_plant(kind).plant
    compiled = []

    @jax.jit
    def scaled(x):
        compiled.append(plant.compile())
        return 2.0 * x

    assert float(scaled(1.0)) == 2.0
    assert held_tracers(compiled[0], "compiled") == []
    assert plant.compile() is compiled[0]


def test_a_recycle_plant_is_compiled_with_its_loop(simple_model):
    """The recycle edges and their seeds are the compiled plant's own."""
    plant = Plant("loop", time_unit="s")
    plant.add_unit(
        CSTRUnit("a", simple_model, 100.0, ["feed", "back"], conditions={"T": 293.15})
    )
    plant.add_unit(SetpointSplitter(
        "split", output_port_flows={"back": 5.0}, remainder_port="out", model=simple_model
    ))
    plant.connect("a", "split")
    plant.connect("split.back", "a.back")
    plant.add_influent("feed", _feed(simple_model), to="a.feed")
    compiled = plant.compile()
    assert compiled._recycle_keys == plant._recycle_keys != []
    np.testing.assert_array_equal(_states(compiled), _states(plant))


@pytest.mark.parametrize("flow, kept", [([10.0, 10.0], True), ([10.0, 40.0], False)])
def test_a_compiled_loop_judges_its_recycle_map_as_its_plant_does(simple_model, flow, kept):
    """A loop of stateless units keeps its map only under a steady feed, and the
    compiled plant reaches that verdict from its own influent."""
    plant = Plant("loop", time_unit="s")
    plant.add_unit(_tank(simple_model))
    plant.add_unit(MixerUnit("mix", ["fresh", "back"], simple_model))
    plant.add_unit(SetpointSplitter(
        "split", simple_model, output_port_flows={"back": 30.0}, remainder_port="out"
    ))
    plant.connect("mix", "split")
    plant.connect("split.back", "mix.back")
    plant.connect("split.out", "a.inlet")
    plant.add_influent("feed", _feed(simple_model, flow), to="mix.fresh")
    compiled = plant.compile()
    states = _states(compiled)
    assert compiled._recycle.cache_flags()[0] is kept
    np.testing.assert_array_equal(states, _states(plant))


def test_a_read_only_mapping_shows_its_items_and_refuses_an_assignment():
    mapping = ReadOnlyMapping({"tank": 1.5})
    assert repr(mapping) == "ReadOnlyMapping({'tank': 1.5})"
    with pytest.raises(TypeError, match="does not support item assignment"):
        mapping["tank"] = 2.0
    assert dict(mapping) == {"tank": 1.5}


def test_whole_number_parameters_give_the_same_sensitivity(simple_model):
    plant = Plant("whole", time_unit="s")
    plant.add_unit(_tank(simple_model, "a"))
    plant.add_influent("feed", InfluentSeries.constant(simple_model, {"A": 1.0}, Q=10.0), to="a")
    names = plant.parameter_names()
    whole = np.array([293 if n.endswith(".T") else 1 for n in names])
    for either in (plant, plant.compile()):
        found, expected = (
            either.solve_sensitivity(p, names[:1], t_span=(0.0, 20.0))[2]
            for p in (whole, whole.astype(float))
        )
        np.testing.assert_array_equal(found, expected)
        assert np.abs(expected).max() > 0.01
