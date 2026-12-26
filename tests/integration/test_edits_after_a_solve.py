"""Editing a plant after a solve (#1844).

A solution is read with the plant it was solved on, whatever is edited later,
and the next solve sees every edit, or refuses it. "Sees" means it gives what
the same plant gives when it is edited before its first solve.
"""

import dataclasses
import threading

import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant import CSTRUnit, HeatBalanceTemperature, Plant
from aquakin.plant.errors import WiringError
from aquakin.plant.influent import InfluentExpression, InfluentSeries
from aquakin.plant.units import StatelessUnit

T_EVAL = jnp.linspace(0.0, 20.0, 5)


def _feed(model, Q=10.0):
    return InfluentSeries(
        t=np.array([0.0, 50.0, 100.0]),
        Q=np.full(3, Q),
        C=np.tile([1.0, 0.0], (3, 1)),
        model=model,
        T=np.full(3, 293.15),
    )


def _tank(model, name, volume):
    return CSTRUnit(
        name=name,
        model=model,
        volume=volume,
        input_port_names=["inlet"],
        conditions={"T": 293.15},
    )


def _train(model, feed=None, time_unit="s"):
    """Tanks of 100, 300 and 100 m3 in series, fed 10 m3/s of A = 1."""
    plant = Plant("train", time_unit=time_unit)
    for name, volume in (("a", 100.0), ("b", 300.0), ("c", 100.0)):
        plant.add_unit(_tank(model, name, volume))
    plant.connect("a", "b")
    plant.connect("b", "c")
    plant.add_influent("feed", _feed(model) if feed is None else feed, to="a")
    plant.register_stream("effluent", "c.out")
    plant.effluent_endpoint = "c.out"
    return plant


def _solve(plant):
    return plant.solve((0.0, 20.0), t_eval=T_EVAL)


def _figures(plant, sol):
    """What is read from a solution, through the plant and through itself."""
    sol = dataclasses.replace(sol)  # without its cached streams, so each is read now
    stream = plant.effluent_stream(sol)
    cod = plant.mass_balance(sol, components=("COD",))["COD"]
    return {
        "Q": np.asarray(stream.Q),
        "C": np.asarray(stream.C),
        "own Q": np.asarray(sol.stream("effluent").Q),
        "tank A": np.asarray(sol.C_named("b", "A")),
        "COD": np.asarray([cod.inflow, cod.outflow, cod.accumulation]),
    }


def _swap_tanks(plant):
    """Feed b before a, by editing the list of connections itself."""
    ends = {("a", "b"): ("b", "a"), ("b", "c"): ("a", "c"), (None, "a"): (None, "b")}
    plant.connections[:] = [
        dataclasses.replace(c, from_unit=new[0], to_unit=new[1])
        for c in plant.connections
        for new in [ends[(c.from_unit, c.to_unit)]]
    ]


def _add_a_tank(plant):
    """A tank fed on its own, which the evaluation order puts first."""
    model = plant.units["a"].model
    plant.add_unit(_tank(model, "side", 50.0))
    plant.add_influent("side_feed", _feed(model, Q=1.0), to="side")


def _set(attribute, value):
    return lambda plant: setattr(plant.influents["feed"], attribute, value)


EDITS = {
    "volume": lambda plant: setattr(plant.units["b"], "volume", 900.0),
    "influent replaced": lambda plant: plant.influents.update(
        feed=_feed(plant.units["a"].model, Q=20.0)
    ),
    "influent Q assigned": _set("Q", np.full(3, 20.0)),
    "influent C assigned": _set("C", np.tile([3.0, 0.0], (3, 1))),
    "connections": _swap_tanks,
    "unit added": _add_a_tank,
    "temperature model": lambda plant: setattr(
        plant, "temperature_model", HeatBalanceTemperature()
    ),
}


@pytest.mark.parametrize("edit", EDITS.values(), ids=EDITS.keys())
def test_an_edit_leaves_the_solution_and_reaches_the_next_solve(sbr_model, edit):
    """The first solution reads the same after the edit, also once the edited
    plant has been solved, and the next solve gives, bit for bit, what the plant
    gives when it is edited before its first solve."""
    plant = _train(sbr_model)
    first = _solve(plant)
    before = _figures(plant, first)

    edit(plant)
    after = _figures(plant, first)
    second = _solve(plant)
    again = _figures(plant, first)
    for name, value in before.items():
        np.testing.assert_array_equal(after[name], value, err_msg=name)
        np.testing.assert_array_equal(again[name], value, err_msg=name)

    built = _train(sbr_model)
    edit(built)
    expected = _solve(built)
    np.testing.assert_array_equal(np.asarray(second.state), np.asarray(expected.state))
    for name, value in _figures(built, expected).items():
        np.testing.assert_array_equal(_figures(plant, second)[name], value, err_msg=name)


def test_the_edits_change_the_answer(sbr_model):
    """The control of the test above: every edit but the temperature model (the
    decay reads no temperature) changes what a solve gives."""
    reference = _figures(plant := _train(sbr_model), _solve(plant))
    for name, edit in EDITS.items():
        plant = _train(sbr_model)
        edit(plant)
        if name in ("temperature model", "unit added"):
            continue
        figures = _figures(plant, _solve(plant))
        assert any(not np.array_equal(figures[k], reference[k]) for k in reference), name


def test_an_influent_array_cannot_be_edited_in_place(sbr_model):
    """Its values are the series' own, read-only copy: an edit in place raises,
    and one of the caller's array does not reach the plant."""
    given = np.full(3, 10.0)
    feed = dataclasses.replace(_feed(sbr_model), Q=given)
    plant = _train(sbr_model, feed)
    first = _solve(plant)
    for name in ("t", "Q", "C", "T"):
        with pytest.raises(ValueError, match="read-only"):
            getattr(plant.influents["feed"], name)[:] = 1.0
    given[:] = 20.0
    np.testing.assert_array_equal(np.asarray(_solve(plant).state), np.asarray(first.state))


def test_a_series_edited_on_another_clock_is_read_on_the_plants(simple_model):
    """On an hour clock the plant holds a converted copy of a series given in
    seconds: ``Q`` assigned on the copy is per hour, on the series given it is
    per second, and either reaches the next solve and the saved spec."""

    def flow(plant):
        sol = plant.solve((0.0, 0.01), t_eval=jnp.asarray([0.0, 0.01]))
        return float(plant.effluent_stream(sol).Q[-1])

    given = _feed(simple_model)
    plant = _train(simple_model, given, time_unit="h")
    assert flow(plant) == pytest.approx(36000.0)
    plant.influents["feed"].Q = np.full(3, 7200.0)
    assert flow(plant) == pytest.approx(7200.0)

    plant = _train(simple_model, given, time_unit="h")
    assert flow(plant) == pytest.approx(36000.0)
    given.Q = np.full(3, 5.0)
    assert flow(plant) == pytest.approx(18000.0)


@pytest.mark.parametrize("kind", ["expression", "series"])
def test_an_influent_edited_before_it_is_added_runs_and_saves_as_edited(simple_model, kind):
    """An expression kept what it was built with, so the plant ran at Q = 10 and
    A = 1 while its spec said 20 and 3; and a bad edit was found by neither."""
    def feed():
        if kind == "expression":
            return InfluentExpression(simple_model, Q="10*(1 + 0*t)", composition={"A": 1.0}, T=293.15)
        return _feed(simple_model, Q=10.0)

    edited = feed()
    if kind == "expression":
        edited.Q, edited.composition["A"] = "20*(1 + 0*t)", 3.0
    else:
        edited.Q, edited.C = np.full(3, 20.0), np.tile([3.0, 0.0], (3, 1))
    plant = _train(simple_model, edited)
    for held in (plant, Plant.from_spec(plant.to_spec())) if kind == "expression" else (plant,):
        got = held.influents["feed"].at(0.5)
        assert float(got.Q) == 20.0 and float(got.C[0]) == 3.0

    bad = feed()
    bad.Q = "10 + undefined" if kind == "expression" else np.full(2, 20.0)
    with pytest.raises(ValueError, match=r"undefined|Q shape"):
        _train(simple_model, bad)


def test_an_influent_expression_assigned_is_compiled_again(simple_model):
    """The flow follows a new expression, and a bad one is refused at the solve."""
    feed = InfluentExpression(simple_model, Q="10", composition={"A": 1.0}, T=293.15)
    plant = _train(simple_model, feed)
    first = _solve(plant)
    plant.influents["feed"].Q = "10 + t"
    second = _solve(plant)
    np.testing.assert_allclose(np.asarray(plant.effluent_stream(first).Q), 10.0)
    np.testing.assert_allclose(np.asarray(plant.effluent_stream(second).Q), 10.0 + T_EVAL)
    plant.influents["feed"].Q = "10 +"
    with pytest.raises(ValueError, match="the flow: expected a number"):
        _solve(plant)


def test_an_option_assigned_compiles_again(simple_model, xla_compiles):
    """``recycle_tol`` is built into the program, so assigning it drops the
    program, and assigning the value it has does not."""
    plant = _train(simple_model)
    _solve(plant)
    plant.recycle_tol = 1e-8
    before = len(xla_compiles)
    _solve(plant)
    assert len(xla_compiles) == before
    plant.recycle_tol = 1e-4
    _solve(plant)
    assert len(xla_compiles) > before


def test_a_repeated_sbr_solve_compiles_nothing(make_small_sbr_plant, xla_compiles):
    """An SBR gives its settling model a species mask at every use, which is not
    an edit: a second solve reuses the first one's program."""
    plant = make_small_sbr_plant()

    def solve():
        return np.asarray(plant.solve((0.0, 27.0), t_eval=jnp.linspace(0.0, 27.0, 4)).state)

    first = solve()
    compiled = len(xla_compiles)
    np.testing.assert_array_equal(solve(), first)
    assert len(xla_compiles) == compiled


def test_a_setting_objects_field_or_array_edited_in_place_is_seen():
    """The record compares a setting object's fields and an array's values, so
    each differs after an edit in place, and a copy compares equal."""
    from aquakin.plant import InterfaceSettling
    from aquakin.plant.derived import detach, snapshot

    settings = {"settling": InterfaceSettling(v_settle=2.0, area=10.0), "seed": np.ones(3)}
    held, record = detach(settings), snapshot(settings)
    assert snapshot(held) == record
    settings["seed"][1] = 5.0
    assert snapshot(settings) != record
    settings["seed"][1] = 1.0
    assert snapshot(settings) == record
    settings["settling"].v_settle = 3.0
    assert snapshot(settings) != record
    assert snapshot(held) == record


def test_a_solution_is_refused_through_another_plant(simple_model):
    """The other plant's units would give other figures; the solution's own
    plant and the plant it came from both read it."""
    plant, other = _train(simple_model), _train(simple_model)
    sol = _solve(plant)
    with pytest.raises(ValueError, match="solved on another plant"):
        other.stream(sol, "effluent")
    np.testing.assert_array_equal(
        np.asarray(sol.plant.stream(sol, "effluent").Q),
        np.asarray(plant.stream(sol, "effluent").Q),
    )


def test_a_name_given_after_the_solve_reads_its_solution(simple_model):
    """Stream names and the effluent endpoint are how a plant is read, not part
    of what was solved."""
    plant = _train(simple_model)
    sol = _solve(plant)
    plant.register_stream("middle", "b.out")
    plant.effluent_endpoint = "b.out"
    np.testing.assert_array_equal(
        np.asarray(plant.effluent_stream(sol).C), np.asarray(sol.stream("middle").C)
    )


class _Dilution(StatelessUnit):
    """A user's unit that is not a dataclass: it scales every concentration."""

    input_ports = ("in",)
    output_ports = ("out",)

    def __init__(self, model, factors):
        self.name = "dilution"
        self.model = model
        self.factors = factors

    def compute_outputs(self, t, state, inputs, params, signals=None):
        s = inputs["in"]
        return {"out": dataclasses.replace(s, C=s.C * jnp.asarray(self.factors))}

    def flow_outputs(self, input_flows, params, ctx=None):
        return {"out": input_flows["in"]}


def _diluted(model, factors):
    plant = Plant("diluted", time_unit="s")
    plant.add_unit(_tank(model, "a", 100.0))
    plant.add_unit(_Dilution(model, factors))
    plant.connect("a", "dilution")
    plant.add_influent("feed", _feed(model), to="a")
    return plant


def test_a_unit_that_is_not_a_dataclass_is_copied(simple_model):
    """The solution's copy shares nothing that can change in place with the
    user's unit but the model, so an array it holds can be edited."""
    plant = _diluted(simple_model, np.full(2, 0.5))
    sol = _solve(plant)
    assert sol.plant.units["dilution"].model is simple_model
    before = np.asarray(sol.stream("dilution.out").C)
    plant.units["dilution"].factors[:] = 0.1
    np.testing.assert_array_equal(
        np.asarray(plant.stream(dataclasses.replace(sol), "dilution.out").C), before
    )
    np.testing.assert_allclose(
        np.asarray(_solve(plant).stream("dilution.out").C), 0.2 * before, rtol=1e-12
    )


def test_a_unit_that_cannot_be_copied_is_refused_by_name(simple_model):
    plant = _diluted(simple_model, np.full(2, 0.5))
    plant.units["dilution"].lock = threading.Lock()
    with pytest.raises(WiringError, match=r"unit 'dilution' .*cannot be copied.*dataclass"):
        _solve(plant)
