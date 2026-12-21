"""Every unit names its state entries, and a plant state can be stored by name.

Stored results key a plant state as ``{unit: {state name: value}}``, so they
survive a change of unit order; this pins that every shipped unit names each of
its entries once, and that the by-name form reads back exactly.
"""

import numpy as np
import pytest

import aquakin
import aquakin.plant as plant
from aquakin.plant import (
    HeatBalanceTemperature,
    InfluentSeries,
    InterfaceSettling,
    LayeredSettling,
    Plant,
    SBRPhase,
    SBRUnit,
)
from aquakin.plant.bsm import build_bsm1, build_bsm2
from aquakin.plant.catalog import build_unit
from aquakin.plant.takacs import TakacsClarifier
from aquakin.plant.units import UnitGroup


def _buildable():
    """The catalogue test's settings that build each kind."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[1] / "unit" / "test_plant_catalog.py"
    spec = importlib.util.spec_from_file_location("_catalog_settings", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.BUILDABLE, module.MODEL_FILES


BUILDABLE, MODEL_FILES = _buildable()


def _check(unit):
    names = tuple(unit.state_names())
    assert len(names) == unit.state_size, type(unit).__name__
    assert len(set(names)) == len(names), type(unit).__name__
    return names


@pytest.mark.parametrize("kind", sorted(set(BUILDABLE) - {"influent"}))
def test_every_kind_names_each_state_entry_once(kind):
    model = BUILDABLE[kind].get("model")
    models = {model: aquakin.load_model_from_file(MODEL_FILES[model])} if model in MODEL_FILES else None
    built = build_unit(kind, "u", BUILDABLE[kind], models=models)
    # A unit group (an activated-sludge tank) is added as its member units.
    for unit in built.layout().units if isinstance(built, UnitGroup) else (built,):
        _check(unit)


def test_layered_units_name_their_layers():
    m = aquakin.load_model("asm1")
    ifas = build_unit("ifas", "u", {**BUILDABLE["ifas"], "n_layers": 3})
    names = _check(ifas)
    assert names[: m.n_species] == tuple(m.species)
    assert names[m.n_species] == "film1.SI" and names[-1] == "film3.SALK"

    for mode, holdup in (("per_species", False), ("per_species", True), ("lumped_tss", True)):
        settler = TakacsClarifier(
            "s",
            m,
            1500.0,
            4.0,
            underflow_Q=18000.0,
            composition_mode=mode,
            soluble_holdup=holdup,
        )
        names = _check(settler)
        assert names[0] == ("layer1.TSS" if mode == "lumped_tss" else "layer1.XS")

    for settling, extra in (
        (InterfaceSettling(1.0, 10.0), ("clarity", "supernatant.ratio")),
        (LayeredSettling(n_layers=3), ("layer1.ratio", "layer2.ratio", "layer3.ratio")),
    ):
        sbr = SBRUnit(
            "s",
            m,
            [SBRPhase("fill", 0.1, feed=True)],
            100.0,
            1.0,
            1.0,
            settling,
            conditions={"T": 293.15},
            feed="batch",
        )
        assert _check(sbr)[m.n_species :] == ("V", *extra)


def test_a_plant_state_reads_back_by_name_in_another_unit_order():
    m = aquakin.load_model("asm1")
    p = build_bsm1(use_takacs=True)
    p.add_influent("feed", InfluentSeries.constant(m, Q=18446.0, SS=60.0), to=p.influent_endpoint)
    y = np.asarray(p.initial_state()) * 1.01 + 0.5
    named = p.named_state(y)
    assert set(named) == {"tank1", "tank2", "tank3", "tank4", "tank5", "clarifier"}
    assert named["tank3"]["SNH"] == pytest.approx(y[p._state_layout["tank3"][0] + 9])
    np.testing.assert_array_equal(np.asarray(p.state_from_named(named)), y)

    # The same plant with its units listed in reverse order has another state
    # layout (the settler comes first), but the named state lands on the same
    # entries.
    spec = p.to_spec()
    q = Plant.from_spec(dict(spec, units=dict(reversed(list(spec["units"].items())))))
    assert q.named_state(q.state_from_named(named)) == named
    assert q._state_layout["clarifier"][0] != p._state_layout["clarifier"][0]


def test_partial_and_misspelled_named_states():
    p = build_bsm1()
    y0 = np.asarray(p.initial_state())
    one = np.asarray(p.state_from_named({"tank2": {"SO": 1.5}}))
    changed = np.flatnonzero(one != y0)
    assert changed.tolist() == [p._state_layout["tank2"][0] + 7] and one[changed[0]] == 1.5
    with pytest.raises(KeyError, match=r"has no state entry 'SNHH'.*Did you mean: SNH"):
        p.state_from_named({"tank2": {"SNHH": 1.0}})
    with pytest.raises(plant.UnknownUnitError, match="no unit with a state named 'tank9'"):
        p.state_from_named({"tank9": {"SO": 1.0}})


def test_bsm2_with_a_heat_balance_names_every_entry():
    p = build_bsm2(temperature_model=HeatBalanceTemperature())
    asm1 = p.units["tank1"].model
    p.add_influent(
        "feed",
        InfluentSeries.constant(asm1, Q=20648.0, T=288.15, SS=60.0),
        to=p.influent_endpoint,
    )
    names = p.state_names()
    assert sum(len(v) for v in names.values()) == p.initial_state().shape[0]
    assert names["tank1"][-1] == "T" and "T" not in names["digester"]
    y = np.asarray(p.initial_state())
    np.testing.assert_array_equal(np.asarray(p.state_from_named(p.named_state(y))), y)


def test_names_that_would_clash_and_states_that_do_not_fit():
    from aquakin.plant import CSTRUnit, DosingUnit, Reagent
    from aquakin.plant.errors import WiringError

    m = aquakin.load_model("asm1")
    p = Plant("p", time_unit="d")
    p.add_unit(CSTRUnit("tank", m, 100.0, ["in"], conditions={"T": 293.15}))
    p.add_influent("feed", InfluentSeries.constant(m, Q=1.0, SS=1.0), to="tank.in")
    p.register_stream("eff", "tank.out")
    for name, message in (("feed", "name of an influent"), ("eff", "name of a stream")):
        with pytest.raises(WiringError, match=message):
            p.add_unit(CSTRUnit(name, m, 100.0, ["in"], conditions={"T": 293.15}))
    with pytest.raises(WiringError, match="is already the name of a unit"):
        p.add_influent("tank", InfluentSeries.constant(m, Q=1.0), to="tank.in")
    with pytest.raises(ValueError, match="a plant state has shape"):
        p.named_state(np.zeros(3))
    assert DosingUnit("d", Reagent(m, m.default_concentrations() * 0), flow=1.0).state_names() == ()

    class Misnamed(CSTRUnit):
        def state_names(self):
            return ("only_one",)

    q = Plant("q", time_unit="d")
    q.add_unit(Misnamed("bad", m, 100.0, ["in"], conditions={"T": 293.15}))
    with pytest.raises(WiringError, match="unit 'bad' names 1 state entries"):
        q.state_names()
