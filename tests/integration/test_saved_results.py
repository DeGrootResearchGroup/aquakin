"""A plant's solution saved from a script (``PlantSolution.save``) and read back
(``aquakin.load_results``): a plant built in Python, with no flowsheet file,
saves the files a study writes and reads them back through the same reader.

That the files are a simulate study's, byte for byte, is
``tests/integration/test_study.py::test_a_solution_saved_from_a_script_is_a_studys_results``.
"""

import dataclasses

import numpy as np
import pytest

import aquakin
from aquakin.plant import (
    CSTRUnit,
    InfluentSeries,
    Plant,
    PlantObservable,
    RatioSplitter,
    ResultsError,
    SavedResults,
    load_results,
)
from aquakin.plant.results import PlantSolution
from aquakin.plant.saved.index import IndexInputs, build_index, stream_units
from aquakin.utils.result_files import read_trajectory, write_trajectory
from tests.helpers import single_cstr_plant, write_yaml
from tests.one_unit_plants import CASES, catalogue_kinds, one_unit_plant

FEED = dict(SI=30.0, SS=69.5, XI=51.2, XS=202.32, XB_H=28.17, SNH=31.56, SND=6.95, XND=10.59)


@pytest.fixture(scope="module")
def solved():
    """Two ASM1 tanks in series, solved for half a day; the plant, the
    solution, and a parameter vector with ``muH`` changed."""
    m = aquakin.load_model("asm1")
    plant = Plant("pair", time_unit="d")
    plant.add_unit(CSTRUnit("first", m, 1000.0, ["in"], conditions={"T": 293.15}))
    plant.add_unit(CSTRUnit("second", m, 500.0, ["in"], conditions={"T": 293.15}))
    plant.add_influent("feed", InfluentSeries.constant(m, Q=2000.0, **FEED), to="first.in")
    plant.connect("first.out", "second.in")
    plant.register_stream("effluent", "second.out")
    params = plant.parameter_values({"asm1.muH": 4.0})
    sol = plant.solve((0.0, 0.5), t_eval=np.linspace(0, 0.5, 6), params=params)
    return plant, sol, params


def test_a_saved_solution_reads_back_with_its_units(solved, tmp_path):
    plant, sol, params = solved
    folder = sol.save(tmp_path / "run", params=params, streams=["first.out"])
    assert folder == tmp_path / "run"
    saved = load_results(folder)
    assert isinstance(saved, SavedResults)
    assert saved.index["kind"] == "simulate" and saved.index["time_unit"] == "d"
    assert set(saved.tables) == {"streams", "states/first", "states/second"}
    # The units come from the plant itself: it has no flowsheet file.
    streams = saved.read("streams", columns=["first.out.SNH", "effluent.Q"])
    assert streams["units"] == {"first.out.SNH": "g_N/m³", "effluent.Q": "m³/d"}
    between = plant.stream(sol, "first.out", params)  # computed with the vector given
    snh = between.model.species.index("SNH")
    assert streams["columns"]["first.out.SNH"] == np.asarray(between.C)[:, snh].tolist()
    assert streams["t"] == np.asarray(sol.t).tolist()
    assert saved.parameters["asm1.muH"] == 4.0  # the vector it was solved with
    last = saved.read("states/second", columns="second.SNH")["columns"]["second.SNH"][-1]
    assert saved.final_state["second"]["SNH"] == last
    stats = saved.read("streams", columns="effluent.SNH", stats=True)  # from statistics.yaml
    assert stats["stats"]["effluent.SNH"]["final"] == _final_snh(plant, sol, params)
    assert stats["streams"]["effluent"]["load_units"] == {"SNH": "g_N/d"}


def test_a_window_keeps_the_save_at_its_edge_whatever_the_clocks_rounding(solved, tmp_path):
    """An hour kept on a day clock comes back as ``7 * (1 / 24) * 24``, a little
    under 7, so a window from 7 h lost its first save (#2007). The evaluation,
    a chart and a read of saved results take the same times."""
    from aquakin.plant import EvaluationSettings, evaluate_plant
    from aquakin.plant.charts import stream_chart

    plant, sol, params = solved
    hours = np.arange(6.0, 12.0)
    times = hours * (1 / 24) * 24
    assert times[1] < 7.0  # the save a plain comparison drops
    sol = dataclasses.replace(sol, t=times)
    evaluated = evaluate_plant(plant, sol, params, settings=EvaluationSettings(window=(7.0, 10.0)))
    assert evaluated.window == pytest.approx((7.0, 10.0), rel=1e-12)
    charted = stream_chart(sol, "effluent", ["SNH"], params=params, t=(7.0, 10.0)).series[0].x
    np.testing.assert_allclose(charted, hours[1:5], rtol=1e-12)
    folder = sol.save(tmp_path / "run", params=params)
    read = load_results(folder).read("streams", columns="effluent.SNH", t=(7.0, 10.0))
    np.testing.assert_allclose(read["t"], hours[1:5], rtol=1e-12)


@pytest.mark.parametrize("window", [(7.0, 9.0), (0.0, 1.0), (-2.0, -1.0)])
def test_a_window_takes_only_a_rounding_beyond_its_edges(window):
    from aquakin.plant.saved.common import in_window

    start, stop = window
    times = np.array([start - 1e-9, np.nextafter(start, -9e9), start, stop, np.nextafter(stop, 9e9), stop + 1e-9])
    kept = in_window(times, window).tolist()
    at_zero = start == 0.0  # nothing rounds to just below zero
    assert kept == [False, not at_zero, True, True, True, False]


def _final_snh(plant, sol, params):
    """The effluent's last SNH, computed from the solution."""
    effluent = plant.stream(sol, "effluent", params)
    return float(np.asarray(effluent.C)[-1, effluent.model.species.index("SNH")])


def test_a_solution_saves_what_it_is_asked_to(solved, tmp_path):
    """``states``, ``boundaries`` and ``observables`` choose the files, as a
    study's settings of the same names do; the plant's own clock or the one
    the solve asked for times the rows."""
    plant, sol, params = solved
    lean_folder = sol.save(tmp_path / "lean", params=params, states=["second"], boundaries=False)
    lean = load_results(lean_folder)
    assert lean.tables == ["states/second"]  # no stream named, no outlet, no influent
    measured = sol.save(
        tmp_path / "measured",
        params=params,
        observables=[PlantObservable("effluent", ("TN",))],
        states="none",
    )
    t, columns = read_trajectory(measured / "measured.csv")
    assert list(columns) == ["effluent.TN"] and t.tolist() == np.asarray(sol.t).tolist()
    _, streams = read_trajectory(measured / "streams.csv")
    assert {c.split(".")[0] for c in streams} == {"effluent", "feed"}  # outlet and influent
    hours = plant.solve((0.0, 12.0), t_eval=np.linspace(0, 12, 4), params=params, time_unit="h")
    in_hours = load_results(hours.save(tmp_path / "hours", params=params, states="none"))
    assert in_hours.index["time_unit"] == "h"
    assert in_hours.read("streams", columns="effluent.Q")["t"] == [0.0, 4.0, 8.0, 12.0]


def test_saving_and_reading_refuse_what_they_cannot_do(solved, tmp_path):
    plant, sol, params = solved
    sol.save(tmp_path / "once", params=params)
    with pytest.raises(ResultsError, match="already holds saved results; save to another folder"):
        sol.save(tmp_path / "once", params=params)
    again = sol.save(tmp_path / "another", params=params)  # the advice followed
    assert load_results(again).tables == load_results(tmp_path / "once").tables
    with pytest.raises(ResultsError, match=r"states: \['pump'\] are not units with a state"):
        sol.save(tmp_path / "pump", params=params, states=["pump"])
    with pytest.raises(ResultsError, match="holds no saved results"):
        load_results(tmp_path / "empty")
    saved = load_results(again)
    with pytest.raises(ResultsError, match="no table 'fitted' in the results"):
        saved.read("fitted")


def test_a_kinetic_only_parameter_vector_is_padded_with_the_plants_own(tmp_path):
    """``params`` without the plant's own parameters (flow setpoints, tank
    temperatures) is padded with their defaults, as a solve pads it, so the
    saved ``parameters.yaml`` names every parameter."""
    m = aquakin.load_model("asm1")
    plant = Plant("split", time_unit="d")
    plant.add_unit(CSTRUnit("tank", m, 1000.0, ["in"], conditions={"T": 293.15}))
    plant.add_unit(RatioSplitter("split", m, {"a": 0.6, "b": 0.4}))
    plant.add_influent("feed", InfluentSeries.constant(m, Q=2000.0, **FEED), to="tank.in")
    plant.connect("tank.out", "split.in")
    names = plant.parameter_names()
    n_kinetic = sum(name.startswith("asm1.") for name in names)  # the kinetic block leads
    kinetic = np.asarray(plant.parameter_values({"asm1.muH": 4.0}))[:n_kinetic]
    assert names[n_kinetic:] == ["tank.T", "split.a"]  # the plant's own parameters, dropped
    sol = plant.solve((0.0, 0.1), t_eval=np.linspace(0, 0.1, 3), params=kinetic)
    saved = load_results(sol.save(tmp_path / "run", params=kinetic, states="none"))
    assert saved.parameters["asm1.muH"] == 4.0
    assert saved.parameters["split.a"] == 0.6  # the default setpoint
    assert saved.parameters["tank.T"] == 293.15  # the tank's own temperature


_NAMED = """
model: {{name: named_like_a_stream, version: "1.0"}}
species:
  - {{name: {q}, units: g/m3, default_concentration: 1.0}}
  - {{name: {t}, units: g/m3, default_concentration: 0.0}}
conditions:
  - {{name: T, units: K, default: 293.15}}
reactions:
  - name: decay
    rate: "k * [{q}]"
    parameters:
      k: {{value: 0.1}}
    stoichiometry:
      {q}: -1
      {t}: +1
"""


def test_a_species_named_like_a_streams_flow_or_temperature_is_refused(tmp_path):
    """A species named ``Q`` or ``T`` would be saved as a stream's flow or
    temperature (#1596: the flow 10 read back as the species' 0.5, the species
    ``T`` as -272.65 °C), so loading refuses it; the rename its message
    suggests saves the flow and the species apart."""
    for q, t, taken in (("Q", "T_", "'Q' is its flow"), ("Q_", "T", "'T' is its temperature")):
        bad = write_yaml(tmp_path, _NAMED.format(q=q, t=t))
        with pytest.raises(ValueError, match=rf"is taken: a stream's {taken}.*rename the species \(e\.g\. '{taken[1]}_'\)"):
            aquakin.load_model_from_file(bad)
    net = aquakin.load_model_from_file(write_yaml(tmp_path, _NAMED.format(q="Q_", t="T_")))
    plant = single_cstr_plant(net)
    sol = plant.solve((0.0, 50.0))
    saved = load_results(sol.save(tmp_path / "run", streams=["tank.out"]))
    columns = saved.read("streams", columns=["tank.out.Q", "tank.out.Q_", "tank.out.T_"])["columns"]
    out = plant.stream(sol, "tank.out")
    np.testing.assert_allclose(columns["tank.out.Q"], 10.0, rtol=0)  # the flow
    np.testing.assert_allclose(columns["tank.out.Q_"], np.asarray(out.C)[:, 0], rtol=1e-15)
    np.testing.assert_allclose(columns["tank.out.T_"], np.asarray(out.C)[:, 1], rtol=1e-15)


@pytest.mark.parametrize(
    ("kind", "entry", "unit", "phase"),
    [
        ("delay", "SNH", "g_N/m³·m³/d", "soluble"),  # a load in transit
        ("delay", "Q", "m³/d", "none"),
        ("pi_controller", "integral", "", "none"),
    ],
)
def test_a_units_state_table_takes_its_units_and_phases_from_its_layout(
    tmp_path, kind, entry, unit, phase
):
    """A saved unit's states are labelled as its state layout declares them,
    not as the stream it passes on: a delay holds loads (concentration times
    flow) and its flow, a PI controller a dimensionless integral."""
    built = one_unit_plant(kind)
    sol = built.plant.solve((0.0, 0.05), t_eval=np.linspace(0.0, 0.05, 3))
    saved = load_results(sol.save(tmp_path / "run"))
    table = saved.index["tables"]["states/u"]
    assert table["units"]["u"][entry] == unit
    assert table["phases"]["u"][entry] == phase
    layout = built.unit.state_layout()
    assert table["phases"]["u"] == dict(zip(layout.names, layout.phases, strict=True))


def test_a_state_table_of_a_unit_the_plant_no_longer_has_is_left_unlabelled(solved, tmp_path):
    """An index built against a plant that has lost a saved unit (an edited
    flowsheet) labels the states of the units it still has, and leaves the
    lost unit's without units or phases rather than guessing them."""
    _, sol, params = solved
    folder = sol.save(tmp_path / "run", params=params)
    m = aquakin.load_model("asm1")
    edited = Plant("pair", time_unit="d")
    edited.add_unit(CSTRUnit("first", m, 1000.0, ["in"], conditions={"T": 293.15}))
    edited.add_influent("feed", InfluentSeries.constant(m, Q=2000.0, **FEED), to="first.in")
    tables = build_index(folder, IndexInputs("simulate", ["first", "second"], plant=edited))[
        "tables"
    ]
    assert tables["states/first"]["units"]["first"]["SNH"] == "g_N/m³"
    assert tables["states/first"]["phases"]["first"]["SNH"] == "soluble"
    assert "units" not in tables["states/second"] and "phases" not in tables["states/second"]
    assert stream_units(None, ["first.out"]) == ({}, None)  # no flowsheet: no units


def _labels(tables) -> dict:
    """``{unit: {entry: (unit, phase)}}`` of the state tables of an index."""
    out = {}
    for name, table in tables.items():
        if name.startswith("states/"):
            (unit,) = table["groups"]  # the unit's entries are one group
            out[unit] = {
                entry: (table["units"][unit][entry], table["phases"][unit][entry])
                for entry in table["groups"][unit]
            }
    return out


@pytest.mark.parametrize("kind", catalogue_kinds())
def test_every_state_entry_of_every_catalogue_unit_is_labelled(kind, tmp_path):
    """#1798: an entry whose name holds a dot (a settler layer's, a film's, a
    headspace's) had no unit or phase. Every entry of each unit kind's plant is
    labelled as the unit's layout declares it, in a solution saved from a script
    and in the index a simulate study builds from its flowsheet."""
    from aquakin.core.units import prettify_units

    assert kind in CASES, f"give {kind} a case in tests/one_unit_plants.py"
    plant = one_unit_plant(kind).plant
    y0 = np.asarray(plant.initial_state())
    times = np.asarray([0.0, 0.5])
    sol = PlantSolution(times, np.stack([y0, y0]), plant, params=plant.default_parameters())
    want = {}
    for unit in plant.state_names():
        layout = plant.units[unit].state_layout()
        if layout.names:
            units = map(prettify_units, layout.units(plant.time_unit))
            want[unit] = dict(
                zip(layout.names, zip(units, layout.phases, strict=True), strict=True)
            )
    folder = sol.save(tmp_path / "run", boundaries=False)
    assert _labels(load_results(folder).index["tables"]) == want

    plant.to_spec(tmp_path / "flowsheet.yaml")
    study = IndexInputs("simulate", ["u"], tmp_path / "flowsheet.yaml", "d")
    assert _labels(build_index(folder, study)["tables"]) == want


def test_a_stream_named_like_a_states_prefix_does_not_split_the_units_states(tmp_path):
    """A study that names the outlet ``tank.film`` leaves the state table of a
    unit ``tank`` whole; its stream table still groups by the outlet."""
    folder = tmp_path / "run"
    write_trajectory(folder / "states" / "tank.csv", [0.0, 1.0], {"tank.film.SS": [1.0, 2.0],
                                                                  "tank.film.Q": [3.0, 4.0]})
    write_trajectory(folder / "streams.csv", [0.0, 1.0], {"tank.film.SS": [1.0, 2.0]})
    tables = build_index(folder, IndexInputs("simulate", ["tank.film"]))["tables"]
    assert tables["states/tank"]["groups"] == {"tank": ["film.SS", "film.Q"]}
    assert tables["streams"]["groups"] == {"tank.film": ["SS"]}
