"""``stream_chart``: a plant's streams as a chart, from a solution in memory and
from the same solution saved, through one table.

The time-series files in ``tests/fixtures/charts/`` are the SVG the editor's
``line_chart`` drew for each ``line_chart`` case of ``cases.json`` (a
``read_results`` reply) before its drawing moved into core: the chart built
from the same table must be drawn byte for byte the same.
"""

import json

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.core.charts import to_svg
from aquakin.plant import PlantObservable
from aquakin.plant.charts import saved_table, solution_table, stream_chart
from aquakin.plant.cstr import Aeration, CSTRUnit
from aquakin.plant.metrics import derived_BOD
from aquakin.plant.plant import Plant
from tests.conftest import FIXTURES

CHARTS = FIXTURES / "charts"
CASES = json.loads((CHARTS / "cases.json").read_text())
LINE_CASES = [name for name, case in CASES.items() if case["call"] == "line_chart"]


@pytest.mark.parametrize("name", LINE_CASES)
def test_one_channel_is_drawn_as_the_editor_drew_it(name):
    case = CASES[name]
    spec = stream_chart(case["series"], case["stream"], case["channel"])
    assert to_svg(spec) == (CHARTS / f"{name}.svg").read_text().rstrip("\n")


@pytest.fixture(scope="module")
def solved():
    net = aquakin.load_model("asm1")
    plant = Plant("one", time_unit="d")
    plant.add_unit(CSTRUnit(name="tank", model=net, volume=2000.0, input_port_names=["inlet"],
                            conditions={"T": 293.15}, aeration=Aeration(kla=120.0, do_sat=8.0)))
    feed = net.influent({"SS": 200.0, "XS": 150.0, "SNH": 30.0, "SALK": 7.0}, Q=5000.0, T=291.15)
    plant.add_influent("feed", feed, to="tank.inlet")
    return plant, plant.solve(t_span=(0.0, 2.0), t_eval=jnp.linspace(0.0, 2.0, 5))


def test_solution_table_reads_the_streams_the_plant_rebuilds(solved):
    """Species and flow as ``plant.stream`` gives them, TN as the measures
    give it, BOD by ``derived_BOD``, temperature in °C, units from the plant."""
    plant, sol = solved
    table = solution_table(sol, ["tank.out"], ["SNH", "Q", "TN", "BOD"])
    s = plant.stream(sol, "tank.out")
    snh = s.model.species_index["SNH"]
    np.testing.assert_array_equal(table["columns"]["tank.out.SNH"], np.asarray(s.C)[:, snh])
    np.testing.assert_array_equal(table["columns"]["tank.out.Q"], np.asarray(s.Q))
    np.testing.assert_allclose(
        table["columns"]["tank.out.BOD"], np.asarray(derived_BOD(s.C, s.model)), rtol=1e-12)
    # ASM1's TN: the nitrogen of every species, which is at least SNH + SNO
    assert np.all(table["columns"]["tank.out.TN"]
                  >= np.asarray(s.C)[:, snh] + np.asarray(s.C)[:, s.model.species_index["SNO"]])
    assert table["units"] == {"tank.out.SNH": "g_N/m³", "tank.out.Q": "m³/d",
                              "tank.out.TN": "g_N/m³", "tank.out.BOD": "g/m³"}
    assert table["time_unit"] == "d"
    np.testing.assert_array_equal(table["t"], np.asarray(sol.t))
    # the feed's 291.15 K, entering and leaving the tank, in °C
    both = solution_table(sol, ["feed", "tank.out"], ["T"])
    np.testing.assert_allclose(both["columns"]["feed.T"], 18.0, rtol=1e-12)
    np.testing.assert_allclose(both["columns"]["tank.out.T"], 18.0, rtol=1e-12)
    assert both["units"] == {"feed.T": "°C", "tank.out.T": "°C"}


def test_one_stream_names_series_by_channel(solved):
    _, sol = solved
    spec = stream_chart(sol, "tank.out", ["SNH", "SNO"])
    assert [s.label for s in spec.series] == ["SNH", "SNO"]
    assert (spec.title, spec.y.label, spec.y.unit) == ("SNH, SNO (g_N/m³)", "", "g_N/m³")
    assert (spec.x.label, spec.x.unit, spec.x.symbol, spec.kind) == ("time", "d", "t", "time")
    assert spec.description == "SNH, SNO of tank.out over time"


def test_one_channel_names_series_by_stream(solved):
    _, sol = solved
    spec = stream_chart(sol, ["feed", "tank.out"], "SNH")
    assert [s.label for s in spec.series] == ["feed", "tank.out"]
    assert (spec.title, spec.y.label, spec.y.unit) == ("SNH (g_N/m³)", "SNH", "g_N/m³")
    assert spec.series[0].y[0] == 30.0  # the feed's ammonia


def test_channels_in_different_units_leave_the_axis_without_one(solved):
    _, sol = solved
    spec = stream_chart(sol, ["feed", "tank.out"], ["SNH", "Q"])
    assert [s.label for s in spec.series] == ["feed SNH", "feed Q", "tank.out SNH", "tank.out Q"]
    assert [s.unit for s in spec.series] == ["g_N/m³", "m³/d"] * 2
    assert (spec.title, spec.y.unit) == ("SNH, Q", "")


def test_saved_solution_gives_the_same_chart(solved, tmp_path):
    """Saved, read back and charted: the same spec as from memory (floats are
    saved with ``repr``, so exactly), species from the streams table and TN
    from the measured one."""
    plant, sol = solved
    sol.save(tmp_path / "run", streams=["tank.out"],
             observables=[PlantObservable("tank.out", ("TN",))])
    saved = aquakin.load_results(tmp_path / "run")
    for streams, channels in (
        (["tank.out"], ["SNH", "Q"]), (["tank.out"], ["TN"]), (["feed", "tank.out"], ["T", "SS"])
    ):
        assert stream_chart(saved, streams, channels) == stream_chart(sol, streams, channels)


def test_saved_table_thins_to_about_max_rows(solved, tmp_path):
    _, sol = solved
    sol.save(tmp_path / "run", streams=["tank.out"])
    saved = aquakin.load_results(tmp_path / "run")
    table = saved_table(saved.read, saved.index, ["tank.out"], ["SNH"], max_rows=2)
    assert table["t"] == [0.0, 1.5]  # every 3rd of 5 rows
    assert stream_chart(saved, "tank.out", "SNH", max_rows=2).series[0].x == (0.0, 1.5)


def test_an_unknown_channel_is_named(solved, tmp_path):
    _, sol = solved
    with pytest.raises(KeyError, match="NH4"):
        stream_chart(sol, "tank.out", "NH4")
    with pytest.raises(KeyError, match="feed has no channel 'TN' \\(an influent gives its flow"):
        stream_chart(sol, "feed", ["SNH", "TN"])
    sol.save(tmp_path / "run", streams=["tank.out"])
    saved = aquakin.load_results(tmp_path / "run")
    with pytest.raises(KeyError, match=r"tank\.out has no channel 'BOD'"):
        stream_chart(saved, "tank.out", "BOD")
    with pytest.raises(KeyError, match="s has no channel 'Q'"):
        stream_chart({"t": [0.0], "columns": {}}, "s", "Q")
