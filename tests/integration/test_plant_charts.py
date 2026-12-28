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
from aquakin.core.charts.svg import MAX_HOVER, MAX_POINTS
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


def test_a_time_window_cuts_memory_and_saved_alike(solved, tmp_path):
    """Only the times in the window, ends included, from a solution and from
    the same solution saved; a saved read in a window is thinned to about
    ``max_rows`` of the rows in it."""
    _, sol = solved  # saved at 0, 0.5, 1, 1.5, 2
    sol.save(tmp_path / "run", streams=["tank.out"])
    saved = aquakin.load_results(tmp_path / "run")
    memory = stream_chart(sol, "tank.out", "SNH", t=(0.5, 1.5))
    assert memory.series[0].x == (0.5, 1.0, 1.5)
    assert stream_chart(saved, "tank.out", "SNH", t=(0.5, 1.5)) == memory
    # three of the five rows lie in the window: every second of them, from its first
    assert stream_chart(saved, "tank.out", "SNH", t=(0.5, 1.5), max_rows=2).series[0].x == (
        0.5, 1.5)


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


# -- the editor's time-series tests, moved with its drawing --------------------

#: A run in time's results index, as ``read_results`` gives it.
INDEX = {
    "kind": "simulate",
    "time_unit": "d",
    "tables": {
        "measured": {"layout": "trajectory", "rows": 5, "groups": {"tank.out": ["TN"]}},
        "streams": {
            "layout": "trajectory",
            "rows": 5,
            "groups": {"tank.out": ["Q", "SNH", "TN"], "waste": ["Q"]},
        },
    },
}

#: The columns of it ``read_results`` gives for a chart.
RUN = {
    "t": [0.0, 0.5, 1.0, 1.5, 2.0],
    "time_unit": "d",
    "units": {"tank.out.SNH": "g_N/m³", "tank.out.Q": "m³/d"},
    "columns": {
        "tank.out.TN": [20.0, 15.0, 12.5, 12.0, 11.9],
        "tank.out.Q": [2000.0] * 5,
        "tank.out.SNH": [30.0, 10.0, None, 4.0, 3.9],
    },
}


def _chart(table, stream, channel):
    return to_svg(stream_chart(table, stream, channel))


def test_a_run_in_time_is_a_chart_per_channel():
    spec = stream_chart(RUN, "tank.out", "SNH")
    assert [s.label for s in spec.series] == ["SNH"] and spec.series[0].unit == "g_N/m³"
    assert spec.series[0].y == (30.0, 10.0, None, 4.0, 3.9)
    assert spec.description == "SNH of tank.out over time"
    svg = _chart(RUN, "tank.out", "SNH")
    assert svg.startswith('<svg class="ak-chart"') and svg.endswith("</svg>")
    assert "SNH (g_N/m³)" in svg and "time (d)" in svg
    assert svg.count("<polyline") == 1 and svg.count("<title>") == 4  # the gap is skipped
    assert "t = 1.500 d: 4.000 g_N/m³" in svg
    # A flat series sits in the middle of its axis, labelled in full.
    flat = _chart(RUN, "tank.out", "Q")
    assert ">2,000<" in flat and "1,900" in flat
    # Large values on a fine step are labelled in full, not in thousands.
    big = {"t": [0.0, 1.0], "columns": {"s.Q": [18061.0, 18064.0]}}
    assert ">18,062<" in _chart(big, "s", "Q")
    with pytest.raises(KeyError, match="no channel 'NH4'"):
        _chart(RUN, "tank.out", "NH4")


def test_a_chart_asks_for_its_columns_from_the_table_that_holds_them():
    """A measurement comes from ``measured``, flow and species from ``streams``,
    each table asked once, thinned to about ``max_rows``."""
    asked = []

    def read(table, columns, every, t):
        asked.append({"table": table, "columns": columns, "every": every})
        return {"t": RUN["t"], "columns": {c: RUN["columns"][c] for c in columns},
                "units": {c: RUN["units"][c] for c in columns if c in RUN["units"]}}

    table = saved_table(read, INDEX, ["tank.out"], ["TN", "Q", "SNH"], max_rows=MAX_POINTS)
    assert asked == [
        {"table": "measured", "columns": ["tank.out.TN"], "every": 1},
        {"table": "streams", "columns": ["tank.out.Q", "tank.out.SNH"], "every": 1},
    ]
    assert table["columns"] == RUN["columns"] and table["time_unit"] == "d"
    long = {"tables": {"streams": {"rows": 2 * MAX_POINTS + 1, "groups": {"s": ["Q"]}}}}
    asked.clear()
    saved_table(lambda name, columns, every, t: asked.append(every) or {"t": [], "columns": {}},
                long, ["s"], ["Q"], max_rows=MAX_POINTS)
    assert asked == [3]
    with pytest.raises(KeyError, match="waste has no channel 'TN'"):
        saved_table(read, INDEX, ["waste"], ["TN"])


def test_a_stream_indexed_under_the_unit_it_leaves_is_found_by_its_column():
    """Results indexed with an outlet's columns grouped under its unit
    (``tank`` holding ``out.SNH``) still chart the outlet ``tank.out``."""
    index = {"tables": {"streams": {
        "rows": 2, "columns": ["tank.SNH", "tank.out.SNH"],
        "groups": {"tank": ["SNH", "out.SNH"]},
    }}}

    def read(table, columns, every, t):
        return {"t": [0.0, 1.0], "columns": {c: [1.0, 2.0] for c in columns}}

    table = saved_table(read, index, ["tank.out"], ["SNH"])
    assert table["columns"] == {"tank.out.SNH": [1.0, 2.0]}


def test_a_long_run_is_thinned_and_an_empty_one_says_so():
    n = 5000
    run = {"t": [i / 100 for i in range(n)], "columns": {"s.Q": [float(i) for i in range(n)]}}
    svg = _chart(run, "s", "Q")
    assert svg.count("<title>") <= MAX_HOVER + 1
    assert "time (" not in svg  # no unit given, none shown
    empty = _chart({"t": [0.0], "columns": {"s.Q": [None]}}, "s", "Q")
    assert "no finite values" in empty and "<polyline" not in empty


# -- comparison_chart: one channel across several runs -------------------------


def test_a_comparison_is_a_series_per_run_named_after_it(solved, tmp_path):
    """Each run's series is that run's own chart of the channel: a solution
    and the same solution saved give the same values; a run solved with other
    parameters is read with them."""
    from aquakin.plant.charts import comparison_chart

    plant, sol = solved
    p = plant.parameter_values({"asm1.muH": 2.0})
    slow = plant.solve(t_span=(0.0, 2.0), t_eval=jnp.linspace(0.0, 2.0, 5), params=p)
    sol.save(tmp_path / "run", streams=["tank.out"])
    with pytest.raises(KeyError, match=r"saved: tank\.out has no channel 'TN'"):  # not saved
        comparison_chart({"base": sol, "saved": aquakin.load_results(tmp_path / "run")},
                         "tank.out", "TN")
    sol.save(tmp_path / "with TN", streams=["tank.out"],
             observables=[PlantObservable("tank.out", ("TN",))])
    saved = aquakin.load_results(tmp_path / "with TN")
    spec = comparison_chart({"base": sol, "saved": saved, "slow growth": slow}, "tank.out", "TN",
                            params={"slow growth": p})
    assert [s.label for s in spec.series] == ["base", "saved", "slow growth"]
    assert spec.series[0].y == stream_chart(sol, "tank.out", "TN").series[0].y
    assert spec.series[1].y == spec.series[0].y
    assert spec.series[2].y == stream_chart(slow, "tank.out", "TN", params=p).series[0].y
    assert spec.series[2].y != spec.series[0].y  # the slower growth leaves more nitrogen
    assert (spec.title, spec.y.label, spec.y.unit, spec.x.unit) == (
        "TN (g_N/m³)", "TN", "g_N/m³", "d")
    assert spec.description == "TN of tank.out: base, saved, slow growth"
    window = comparison_chart({"base": sol}, "tank.out", "TN", t=(1.0, 2.0))
    assert window.series[0].x == (1.0, 1.5, 2.0)


def test_a_comparison_of_runs_in_different_units_or_clocks(solved):
    from aquakin.plant.charts import comparison_chart

    a = {"t": [0.0, 1.0], "columns": {"s.X": [1.0, 2.0]}, "units": {"s.X": "g/m³"}, "time_unit": "d"}
    b = {**a, "units": {"s.X": "mol/L"}}
    assert comparison_chart({"a": a, "b": b}, "s", "X").y.unit == ""  # no unit they share
    with pytest.raises(ValueError, match=r"different units \(d, h\): compare runs on one clock"):
        comparison_chart({"a": a, "b": {**a, "time_unit": "h"}}, "s", "X")
    with pytest.raises(ValueError, match="needs at least one run"):
        comparison_chart({}, "s", "X")
    with pytest.raises(KeyError, match="b: s has no channel 'Y'"):
        comparison_chart({"a": {**a, "columns": {"s.Y": [0.0, 0.0]}}, "b": a}, "s", "Y")


# -- compliance_chart: how a series met one limit ------------------------------


@pytest.fixture(scope="module")
def day(solved):
    """The tank over one day, saved every hour (period means need whole periods)."""
    plant, _ = solved
    return plant, plant.solve(t_span=(0.0, 1.0), t_eval=jnp.linspace(0.0, 1.0, 25))


def test_a_compliance_chart_draws_what_evaluate_plant_judged(day):
    """The series, the six-hour flow-weighted means as steps (the largest is
    the value ``check_limit`` reports), the limit and the worst period, and the
    verdict in words."""
    from aquakin.plant import Limit
    from aquakin.plant.charts import compliance_chart
    from aquakin.plant.performance import EvaluationSettings, evaluate_plant

    plant, sol = day
    limit = Limit("tank.out", "SNH", 5.0, period=0.25)
    spec = compliance_chart(plant, sol, limit)
    (result,) = evaluate_plant(plant, sol, settings=EvaluationSettings(limits=(limit,))).compliance
    snh, steps = spec.series
    s = plant.stream(sol, "tank.out")
    np.testing.assert_array_equal(snh.y, np.asarray(s.C)[:, s.model.species_index["SNH"]])
    assert steps.label == "period means" and len(steps.x) == 8  # four periods, two ends each
    assert steps.x[:4] == (0.0, 0.25, 0.25, 0.5)
    assert max(steps.y) == result.value  # the worst period's mean, as evaluated
    # each step is its own period's mean: the flow is constant, so the
    # flow-weighted mean is the trapezoidal time average over that period
    t = np.asarray(sol.t)
    for k in range(4):
        inside = (t >= 0.25 * k - 1e-12) & (t <= 0.25 * (k + 1) + 1e-12)
        mean = np.trapezoid(np.asarray(snh.y)[inside], t[inside]) / 0.25
        assert steps.y[2 * k] == steps.y[2 * k + 1] == pytest.approx(mean, rel=1e-9)
    (span,) = spec.spans
    assert (span.start, span.end, span.label) == (result.worst_start, result.worst_start + 0.25,
                                                   "worst period")
    assert spec.references[0].value == 5.0 and spec.references[0].label == "limit"
    verdict = "met" if result.passed else "exceeded"
    assert spec.description == f"0.25 d mean: {result.value:.4g} g_N/m³ against 5, {verdict}"
    assert (spec.title, spec.y.unit) == ("SNH of tank.out (g_N/m³)", "g_N/m³")


def test_a_load_limit_is_drawn_as_the_mass_flow(day):
    """``Q·C`` in kg per day, as the limit judges it."""
    from aquakin.plant import Limit
    from aquakin.plant.charts import compliance_chart

    plant, sol = day
    spec = compliance_chart(plant, sol, Limit("tank.out", "SNH", 50.0, basis="load"))
    s = plant.stream(sol, "tank.out")
    snh = np.asarray(s.C)[:, s.model.species_index["SNH"]]
    np.testing.assert_allclose(spec.series[0].y, np.asarray(s.Q) * snh * 1e-3, rtol=1e-12)
    assert (spec.series[0].label, spec.series[0].unit) == ("SNH load", "kg_N/d")
    assert spec.description.startswith("mean load: ")


@pytest.mark.parametrize(
    ("limit", "said"),
    [
        (dict(basis="time_above", allowed=0.1), "fraction of the time above it: "),
        (dict(basis="max"), "maximum: "),
        (dict(basis="percentile", q=95), "95th percentile: "),
        (dict(period=5.0), "5 d mean: "),  # longer than the day: taken whole
    ],
)
def test_a_limit_without_whole_periods_has_no_steps(day, limit, said):
    """No period, a fraction of time, or a period longer than the series: the
    series and the limit alone, and the statistic named."""
    from aquakin.plant import Limit
    from aquakin.plant.charts import compliance_chart

    plant, sol = day
    spec = compliance_chart(plant, sol, Limit("tank.out", "SNH", 5.0, **limit))
    assert [s.label for s in spec.series] == ["SNH"] and spec.spans == ()
    assert spec.description.startswith(said)


def test_a_compliance_chart_takes_the_evaluations_window(day):
    from aquakin.plant import Limit
    from aquakin.plant.charts import compliance_chart

    plant, sol = day
    spec = compliance_chart(plant, sol, Limit("tank.out", "SNH", 5.0), window=(0.5, 1.0))
    assert spec.series[0].x[0] == 0.5 and len(spec.series[0].x) == 13
    with pytest.raises(ValueError, match="holds none of the solution's times"):
        compliance_chart(plant, sol, Limit("tank.out", "SNH", 5.0), window=(2.0, 3.0))


def test_period_statistics_are_stepped_and_only_a_worst_period_is_shaded(day):
    """With a period, a percentile of the period means and their largest are
    drawn as steps; only the largest has a worst period (a percentile has
    none, as ``check_limit`` reports)."""
    from aquakin.plant import Limit
    from aquakin.plant.charts import compliance_chart

    plant, sol = day
    largest = compliance_chart(plant, sol, Limit("tank.out", "SNH", 5.0, basis="max", period=0.25))
    q90 = compliance_chart(plant, sol, Limit("tank.out", "SNH", 5.0, basis="percentile", q=90,
                                             period=0.25))
    assert [s.label for s in largest.series] == ["SNH", "period means"]
    assert largest.series[1].y == q90.series[1].y  # the same period means
    assert largest.description.startswith("0.25 d mean, the largest: ")
    assert len(largest.spans) == 1 and q90.spans == ()
    assert q90.description.startswith("90th percentile of the 0.25 d means: ")


def test_a_compliance_chart_steps_over_whole_periods_with_saves_off_the_edges():
    """Saves every 7 days and a 30-day period: the period means are drawn from
    each period's start to its end (days 0, 30, 60), not from its first save
    to its last, at the means the evaluation judges (#2000)."""
    from aquakin.plant import Limit
    from aquakin.plant.charts import limit_chart

    t = np.arange(0.0, 64.0, 7.0)
    c = 3.0 + 0.5 * t
    spec = limit_chart(t, np.full(t.shape, 100.0), c, "g/m3", 1.0, Limit("effluent", "TN", 20.0, period=30.0), "d")
    steps = next(s for s in spec.series if s.label == "period means")
    np.testing.assert_array_equal(steps.x, [0.0, 30.0, 30.0, 60.0])
    np.testing.assert_allclose(steps.y, [10.5, 10.5, 25.5, 25.5], rtol=1e-12)
    (span,) = spec.spans
    assert (span.start, span.end) == (30.0, 60.0)
    assert spec.description.endswith("25.5 g/m3 against 20, exceeded")
