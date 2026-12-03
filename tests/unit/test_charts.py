"""``ChartSpec`` and its renderers.

The SVG renderer is the editor's drawing moved into core: the files in
``tests/fixtures/charts/`` are the SVG ``aquakin_ui/results.py`` drew for each
case of ``cases.json`` before the move, and the renderer must draw them again
byte for byte. The matplotlib renderer is checked against the spec it drew.
"""

import json
import xml.etree.ElementTree as ET

import pytest

from aquakin.core.charts import Axis, ChartSpec, Reference, Series, Span, to_svg
from aquakin.core.charts.svg import MAX_HOVER, MAX_POINTS, NO_VALUE, fmt
from tests.conftest import FIXTURES

CHARTS = FIXTURES / "charts"
CASES = json.loads((CHARTS / "cases.json").read_text())


def _xy_spec(line=None, dots=None, *, title, label, x_name, x_unit="", y_unit="",
             reference=None, x_axis=None):
    """The spec of what the editor's ``xy_chart`` drew from these arguments:
    the line is the fit and the dots the data, on one axis."""
    series = []
    if line:
        series.append(Series("fit", [a for a, _ in line], [b for _, b in line], unit=y_unit))
    if dots:
        series.append(
            Series("data", [a for a, _ in dots], [b for _, b in dots], unit=y_unit, mark="points")
        )
    return ChartSpec(
        series,
        x=Axis(x_axis if x_axis is not None else ("time" if x_unit else ""), x_unit, x_name),
        kind="xy",
        title=title,
        description=label,
        references=[Reference(*reference)] if reference else [],
    )


XY_CASES = [name for name, case in CASES.items() if case["call"] == "xy_chart"]


@pytest.mark.parametrize("name", XY_CASES)
def test_svg_draws_what_the_editor_drew(name):
    """Every xy case is drawn byte for byte as the editor drew it."""
    expected = (CHARTS / f"{name}.svg").read_text().rstrip("\n")
    assert to_svg(_xy_spec(**CASES[name]["kwargs"])) == expected


def _svg(spec, **kwargs):
    return ET.fromstring(to_svg(spec, **kwargs))


def _by_class(svg, tag, cls):
    return [e for e in svg.iter(tag) if e.get("class") == cls]


def test_spec_round_trips_through_json():
    spec = ChartSpec(
        [Series("TN", [0, 1, 2], [10.0, float("nan"), 12.0], unit="g_N/m³"),
         Series("data", [0.5], [11.0], mark="points")],
        x=Axis("time", "d", "t"),
        y=Axis("TN", "g_N/m³"),
        title="TN",
        description="TN of effluent",
        references=[Reference(18.0, "limit")],
        spans=[Span(1.0, 2.0, "worst week")],
    )
    data = json.loads(json.dumps(spec.to_dict(), allow_nan=False))
    assert data["series"][0]["y"] == [10.0, None, 12.0]  # NaN goes to JSON as null
    assert ChartSpec.from_dict(data) == spec


def test_series_values_are_floats_and_non_finite_is_none():
    s = Series("a", [0, 1, 2, 3], [1, None, float("inf"), 2.5])
    assert s.x == (0.0, 1.0, 2.0, 3.0) and s.y == (1.0, None, None, 2.5)
    assert s.points == [(0.0, 1.0), (3.0, 2.5)]


def test_spec_refuses_what_no_renderer_draws():
    with pytest.raises(ValueError, match="2 x values but 1 y values"):
        Series("a", [0, 1], [1])
    with pytest.raises(ValueError, match="mark 'bars' is not one of"):
        Series("a", [0], [1], mark="bars")
    with pytest.raises(ValueError, match="chart kind 'pie' is not one of"):
        ChartSpec([], kind="pie")
    with pytest.raises(TypeError, match="colour"):
        ChartSpec.from_dict({"series": [{"label": "a", "colour": "red"}]})


def test_axis_name_is_symbol_else_label():
    assert Axis("time", "d", "t").name == "t"
    assert Axis("asm1.muH").name == "asm1.muH"


def test_two_lines_share_a_legend_and_a_tooltip():
    """Two lines on one time axis: a legend entry each (the second in the
    palette's second colour), and each hover band names both values."""
    spec = ChartSpec(
        [Series("influent", [0, 1, 2], [40, 42, 41], unit="g_N/m³"),
         Series("effluent", [0, 1, 2], [10, 9, None], unit="g_N/m³")],
        x=Axis("time", "d", "t"),
    )
    svg = _svg(spec)
    texts = [t.text for t in _by_class(svg, "text", "ak-chart-axis")]
    assert "influent" in texts and "effluent" in texts and "time (d)" not in texts
    assert [p.get("class") for p in svg.iter("polyline")] == [
        "ak-chart-line", "ak-chart-line ak-chart-c1"]
    bands = _by_class(svg, "g", "ak-chart-hit")
    tips = [b.find("title").text for b in bands]
    assert tips == [
        "t = 0 d: influent 40.00 g_N/m³; effluent 10.00 g_N/m³",
        "t = 1.000 d: influent 42.00 g_N/m³; effluent 9.000 g_N/m³",
        f"t = 2.000 d: influent 41.00 g_N/m³; effluent {NO_VALUE} g_N/m³",
    ]
    # a crosshair dot per value there is: none for the missing one
    assert [len(b.findall("circle")) for b in bands] == [2, 2, 1]
    assert bands[0].findall("circle")[1].get("class") == "ak-chart-c1"


def test_a_line_on_other_times_gets_no_hover_dot():
    spec = ChartSpec([Series("a", [0, 1], [1, 2]), Series("b", [0, 2], [3, 4])])
    bands = _by_class(_svg(spec), "g", "ak-chart-hit")
    # the axis has no name, so the tooltip gives the value of x alone
    assert [b.find("title").text for b in bands] == ["0: 1.000", "1.000: 2.000"]
    assert all(len(b.findall("circle")) == 1 for b in bands)


def test_each_series_takes_its_marks_colour_unless_taken():
    """Lines are drawn in the first colour and points in the second, as the
    page styles them; a series whose colour an earlier one took gets the
    first colour still free."""
    spec = ChartSpec(
        [Series("data", [0, 1], [1, 2], mark="points"), Series("model", [0, 1], [1.5, 2.5]),
         Series("other", [0, 1], [1, 3]), Series("more data", [0, 1], [2, 2], mark="points")]
    )
    svg = _svg(spec)
    dots = {c.get("class") for c in svg.iter("circle") if c.find("title") is not None}
    assert dots == {"ak-chart-dot", "ak-chart-dot ak-chart-c3"}
    assert [p.get("class") for p in svg.iter("polyline")] == [
        "ak-chart-line", "ak-chart-line ak-chart-c2"]


def test_span_is_shaded_within_the_data_and_labelled():
    spec = ChartSpec(
        [Series("TN", [0, 10], [5, 15])],
        spans=[Span(8, 20, "worst"), Span(-5, -1, "before the run"), Span(2, 3)],
    )
    svg = _svg(spec, width=420)
    rect, unlabelled = _by_class(svg, "rect", "ak-chart-span")
    assert float(unlabelled.get("x")) == pytest.approx(52 + 0.2 * 356, abs=0.05)
    # x from 8 to the data's end at 10: 80 % to 100 % of the 356 px plot from x = 52
    assert float(rect.get("x")) == pytest.approx(52 + 0.8 * 356, abs=0.05)
    assert float(rect.get("width")) == pytest.approx(0.2 * 356, abs=0.1)
    assert "worst" in [t.text for t in svg.iter("text")]
    texts = [t.text for t in svg.iter("text")]
    assert "before the run" not in texts and texts.count("worst") == 1


def test_reference_widens_the_y_range():
    spec = ChartSpec([Series("TN", [0, 1], [5, 6])], references=[Reference(18, "limit")])
    svg = _svg(spec)
    ticks = [float(t.text) for t in _by_class(svg, "text", "ak-chart-axis")
             if t.get("text-anchor") == "end" and t.text.replace(".", "").isdigit()]
    assert max(ticks) >= 18


def test_long_line_is_thinned_with_its_last_point():
    n = 2 * MAX_POINTS + 2  # stride 3; the last index, 4001, is not a multiple
    spec = ChartSpec([Series("a", range(n), [float(i % 7) for i in range(n)])])
    svg = _svg(spec)
    (line,) = svg.iter("polyline")
    points = line.get("points").split()
    assert len(points) == len(range(0, n, 3)) + 1
    assert points[-1].startswith("408.0,")  # the last time at the right edge
    assert len(_by_class(svg, "g", "ak-chart-hit")) <= MAX_HOVER


def test_no_point_says_so():
    svg = to_svg(ChartSpec([Series("a", [0, 1], [None, float("nan")])], title="Q"))
    assert ">no finite values<" in svg and "<polyline" not in svg


@pytest.mark.parametrize(
    ("value", "text"),
    [(None, NO_VALUE), (0, "0"), (12345.6, "12,346"), (2.5, "2.500"), (1e-4, "1.000e-04"),
     (2e9, "2.000e+09"), (-0.0123, "-0.01230")],
)
def test_fmt(value, text):
    assert fmt(value) == text


matplotlib = pytest.importorskip("matplotlib")  # the optional `plot` extra
matplotlib.use("Agg")


@pytest.fixture
def plt():
    import matplotlib.pyplot as plt

    yield plt
    plt.close("all")


def test_draw_puts_every_part_of_the_spec_on_the_axes(plt):
    from aquakin.core.charts import draw

    spec = ChartSpec(
        [Series("model", [0, 1, 2], [1.0, None, 3.0], unit="g/m³"),
         Series("data", [0.5, 1.5], [1.2, 2.9], mark="points")],
        x=Axis("time", "d", "t"),
        y=Axis("TN", "g/m³"),
        title="Effluent TN",
        references=[Reference(2.5, "limit"), Reference(0.5)],
        spans=[Span(1.0, 2.0, "worst day"), Span(0.0, 0.5)],
    )
    ax = draw(spec, lw=3)
    assert (ax.get_xlabel(), ax.get_ylabel(), ax.get_title()) == (
        "time [d]", "TN [g/m³]", "Effluent TN")
    model, data, limit, floor = ax.lines
    assert model.get_label() == "model" and model.get_linewidth() == 3
    assert list(model.get_ydata()[[0, 2]]) == [1.0, 3.0] and model.get_ydata()[1] != model.get_ydata()[1]
    assert data.get_linestyle() == "None" and data.get_marker() == "o"
    assert list(limit.get_ydata()) == [2.5, 2.5] and list(floor.get_ydata()) == [0.5, 0.5]
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["model", "data"]
    # the unlabelled reference and span get no text
    assert sorted(t.get_text() for t in ax.texts) == ["limit", "worst day"]
    band, first = ax.patches
    assert band.get_x() == 1.0 and band.get_width() == 1.0
    assert first.get_x() == 0.0 and first.get_width() == 0.5


def test_draw_one_series_has_no_legend_and_a_unit_only_axis(plt):
    from aquakin.core.charts import draw

    fig, ax = plt.subplots()
    out = draw(ChartSpec([Series("a", [0, 1], [1, 2])], y=Axis("", "m³/d")), ax)
    assert out is ax and ax.get_legend() is None
    assert (ax.get_xlabel(), ax.get_ylabel(), ax.get_title()) == ("", "[m³/d]", "")
