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


def _xy(**kwargs):
    """The SVG element of :func:`_xy_spec`'s chart."""
    return ET.fromstring(to_svg(_xy_spec(**kwargs)))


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


@pytest.mark.parametrize("value", [9.0, -9.0])
def test_long_line_is_drawn_through_its_highest_and_lowest_points(value):
    """An excursion between the thinned line's points is still drawn: the axis
    and the stated maximum count it."""
    n, at = 3 * MAX_POINTS, 3001  # stride 3, which skips index 3001
    spec = ChartSpec([Series("a", range(n), [value if i == at else 1.0 for i in range(n)])])
    (line,) = _svg(spec).iter("polyline")
    ys = [float(p.split(",")[1]) for p in line.get("points").split()]
    off = [y for y in ys if y != ys[0]]
    assert len(off) == 1 and (off[0] < ys[0]) == (value > 1.0)  # up the page is smaller


def test_long_series_of_points_is_drawn_over_its_whole_span():
    """30 days of 15-minute data (2880 points) with a one-sample excursion on
    day 27 (#1588): the dots reach the last day, at the plot's right edge, and
    the excursion is among them; the first 2000 alone stopped at day 20.8."""
    n = 30 * 96
    days = [i / 96 for i in range(n)]
    spike = 27 * 96 + 1  # an odd index: an even stride would skip it
    values = [9.0 if i == spike else 1.0 + 0.1 * (i % 3) for i in range(n)]
    svg = _svg(ChartSpec([Series("SNH", days, values, mark="points")], x=Axis("time", "d")))
    dots = _by_class(svg, "circle", "ak-chart-dot")
    assert len(dots) <= MAX_POINTS
    tips = [d.find("title").text for d in dots]
    assert f"SNH time = {fmt(days[spike])} d: 9.000" in tips
    # the last day's points at the right edge: x = 52 + 356 (29.99 of 29.99 days)
    assert max(float(d.get("cx")) for d in dots) == pytest.approx(408.0, abs=0.05)
    assert min(float(d.get("cx")) for d in dots) == pytest.approx(52.0, abs=0.05)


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


def test_summarize_says_each_series_reference_and_span():
    from aquakin.core.charts import summarize

    spec = ChartSpec(
        [Series("TN", [0, 1, 2], [9, 14, 11], unit="g_N/m³"), Series("gap", [0, 1], [None, None])],
        x=Axis("time", "d", "t"),
        title="TN (g_N/m³)",
        description="TN of effluent over time",
        references=[Reference(12), Reference(14, "limit")],
        spans=[Span(1, 2, "worst day"), Span(0, 0.5)],
    )
    assert summarize(spec).splitlines() == [
        "TN (g_N/m³)",
        "TN of effluent over time",
        "time (d) from 0 to 2.000",
        "TN: min 9.000 g_N/m³, max 14.00 g_N/m³, last 11.00 g_N/m³",
        "gap: no finite values",
        "reference 12.00: TN above it at 1 of 3 points",  # the gap has no points to count
        "limit 14.00: TN above it at 0 of 3 points",  # a value at the limit is not above it
        "worst day: 1.000 to 2.000",
        "span: 0 to 0.5000",
    ]
    assert summarize(ChartSpec([Series("a", [], [])])) == "a: no finite values"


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
    # each span's x range in data coordinates, read from its outline: axvspan
    # returns a Polygon before matplotlib 3.9 and a Rectangle from 3.9 on
    band, first = ([float(x) for x in (xs.min(), xs.max())] for xs in (
        p.get_patch_transform().transform(p.get_path().vertices)[:, 0] for p in ax.patches))
    assert band == [1.0, 2.0]
    assert first == [0.0, 0.5]


def test_draw_one_series_has_no_legend_and_a_unit_only_axis(plt):
    from aquakin.core.charts import draw

    fig, ax = plt.subplots()
    out = draw(ChartSpec([Series("a", [0, 1], [1, 2])], y=Axis("", "m³/d")), ax)
    assert out is ax and ax.get_legend() is None
    assert (ax.get_xlabel(), ax.get_ylabel(), ax.get_title()) == ("", "[m³/d]", "")


# -- the editor's chart tests, moved with its drawing --------------------------
# Drawn to hand-computed geometry: the chart is 420 x 200 with margins left 52,
# right 12, top 26, bottom 22, so the plot area is 356 x 152: x runs from 52 to
# 408 and y from 178 (the lowest tick) up to 26 (the highest).


def _texts(svg, cls="ak-chart-axis"):
    return [t.text for t in svg.iter("text") if t.get("class") == cls]


def _points(svg):
    (line,) = list(svg.iter("polyline"))
    return [tuple(map(float, p.split(","))) for p in line.get("points").split()]


DIAGONAL = [(0.0, 0.0), (10.0, 10.0)]


def test_a_line_is_drawn_to_its_ticks():
    """``[0, 10]`` gets y ticks 0, 5, 10 (four steps of 2.5 round up to 5) and
    x ticks every 2 (five steps of 2); the line runs corner to corner."""
    svg = _xy(title="SNH", label="SNH of eff", x_name="t", line=DIAGONAL)
    assert svg.get("viewBox") == "0 0 420 200" and svg.get("aria-label") == "SNH of eff"
    assert _texts(svg, "ak-chart-title") == ["SNH"]
    assert _texts(svg) == ["0", "5", "10", "0", "2", "4", "6", "8", "10"]
    grid = [float(g.get("y1")) for g in svg.iter("line") if g.get("class") == "ak-chart-grid"]
    assert grid == [178.0, 102.0, 26.0]
    assert _points(svg) == [(52.0, 178.0), (408.0, 26.0)]


def test_hovering_a_line_shows_each_sampled_point():
    """One band per point, split halfway between neighbours, each with its
    value in a tooltip."""
    svg = _xy(title="T", label="L", x_name="t", x_unit="d", y_unit="g/m³", line=DIAGONAL)
    bands = [g for g in svg.iter("g") if g.get("class") == "ak-chart-hit"]
    assert [g.find("title").text for g in bands] == ["t = 0 d: 0 g/m³", "t = 10.00 d: 10.00 g/m³"]
    rects = [(float(g.find("rect").get("x")), float(g.find("rect").get("width"))) for g in bands]
    assert rects == [(52.0, 178.0), (230.0, 178.0)]
    assert _texts(svg)[-1] == "time (d)"  # the axis title, from the unit


def test_missing_values_are_left_out_of_the_line():
    svg = _xy(title="T", label="L", x_name="t", line=[(0.0, 0.0), (5.0, None), (10.0, 10.0)])
    assert _points(svg) == [(52.0, 178.0), (408.0, 26.0)]


def test_a_reference_is_a_labelled_hairline_at_its_value():
    svg = _xy(title="T", label="L", x_name="k", line=DIAGONAL, reference=(5.0, "threshold"))
    (ref,) = [g for g in svg.iter("line") if g.get("class") == "ak-chart-ref"]
    assert (float(ref.get("y1")), float(ref.get("y2"))) == (102.0, 102.0)
    label = next(t for t in svg.iter("text") if t.text == "threshold")
    assert float(label.get("y")) == 98.0


def test_a_reference_outside_the_data_widens_the_axis():
    svg = _xy(title="T", label="L", x_name="k", line=DIAGONAL, reference=(20.0, "limit"))
    assert _texts(svg)[:5] == ["0", "5", "10", "15", "20"]
    (ref,) = [g for g in svg.iter("line") if g.get("class") == "ak-chart-ref"]
    assert float(ref.get("y1")) == 26.0


def test_data_and_fit_together_get_a_legend_instead_of_the_axis_title():
    svg = _xy(
        title="T",
        label="L",
        x_name="t",
        line=DIAGONAL,
        dots=[(0.0, 1.0), (10.0, None)],
        x_axis="time",
    )
    texts = _texts(svg)
    assert "fit" in texts and "data" in texts and "time" not in texts
    dots = [c for c in svg.iter("circle") if c.get("class") == "ak-chart-dot"]
    assert len(dots) == 2  # the one data point, and the legend's
    point = dots[1]
    assert (float(point.get("cx")), float(point.get("cy"))) == (52.0, 162.8)
    assert point.find("title").text == "data t = 0: 1.000"


def test_a_data_point_tooltip_carries_its_units():
    svg = _xy(title="T", label="L", x_name="t", x_unit="d", y_unit="g/m³", dots=DIAGONAL)
    tips = [c.find("title").text for c in svg.iter("circle") if c.get("class") == "ak-chart-dot"]
    assert tips == ["data t = 0 d: 0 g/m³", "data t = 10.00 d: 10.00 g/m³"]


def test_markup_in_a_title_is_text():
    svg = to_svg(_xy_spec(title="<b>&", label='"x"', x_name="t", line=DIAGONAL))
    assert "&lt;b&gt;&amp;" in svg and 'aria-label="&quot;x&quot;"' in svg
    assert ET.fromstring(svg).find("text").text == "<b>&"


def test_a_chart_with_no_values_says_so():
    svg = _xy(title="T", label="L", x_name="t", line=[(0.0, None)], dots=[])
    assert _texts(svg) == ["no finite values"] and svg.find("polyline") is None


# -- a calibration's charts (integrate/charts.py) -----------------


def test_a_calibrate_view_charts_each_fitted_channel():
    """A fit and its data: the fit as a line, the data as points with a legend;
    a channel without data is the fit alone, with the axis title."""
    from aquakin.integrate.charts import fit_chart

    snh = _svg(fit_chart("eff", "SNH", ([0.0, 5.0, 10.0], [0.0, 5.0, 10.0]),
                         ([0.0, 10.0], [1.0, 9.0])))
    sno = _svg(fit_chart("eff", "SNO", ([0.0, 5.0, 10.0], [10.0, 5.0, 0.0])))
    assert snh.get("aria-label") == "SNH of eff: data and fit"
    assert _texts(snh, "ak-chart-title") == ["eff SNH"]
    assert _points(snh) == [(52.0, 178.0), (230.0, 102.0), (408.0, 26.0)]
    assert len([c for c in snh.iter("circle") if c.get("class") == "ak-chart-dot"]) == 3
    assert {"fit", "data"} <= set(_texts(snh)) and "time" not in _texts(snh)  # the legend
    tips = [c.find("title").text for c in snh.iter("circle") if c.find("title") is not None]
    assert tips == ["data t = 0: 1.000", "data t = 10.00: 9.000"]
    # No data for SNO: the fit alone, with the axis title instead of a legend.
    assert [c for c in sno.iter("circle") if c.get("class") == "ak-chart-dot"] == []
    assert _texts(sno)[-1] == "time"


def test_a_profile_view_charts_the_rise_against_its_threshold():
    from aquakin.integrate.charts import profile_chart

    svg = _svg(profile_chart("m.a", [0.0, 1.0, 2.0], [10.0, 0.0, 20.0], 5.0))
    # y ticks 0, 10, 20 (20/4 = 5 rounds up to 10); the threshold at 5 sits a
    # quarter of the way up: 178 - 152/4 = 140.
    (ref,) = [g for g in svg.iter("line") if g.get("class") == "ak-chart-ref"]
    assert float(ref.get("y1")) == 140.0
    assert _points(svg) == [(52.0, 102.0), (230.0, 178.0), (408.0, 26.0)]
    assert "m.a" in _texts(svg)  # the x-axis title
    assert _texts(svg, "ak-chart-title") == ["Profile of m.a"]
    assert svg.get("aria-label") == "likelihood profile of m.a"
    # a table without its rise draws no line, only the threshold
    bare = _svg(profile_chart("m.a", [0.8, 1.0], [], 1.92))
    assert _texts(bare) == ["no finite values"]


def test_a_posterior_is_a_histogram_of_each_parameters_draws():
    """The counts at the bins' centres."""
    from aquakin.integrate.charts import histogram_chart

    spec = histogram_chart("m.a", [1.9, 2.0, 2.1], [3, 7])
    assert spec.series[0].x == pytest.approx((1.95, 2.05), abs=1e-12)
    assert spec.series[0].y == (3.0, 7.0)
    assert (spec.title, spec.x.label, spec.description) == (
        "Posterior of m.a", "m.a", "histogram of the draws of m.a")
    assert _texts(_svg(spec), "ak-chart-title") == ["Posterior of m.a"]


def test_to_png_draws_the_spec_at_its_size_without_pyplot(plt):
    """A PNG of ``width * dpi`` by ``height * dpi`` pixels (read from its
    header), drawn as ``draw`` draws, and no pyplot figure left open."""
    import struct
    from io import BytesIO

    from aquakin.core.charts import draw, to_png

    spec = ChartSpec([Series("a", [0, 1, 2], [1, 3, 2])], x=Axis("time", "d"), title="A")
    png = to_png(spec, width=5, height=3, dpi=80)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert struct.unpack(">II", png[16:24]) == (400, 240)
    assert plt.get_fignums() == []
    # the same picture as drawing the spec on axes of that size and saving them
    fig = plt.figure(figsize=(5, 3), dpi=80, layout="constrained")
    draw(spec, fig.subplots())
    out = BytesIO()
    fig.savefig(out, format="png")
    assert out.getvalue() == png
