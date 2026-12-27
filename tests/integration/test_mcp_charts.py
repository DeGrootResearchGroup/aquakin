"""``aquakin mcp``'s ``chart`` tool through a real MCP client: a study's
charts as images the assistant sees, each with its numbers in words, and the
SVG it falls back to without matplotlib."""

from __future__ import annotations

import base64

import numpy as np
import pytest

pytest.importorskip("mcp", reason="the mcp extra is not installed")
pytest.importorskip("matplotlib", reason="the chart's PNG needs matplotlib")

import aquakin.study as st
from aquakin.core.charts import ChartSpec, Reference, Series, summarize, to_png, to_svg
from aquakin.mcp import charts as mcp_charts
from aquakin.study.charts import series_chart
from tests.conftest import study_project
from tests.integration.mcp_client import error, session

T = np.arange(0.0, 2.01, 0.25)


@pytest.fixture
def run(tmp_path):
    """A study whose run in time saved the tank's SNH and flow (written
    directly, as a run writes them), and its folder."""
    project = study_project(tmp_path)
    path = project / "studies" / "short"
    columns = {"tank.SNH": 30 - 10 * T, "tank.Q": 0 * T + 2000, "feed.SNH": 0 * T + 30}
    st.write_trajectory(path / "results" / "streams.csv", T, columns)
    return path


def _content(tool: str, **arguments):
    """A tool call that must succeed: its content blocks."""

    async def calls(client):
        return await client.call_tool(tool, arguments)

    result = session(calls)
    assert not result.is_error, result.content[0].text
    return result.content


def test_a_run_in_time_is_one_picture_with_its_numbers(run):
    """The streams' channel on one chart over the window, with the limit:
    the text is the chart's summary, the image the chart drawn as PNG."""
    text, image = _content(
        "chart", path=str(run), streams=["feed", "tank"], channels=["SNH"], t=[0.5, 1.5], limit=18
    )
    expected = series_chart(run, ["feed", "tank"], ["SNH"], (0.5, 1.5))
    expected = ChartSpec(
        expected.series, expected.x, expected.y, expected.kind, expected.title,
        expected.description, [Reference(18.0, "limit")],
    )
    assert expected.series[1].y == (25.0, 22.5, 20.0, 17.5, 15.0)  # 30 - 10 t from 0.5 to 1.5
    assert text.text == summarize(expected)
    assert "limit 18.00: feed above it at 5 of 5 points; tank above it at 3 of 5 points" in text.text
    assert image.mime_type == "image/png"
    assert base64.b64decode(image.data) == to_png(expected)


@pytest.mark.parametrize("spike", [2500, 2501, 2502])
def test_a_long_runs_figures_are_those_of_every_saved_row(run, spike):
    """A year at 15 min is far more rows than a chart draws: the maximum, the
    last value and the count above the limit are the file's, wherever the
    excursion falls, and the line drawn reaches the maximum."""
    n = 5001
    snh = np.full(n, 10.0)
    snh[spike], snh[-1] = 207.1, 11.0
    t = np.arange(n) / 96
    st.write_trajectory(run / "results" / "streams.csv", t, {"tank.SNH": snh, "tank.Q": 0 * t + 2000})
    picture = mcp_charts.chart(str(run), streams=["tank"], channels=["SNH"], limit=10.5)
    assert "max 207.1 g_N/m³, last 11.00 g_N/m³" in picture.summary
    assert "limit 10.50: SNH above it at 2 of 5001 points" in picture.summary
    compared = mcp_charts.compare([str(run)], "tank", "SNH", limit=10.5)
    assert "short above it at 2 of 5001 points" in compared.summary


def test_an_analysis_draws_its_own_charts_at_most_six(run, monkeypatch):
    """Without streams, the study's own charts; past six, the rest are named,
    and ``which`` picks them."""
    named = [(f"eff.C{i}", ChartSpec([Series("fit", [0, 1], [i, i + 1])], title=f"C{i}"))
             for i in range(8)]
    monkeypatch.setattr("aquakin.study.charts.chart_specs", lambda path: named)
    picture = mcp_charts.chart(str(run))
    assert len(picture.png) == mcp_charts.MAX_CHARTS == 6
    assert picture.summary.endswith("Not drawn (ask for them with which): eff.C6, eff.C7.")
    picked = mcp_charts.chart(str(run), which=["eff.C7", "eff.C0"])
    assert picked.png == (to_png(named[0][1]), to_png(named[7][1]))  # in the study's order
    assert picked.summary == "C0\nx from 0 to 1.000\nfit: min 0, max 1.000, last 1.000\n\n" + (
        "C7\nx from 0 to 1.000\nfit: min 7.000, max 8.000, last 8.000")
    with pytest.raises(ValueError, match=r"no chart \['eff.X'\]: this study charts \['eff.C0'"):
        mcp_charts.chart(str(run), which=["eff.X"])


def test_without_matplotlib_the_charts_are_svg_text(run, monkeypatch):
    def no_matplotlib(spec):
        raise ImportError("no matplotlib")

    monkeypatch.setattr("aquakin.core.charts.to_png", no_matplotlib)
    text, svg = _content("chart", path=str(run), streams=["tank"], channels=["Q"])
    assert svg.text == to_svg(series_chart(run, "tank", "Q"))
    assert text.text.endswith("(matplotlib is not installed, so the charts are SVG text.)")


def test_what_cannot_be_charted_says_why(run, monkeypatch):
    assert error("chart", path=str(run), streams=["tank"]).endswith(
        "ValueError: give streams and channels together (t and limit go with them)")
    assert error("chart", path=str(run)).endswith(
        "StudyError: a simulation's charts need a stream and its channels")
    assert "tank has no channel 'TN'" in error(
        "chart", path=str(run), streams=["tank"], channels=["TN"])
    assert error("chart", path=str(run), streams=["tnak"], channels=["Q"]).endswith(
        "KeyError: no stream 'tnak' in these results; they hold ['feed', 'tank']")
    monkeypatch.setattr("aquakin.study.charts.chart_specs", lambda path: [])
    assert mcp_charts.chart(str(run)).summary == (
        "This study's results are tables, with no charts: read them with study_results.")


@pytest.mark.parametrize("t", [[0.5], [0.5, 1.0, 1.5], [1.5, 0.5]])
def test_a_chart_window_must_be_two_times_in_order(run, t):
    """A window that is not ``[start, end]`` is refused by name, in ``chart``
    and in ``compare``, rather than failing on an index or drawing nothing."""
    message = f"ResultsError: t must be a window [start, end] with start <= end, not {t}"
    for tool, arguments in (
        ("chart", {"path": str(run), "streams": ["tank"], "channels": ["SNH"]}),
        ("compare", {"paths": [str(run)], "stream": "tank", "channel": "SNH"}),
    ):
        assert error(tool, **arguments, t=t).endswith(message)


def test_compare_without_a_study_says_so(run):
    assert error("compare", paths=[], stream="tank", channel="SNH").endswith(
        "ValueError: no study to compare: give one or more study folders")


def test_a_steady_state_or_an_analysis_has_no_streams_in_time(run, monkeypatch):
    (run / "results" / "streams.csv").unlink()
    st.write_named_values(run / "results" / "streams.yaml", {"tank": {"SNH": 3.0}})
    assert error("chart", path=str(run), streams=["tank"], channels=["SNH"]).endswith(
        "StudyError: these results hold no series in time (a steady state): read its values "
        "with study_results")
    monkeypatch.setattr("aquakin.study.charts.read_results", lambda path: {"kind": "fisher"})
    with pytest.raises(st.StudyError, match="a fisher study has no streams in time"):
        series_chart(run, "tank", "SNH")


def _scenario(project, name: str, snh) -> str:
    """A second run of the tank's study in ``project``, its SNH ``snh``."""
    import shutil

    path = project / "studies" / name
    shutil.copytree(project / "studies" / "short", path)
    st.write_trajectory(path / "results" / "streams.csv", T, {"tank.SNH": snh, "tank.Q": 0 * T + 2000})
    return str(path)


def test_compare_draws_one_channel_of_several_studies(run):
    """One chart, a line per study named after it, with the limit, through
    the client; the image is the comparison drawn."""
    from aquakin.study import study_comparison

    other = _scenario(run.parent.parent, "aerated", 20 - 10 * T)
    text, image = _content("compare", paths=[str(run), other], stream="tank", channel="SNH",
                           limit=15)
    spec = study_comparison([run, other], "tank", "SNH")
    assert [s.label for s in spec.series] == ["short", "aerated"]
    assert spec.series[1].y == tuple(20 - 10 * T)
    expected = ChartSpec(spec.series, spec.x, spec.y, spec.kind, spec.title, spec.description,
                         [Reference(15.0, "limit")])
    assert text.text == summarize(expected)
    # 30 - 10 t is above 15 before t = 1.5 (6 of the 9 times), 20 - 10 t before t = 0.5 (2)
    assert "limit 15.00: short above it at 6 of 9 points; aerated above it at 2 of 9 points" in (
        text.text)
    assert base64.b64decode(image.data) == to_png(expected)
    window = study_comparison([run, other], "tank", "SNH", t=(1.0, 2.0))
    assert window.series[0].x == (1.0, 1.25, 1.5, 1.75, 2.0)


def test_studies_of_two_projects_are_named_by_project(run, tmp_path):
    """Two studies named alike take their project's name too; a study named
    twice, or one without streams in time, is refused."""
    from aquakin.study import study_comparison

    elsewhere = study_project(tmp_path / "elsewhere")
    st.write_trajectory(elsewhere / "studies" / "short" / "results" / "streams.csv", T,
                        {"tank.SNH": 0 * T + 5})
    spec = study_comparison([run, elsewhere / "studies" / "short"], "tank", "SNH")
    # both projects are folders named "project": their parents tell them apart
    first = run.parent.parent.parent.name
    assert [s.label for s in spec.series] == [f"{first}/project/short", "elsewhere/project/short"]
    assert spec.series[1].y == (5.0,) * len(T)
    with pytest.raises(ValueError, match="a study is named twice"):
        study_comparison([run, run], "tank", "SNH")
    # folders that differ only between the project and the study: their paths
    import shutil

    beside = run.parent.parent / "archive" / "short"
    shutil.copytree(run, beside)
    spec = study_comparison([run, beside], "tank", "SNH")
    assert [s.label for s in spec.series] == [str(run.resolve()), str(beside.resolve())]
    assert "tank has no channel 'TN'" in error("compare", paths=[str(run)], stream="tank",
                                                channel="TN")
