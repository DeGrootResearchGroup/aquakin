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
    monkeypatch.setattr("aquakin.study.charts.chart_specs", lambda path: [])
    assert mcp_charts.chart(str(run)).summary == (
        "This study's results are tables, with no charts: read them with study_results.")


def test_a_steady_state_or_an_analysis_has_no_streams_in_time(run, monkeypatch):
    (run / "results" / "streams.csv").unlink()
    st.write_named_values(run / "results" / "streams.yaml", {"tank": {"SNH": 3.0}})
    assert error("chart", path=str(run), streams=["tank"], channels=["SNH"]).endswith(
        "StudyError: these results hold no series in time (a steady state): read its values "
        "with study_results")
    monkeypatch.setattr("aquakin.study.charts.read_results", lambda path: {"kind": "fisher"})
    with pytest.raises(st.StudyError, match="a fisher study has no streams in time"):
        series_chart(run, "tank", "SNH")
