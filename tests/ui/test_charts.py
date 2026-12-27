"""Each study kind's view against a hand-built structure.

The charts come drawn by the worker (``study_charts``); a view shows them as
they are. How they are drawn is tested with the drawing, in
``tests/unit/test_charts.py``.
"""

import pytest

from aquakin_ui.results import NO_VALUE, analysis_view

#: Charts as the worker's ``study_charts`` gives them.
CHARTS = [{"channel": "eff.SNH", "svg": "<svg>SNH</svg>"}, {"channel": "eff.SNO", "svg": "<svg/>"}]


# -- each study kind's view --------------------------------------------------


def test_a_fisher_view():
    view = analysis_view(
        {
            "kind": "fisher",
            "summary": {
                "values": {"m.a": 2.0, "m.b": 0.5},
                "std": {"m.a": 0.1, "m.b": 0.02},
                "criteria": {"D": 12.5, "A": 0.25},
            },
            "matrix": {"names": ["m.a", "m.b"], "rows": [[100.0, 0.0], [0.0, 2500.0]]},
        }
    )
    assert view == {
        "lines": [],
        "tables": [
            {
                "title": "Parameters",
                "columns": ["parameter", "value", "standard deviation"],
                "rows": [["m.a", "2.000", "0.1000"], ["m.b", "0.5000", "0.02000"]],
            },
            {
                "title": "Design criteria",
                "columns": ["criterion", "value"],
                "rows": [["D", "12.50"], ["A", "0.2500"]],
            },
            {
                "title": "Information matrix (log-parameters where transformed)",
                "columns": ["", "m.a", "m.b"],
                "rows": [["m.a", "100.0", "0"], ["m.b", "0", "2,500"]],
            },
        ],
        "charts": [],
    }


def test_a_fisher_view_without_a_matrix_shows_no_matrix_table():
    view = analysis_view({"kind": "fisher", "summary": {"values": {"m.a": 1.0}, "std": None}})
    assert [t["title"] for t in view["tables"]] == ["Parameters", "Design criteria"]
    assert view["tables"][1]["rows"] == []


def test_a_rank_view_defaults_to_the_d_criterion():
    view = analysis_view(
        {
            "kind": "rank",
            "table": {"candidate": ["eff.SNH", "eff.SNO"], "D": [3.0, 1.5]},
        }
    )
    assert view["tables"] == [
        {
            "title": "Sensor sets, best first",
            "columns": ["rank", "sensor set", "D", "improvement"],
            "rows": [["1", "eff.SNH", "3.000", NO_VALUE], ["2", "eff.SNO", "1.500", NO_VALUE]],
        }
    ]
    assert view["charts"] == [] and len(view["lines"]) == 1


def test_a_calibrate_view_lists_its_fit_and_shows_the_workers_charts():
    view = analysis_view(
        {
            "kind": "calibrate",
            "summary": {
                "fitted": {"m.a": 1.5},
                "std": {},
                "converged": True,
                "iterations": 7,
                "message": "converged",
            },
            "charts": CHARTS,
        }
    )
    assert view["lines"] == ["The fit converged after 7 iterations (converged)."]
    assert view["tables"] == [
        {
            "title": "Fitted parameters",
            "columns": ["parameter", "value", "standard deviation"],
            "rows": [["m.a", "1.500", NO_VALUE]],
        }
    ]
    assert view["charts"] == CHARTS  # as the worker drew them


@pytest.mark.parametrize(
    ("recorded", "label"),
    [
        ({"delta": 1.92, "level": 0.95}, "95 %"),
        ({"delta": 1.353, "level": 0.9}, "90 %"),
        ({"delta": 1.353}, "90 %"),  # results saved before the level was
        ({}, "95 %"),  # and before the threshold was
    ],
)
def test_a_profile_s_interval_is_labelled_with_its_own_level(recorded, label):
    """A study's own ``delta`` gave an interval still called a 95 % one (#2007)."""
    summary = {"parameter": "m.a", "mle": 1.0, "ci": [0.9, 1.2], **recorded}
    (line,) = analysis_view({"kind": "profile", "summary": summary, "charts": []})["lines"]
    assert f"= 1.000. {label} interval: 0.9000 to 1.200 " in line


def test_a_profile_view_states_its_interval_and_table():
    view = analysis_view(
        {
            "kind": "profile",
            "summary": {"parameter": "m.a", "mle": 1.0, "ci": [None, 1.2], "delta": 5.0},
            "table": {
                "m.a": [0.0, 1.0, 2.0],
                "loss": [11.0, 1.0, 21.0],
                "delta_loss": [10.0, 0.0, 20.0],
            },
            "charts": CHARTS[:1],
        }
    )
    assert view["lines"] == [
        "Best of the grid: m.a = 1.000. 99.8 % interval: below the grid to 1.200 "
        "(where the curve stays under the threshold)."
    ]
    assert view["tables"] == [
        {
            "title": "Profile",
            "columns": ["m.a", "loss", "rise from the best"],
            "rows": [["0", "11.00", "10.00"], ["1.000", "1.000", "0"], ["2.000", "21.00", "20.00"]],
        }
    ]
    assert view["charts"] == CHARTS[:1]


def test_a_profile_of_a_parameter_without_a_table_has_no_chart():
    view = analysis_view({"kind": "profile", "summary": {"parameter": "m.a", "mle": None}})
    assert view["charts"] == [] and view["tables"] == []
    assert view["lines"][0].startswith(f"Best of the grid: m.a = {NO_VALUE}.")
