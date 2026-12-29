"""The results view's tables (``aquakin_ui.results``), from results shaped as
the worker's ``study_results`` gives them; its charts come drawn by the worker
(``study_charts``, tested with the drawing in ``tests/unit/test_charts.py`` and
``tests/integration/test_plant_charts.py``)."""

import pytest

from aquakin_ui.results import (
    NO_VALUE,
    channels_of,
    fmt,
    series_streams,
    steady_table,
)


def test_values_read_at_four_significant_figures():
    assert [fmt(v) for v in (None, 0, 18061.2, 385.0, 2.5217, 0.12281, -47.86)] == [
        NO_VALUE,
        "0",
        "18,061",
        "385.0",
        "2.522",
        "0.1228",
        "-47.86",
    ]
    assert fmt(2.5e-5) == "2.500e-05" and fmt(3e12) == "3.000e+12"


def test_a_steady_state_is_a_table_of_channels_by_stream():
    values = {"effluent": {"Q": 18061.0, "TN": 14.13}, "wastage": {"Q": 385.0, "TSS": 5371.0}}
    units = {"effluent": {"Q": "m³/d", "TN": "g_N/m³"}, "wastage": {"TSS": "g/m³"}}
    assert steady_table(values, units) == {
        "columns": ["effluent", "wastage"],
        "rows": [
            {"channel": "Q", "unit": "m³/d", "values": ["18,061", "385.0"]},
            {"channel": "TN", "unit": "g_N/m³", "values": ["14.13", NO_VALUE]},
            {"channel": "TSS", "unit": "g/m³", "values": [NO_VALUE, "5,371"]},
        ],
    }


def test_a_channel_in_different_units_names_each_values_unit():
    """An ASM1 effluent's TSS in g/m³ and an ADM1 digester's in kg/m³ (#1588):
    the row names no unit and each value carries its stream's, so the
    digester's 15.33 kg/m³ is not read as 15.33 g/m³. A value about zero is
    judged in its own unit, and a stream without the channel stays a dash."""
    values = {
        "effluent": {"TSS": 656.2, "SALK": 3e-12},
        "digester": {"TSS": 15.33, "SALK": 3e-12},
        "gas": {"Q": 2.0},
    }
    units = {
        "effluent": {"TSS": "g/m³", "SALK": "g/m³"},
        "digester": {"TSS": "kg/m³", "SALK": "mol/L"},
        "gas": {"TSS": "m³/d"},
    }
    rows = steady_table(values, units)["rows"]
    assert rows[0] == {
        "channel": "TSS",
        "unit": "",
        "values": ["656.2 g/m³", "15.33 kg/m³", NO_VALUE],
    }
    assert rows[1]["values"] == ["≈ 0 g/m³", "3.000e-12 mol/L", NO_VALUE]


def test_a_channel_no_stream_holds_keeps_its_unit():
    rows = steady_table({"a": {"TN": None}}, {"a": {"TN": "g_N/m³"}})["rows"]
    assert rows == [{"channel": "TN", "unit": "g_N/m³", "values": [NO_VALUE]}]


def test_a_negligible_stream_value_reads_as_about_zero():
    """A washed-out population's remainder (``7.149e-14``) is about zero, on
    either side of it; a small value that can be measured (bromate at
    0.42 mg/m³) keeps its digits, and an exact zero stays ``0``."""
    values = {"effluent": {"NOx": 7.149e-14, "XBA": -3e-15, "BrO3": 4.2e-4, "SO": 0.0}}
    rows = steady_table(values, {})["rows"]
    assert [r["values"] for r in rows] == [["≈ 0"], ["≈ 0"], ["4.200e-04"], ["0"]]
    assert fmt(7.149e-14) == "7.149e-14"  # a parameter or a statistic keeps its value


def test_a_molar_concentration_has_its_own_threshold_of_about_zero():
    """In mol/L, bromate at 5e-10 and the hydroxyl radical at 2e-13 are values,
    shown with their digits (#1485); the threshold is 1e-9 g/m³ of a species of
    about 100 g/mol, so 1e-14 mol/L, scaled by the unit's prefix and volume."""
    from aquakin_ui.results import negligible  # new here: the module imports on the old code

    values = {"effluent": {"BrO3": 5e-10, "OH": 2e-13, "HOBr": 3e-15, "SALK": 2e-12}}
    units = {"effluent": {"BrO3": "mol/L", "OH": "mol/L", "HOBr": "mol/L", "SALK": "mmol/L"}}
    rows = steady_table(values, units)["rows"]
    assert [r["values"] for r in rows] == [["5.000e-10"], ["2.000e-13"], ["≈ 0"], ["≈ 0"]]
    assert negligible("mol/L") == pytest.approx(1e-14, rel=1e-12)
    assert negligible("kmol/m3") == negligible("mol/L")
    assert negligible("mol_HCO3/m3") == pytest.approx(1e-11, rel=1e-12)
    assert negligible("mmol/L") == pytest.approx(1e-11, rel=1e-12)
    assert negligible("g/m³") == negligible("") == 1e-9

#: A run in time's results index, as ``study_results`` gives it.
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

def test_a_run_in_time_offers_its_streams_and_channels():
    """Its streams, and each stream's measurements before its flow and species."""
    assert series_streams(INDEX) == ["tank.out", "waste"]
    assert channels_of(INDEX, "tank.out") == ["TN", "Q", "SNH"]
    assert channels_of(INDEX, "tank.out", ("measured",)) == ["TN"]


def test_each_analysis_is_shown_as_tables_and_charts():
    from aquakin_ui.results import analysis_view

    fisher = analysis_view(
        {
            "kind": "fisher",
            "summary": {"values": {"m.a": 2.0}, "std": None, "criteria": {"D": None, "A": 1.5}},
            "matrix": {"names": ["m.a"], "rows": [[0.0]]},
        }
    )
    assert "singular" in fisher["lines"][0]
    assert fisher["tables"][0]["rows"] == [["m.a", "2.000", NO_VALUE]]
    assert fisher["tables"][2]["columns"] == ["", "m.a"]

    rank = analysis_view(
        {
            "kind": "rank",
            "criterion": "A",
            "table": {"candidate": ["b", "a"], "A": [0.5, 2.0], "improvement": [None, None]},
        }
    )
    assert rank["tables"][0]["rows"] == [
        ["1", "b", "0.5000", NO_VALUE],
        ["2", "a", "2.000", NO_VALUE],
    ]

    calibrate = analysis_view(
        {
            "kind": "calibrate",
            "summary": {
                "fitted": {"m.a": 1.004},
                "std": {"m.a": 0.0185},
                "converged": True,
                "iterations": 4,
                "message": "ok",
                "sigma_estimate": {"eff.SNH": 0.3},
            },
            "charts": [{"channel": "eff.SNH", "svg": "<svg/>"}],  # as the worker drew it
        }
    )
    assert calibrate["lines"] == ["The fit converged after 4 iterations (ok)."]
    assert calibrate["tables"][1]["title"] == "Estimated measurement error"
    assert calibrate["tables"][1]["rows"] == [["eff.SNH", "0.3000"]]
    assert calibrate["charts"] == [{"channel": "eff.SNH", "svg": "<svg/>"}]

    profile = analysis_view(
        {
            "kind": "profile",
            "summary": {"parameter": "m.a", "mle": 1.0, "ci": [0.9, None], "delta": 1.92},
            "table": {
                "m.a": [0.8, 1.0, 1.2],
                "loss": [3.0, 1.0, 1.5],
                "delta_loss": [2.0, 0.0, 0.5],
            },
        }
    )
    assert "0.9000 to above the grid" in profile["lines"][0]
    assert profile["charts"] == []  # none came with it
    assert profile["tables"][0]["rows"][1] == ["1.000", "1.000", "0"]
    # A table without its loss columns gives an empty profile table, not an error.
    bare = analysis_view(
        {"kind": "profile", "summary": {"parameter": "m.a"}, "table": {"m.a": [0.8, 1.0]}}
    )
    assert bare["tables"][0]["rows"] == []
    # A study that did not converge says so; one without a summary says nothing.
    assert (
        "did not converge"
        in analysis_view(
            {"kind": "calibrate", "summary": {"converged": False, "iterations": 9, "message": "x"}}
        )["lines"][0]
    )
    assert analysis_view({"kind": "calibrate"}) == {"lines": [], "tables": [], "charts": []}


def test_a_posterior_shows_its_parameters_diagnostics_and_histograms():
    from aquakin_ui.results import ESS_FLOOR, R_HAT_LIMIT, analysis_view

    parameter = {
        "optimum": 2.0,
        "mean": 2.01,
        "std": 0.05,
        "q05": 1.92,
        "q50": 2.01,
        "q95": 2.09,
        "r_hat": 1.002,
        "ess_bulk": 840.0,
    }
    summary = {
        "fit": "fit",
        "n_chains": 4,
        "n_draws": 1000,
        "prior_space": "transformed",
        "acceptance_rate": [0.3, 0.25],
        "parameters": {"m.a": parameter},
    }
    view = analysis_view(
        {
            "kind": "posterior",
            "summary": summary,
            "charts": [{"channel": "m.a", "svg": "<svg>Posterior of m.a</svg>"}],
        }
    )
    assert view["lines"] == [
        "4 chains of 1000 draws each, sampling the fit of fit (prior flat in the transformed "
        "coordinates). Acceptance rate per chain: 0.3000, 0.2500."
    ]
    assert view["tables"][0]["columns"][0] == "parameter"
    assert view["tables"][0]["rows"] == [
        ["m.a", "2.000", "2.010", "0.05000", "1.920", "2.010", "2.090", "1.002", "840.0"]
    ]
    (chart,) = view["charts"]  # as the worker drew it
    assert chart == {"channel": "m.a", "svg": "<svg>Posterior of m.a</svg>"}

    # Draws that fail the diagnostics are flagged, naming each parameter.
    poor = {**parameter, "r_hat": R_HAT_LIMIT + 0.05, "ess_bulk": ESS_FLOOR - 1}
    flagged = analysis_view(
        {"kind": "posterior", "summary": {**summary, "parameters": {"m.a": poor, "m.b": parameter}}}
    )
    assert flagged["lines"][1] == (
        "Not enough to rely on yet: R-hat above 1.01 for m.a; fewer than 100 effective draws "
        "for m.a. Run it again with more draws."
    )
    assert flagged["charts"] == []


def test_a_design_shows_its_criterion_experiments_and_standard_deviations():
    from aquakin_ui.results import NO_VALUE, analysis_view

    summary = {
        "criterion": "D",
        "subset": [],
        "start": 10.8,
        "optimum": 13.2,
        "converged": True,
        "message": "Optimization terminated successfully",
        "iterations": 8,
        "std": {"r.k": {"start": 0.0045, "optimum": 0.00136}, "r.k2": {"start": None, "optimum": 0.2}},
        "experiments": [{"initial": {"A": 2.0, "B": 0.5}, "t_obs": [0.1667, 1.0]}],
    }
    view = analysis_view({"kind": "design", "summary": summary})
    assert view["lines"][0] == (
        "D criterion, scoring every free parameter: 10.80 at the start, 13.20 at the optimum. "
        "The optimizer converged after 8 iterations (Optimization terminated successfully)."
    )
    experiments, std = view["tables"]
    assert experiments["rows"] == [["1", "A 2.000, B 0.5000", "0.1667, 1.000"]]
    assert std["rows"] == [["r.k", "0.004500", "0.001360"], ["r.k2", NO_VALUE, "0.2000"]]
    scored = analysis_view(
        {"kind": "design", "summary": {**summary, "subset": ["r.k"], "converged": False}}
    )
    assert scored["lines"][0].startswith("D criterion, scoring r.k: ")
    assert "did not converge" in scored["lines"][0]


def test_an_evaluation_shows_its_limits_effluent_and_figures_with_their_units():
    from aquakin_ui.results import analysis_view

    evaluation = {
        "window": [7.0, 14.0],
        "time_unit": "d",
        "effluent": {"TN": {"mean": 9.5, "unit": "g_N/m³", "load": 190.0, "load_unit": "kg_N/d"}},
        "energy": {"aeration": 533.3, "total": 600.0, "aerated_tanks": ["tank"]},
        "sludge": {},
        "cost": {"currency": "CAD", "total_per_day": 60.0},
        "units": {
            "energy": {"aeration": "kWh/d", "total": "kWh/d"},
            "cost": {"total_per_day": "CAD/d"},
        },
        "notes": ["effluent TP: the model 'asm1' does not give it"],
        "compliant": False,
    }
    table = {
        "stream": ["effluent", "effluent"],
        "channel": ["TN", "SNH"],
        "basis": ["mean", "time_above"],
        "max": [10.0, 4.0],
        "value": [9.5, 0.25],
        "unit": ["g_N/m³", "fraction"],
        "passed": ["true", "false"],
        "margin": [0.5, -0.25],
    }
    view = analysis_view({"kind": "evaluate", "evaluation": evaluation, "table": table})
    assert view["lines"] == [
        "Evaluated from 7.000 to 14.00 d.",
        "1 of 2 limits judged were not met.",
        "Left out: effluent TP: the model 'asm1' does not give it",
    ]
    effluent, limits, energy, cost = view["tables"]
    assert effluent["rows"] == [["TN", "9.500", "g_N/m³", "190.0", "kg_N/d"]]
    assert limits["rows"][1] == [
        "effluent", "SNH", "time_above", "4.000", "0.2500", "fraction", "false", "-0.2500"
    ]
    # Each figure with its unit; the tanks aerated are not a figure.
    assert energy["rows"] == [["aeration", "533.3", "kWh/d"], ["total", "600.0", "kWh/d"]]
    assert cost == {"title": "Operating cost", "columns": ["figure", "value", "unit"],
                    "rows": [["total_per_day", "60.00", "CAD/d"]]}
    met = analysis_view(
        {"kind": "evaluate", "evaluation": {**evaluation, "notes": []}, "table": {**table, "passed": ["true", "true"]}}
    )
    assert met["lines"][1] == "Every limit was met."
    bare = analysis_view({"kind": "evaluate", "evaluation": {"window": [0.0, 0.0]}})
    assert bare == {"lines": ["Evaluated from 0 to 0."], "tables": [], "charts": []}


def test_an_evaluation_says_why_the_n2o_is_not_counted():
    from aquakin_ui.results import analysis_view

    def lines(carbon):
        return analysis_view({"kind": "evaluate", "evaluation": {"carbon": carbon}})["lines"]

    told = "Direct N2O not counted: the model makes no N2O."
    assert told in lines({"direct_n2o": None, "n2o_reason": "the model makes no N2O"})
    counted = lines({"direct_n2o": 1.0, "n2o_reason": ""})
    assert not any("N2O" in line for line in counted)


def test_scenarios_show_each_runs_parameters_and_whether_it_ran():
    from aquakin_ui.results import analysis_view

    record = {
        "base": {"parameters": {}, "outcome": "finished"},
        "aerated": {"parameters": {"tank.kla": 240.0}, "outcome": "finished"},
        "starved": {
            "parameters": {"tank.kla": 1.0, "tank.V": 500.0},
            "outcome": "failed",
            "error": "the steady state did not converge",
        },
    }
    view = analysis_view({"kind": "scenarios", "steady": True, "scenarios": record})
    assert view["lines"] == ["2 of 3 scenarios ran, each the steady state."]
    (table,) = view["tables"]
    assert table["columns"] == ["scenario", "parameters", "outcome"]
    assert table["rows"] == [
        ["base", "the study's own", "ran"],
        ["aerated", "tank.kla = 240.0", "ran"],
        [
            "starved",
            "tank.kla = 1.000, tank.V = 500.0",
            "failed: the steady state did not converge",
        ],
    ]
    in_time = analysis_view({"kind": "scenarios", "steady": False, "scenarios": {}})
    assert in_time["lines"] == ["0 of 0 scenarios ran, each a run in time."]


def test_a_scenarios_own_influent_tables_are_shown_beside_its_parameters():
    from aquakin_ui.results import analysis_view

    record = {
        "storm": {"parameters": {"tank.kla": 240.0}, "influents": {"feed": "storm.csv"}, "outcome": "finished"},
        "wet": {"parameters": {}, "influents": {"feed": "wet.csv"}, "outcome": "finished"},
    }
    (table,) = analysis_view({"kind": "scenarios", "steady": True, "scenarios": record})["tables"]
    assert table["rows"] == [
        ["storm", "tank.kla = 240.0, feed from storm.csv", "ran"],
        ["wet", "feed from wet.csv", "ran"],
    ]


def test_the_scenarios_comparison_is_a_row_per_figure_and_counts_the_compliant_runs():
    """A column per scenario; a failed run's figures show as no value, a
    verdict as its text; the line counts the runs that met every limit."""
    from aquakin_ui.results import analysis_view

    record = {
        "base": {"parameters": {}, "outcome": "finished"},
        "aerated": {"parameters": {"tank.kla": 240.0}, "outcome": "finished"},
        "starved": {"parameters": {"tank.kla": 1.0}, "outcome": "failed", "error": "stopped"},
    }
    comparison = {
        "base": {"tank.kla": 120.0, "effluent.TN": 12.5, "limit_1.passed": "true", "compliant": "true"},
        "aerated": {"tank.kla": 240.0, "effluent.TN": 11.25, "limit_1.passed": "false", "compliant": "false"},
        "starved": {"tank.kla": 1.0, "effluent.TN": None, "limit_1.passed": None, "compliant": None},
    }
    view = analysis_view(
        {
            "kind": "scenarios",
            "steady": True,
            "scenarios": record,
            "comparison": comparison,
            "units": {"effluent.TN": "g_N/m³"},
        }
    )
    assert view["lines"] == ["2 of 3 scenarios ran, each the steady state.", "1 of 2 met every limit."]
    _, table = view["tables"]
    assert table["title"] == "Comparison"
    assert table["columns"] == ["figure", "unit", "base", "aerated", "starved"]
    assert table["rows"] == [
        ["tank.kla", "", "120.0", "240.0", "1.000"],
        ["effluent.TN", "g_N/m³", "12.50", "11.25", NO_VALUE],
        ["limit_1.passed", "", "true", "false", NO_VALUE],
        ["compliant", "", "true", "false", NO_VALUE],
    ]
    # Without limits there is no verdict to count.
    plain = {n: {"tank.kla": row["tank.kla"]} for n, row in comparison.items()}
    view = analysis_view(
        {"kind": "scenarios", "steady": True, "scenarios": record, "comparison": plain}
    )
    assert view["lines"] == ["2 of 3 scenarios ran, each the steady state."]


PRICES = {
    "energy_price": {"value": 0.12, "unit": "CAD/kWh", "default": False},
    "sludge_disposal_price": {"value": 0.35, "unit": "CAD/kg_TSS", "default": True},
}


@pytest.mark.parametrize(
    "results",
    [
        {"kind": "evaluate", "evaluation": {"window": [0.0, 0.0], "cost": {"prices": PRICES}}},
        {"kind": "scenarios", "prices": PRICES},
    ],
    ids=["evaluate", "scenarios"],
)
def test_the_prices_of_a_cost_are_shown_with_which_were_not_given(results):
    from aquakin.plant.cost import DEFAULT_PRICES_NOTE
    from aquakin_ui.results import analysis_view

    view = analysis_view(results)
    assert view["tables"][-1] == {
        "title": "Prices used",
        "columns": ["price", "value", "unit", "source"],
        "rows": [
            ["energy_price", "0.1200", "CAD/kWh", "given"],
            ["sludge_disposal_price", "0.3500", "CAD/kg_TSS", "default"],
        ],
    }
    # The editor cannot import aquakin, so it holds its own copy of the sentence.
    assert view["lines"][-1] == DEFAULT_PRICES_NOTE


def test_prices_that_were_all_given_need_no_note():
    from aquakin_ui.results import analysis_view

    given = {"energy_price": PRICES["energy_price"]}
    view = analysis_view(
        {"kind": "evaluate", "evaluation": {"window": [0.0, 0.0], "cost": {"prices": given}}}
    )
    assert view["tables"][-1]["title"] == "Prices used" and len(view["lines"]) == 1


def test_a_runs_warnings_read_as_lines_naming_their_scenarios():
    from aquakin_ui.results import warning_heading, warning_lines

    kept = [
        {"class": "A", "message": "the feed ends"},
        {"class": "B", "message": "no methane", "scenarios": ["dry"]},
        {"class": "B", "left_out": 37, "scenarios": ["wet", "storm"]},
    ]
    assert warning_lines(kept) == [
        "the feed ends",
        "In scenario dry: no methane",
        "In scenarios wet, storm: 37 more warnings like these",
    ]
    assert warning_heading(kept) == "39 warnings"
    assert warning_heading(kept[:1]) == "1 warning"
    for none in ([], None):
        assert warning_lines(none) == [] and warning_heading(none) == ""


def test_the_scenarios_that_failed_a_limit_are_named():
    """A failed run has no verdict; without limits there is none to name."""
    from aquakin_ui.results import unmet_limits

    verdicts = {"base": "true", "low": "false", "starved": None, "high": "false"}
    comparison = {name: {"compliant": v} for name, v in verdicts.items()}
    assert unmet_limits({"comparison": comparison}) == "A limit was not met by: low, high."
    assert unmet_limits({"comparison": {"base": {"tank.kla": 1.0}}}) == ""
    assert unmet_limits({}) == ""


def test_a_limit_on_a_stream_that_discharged_nothing_is_neither_met_nor_exceeded():
    """``compliance.csv`` writes ``no discharge`` for a limit on a stream that
    never flowed (#2083): the view counts only the limits judged, and says
    which were not, rather than calling every limit met."""
    from aquakin.study.common import NO_DISCHARGE as WRITTEN
    from aquakin_ui.results import NO_DISCHARGE, analysis_view

    assert NO_DISCHARGE == WRITTEN
    table = {
        "stream": ["effluent", "bypass"], "channel": ["TN", "TSS"], "basis": ["mean", "max"],
        "max": [10.0, 50.0], "value": [9.5, None], "unit": ["g_N/m³", "g/m³"],
        "passed": ["true", NO_DISCHARGE], "margin": [0.5, None],
    }  # fmt: skip
    evaluation = {"window": [0.0, 1.0], "time_unit": "d"}
    view = analysis_view({"kind": "evaluate", "evaluation": evaluation, "table": table})
    assert view["lines"][1:] == [
        "Every limit judged (1) was met.",
        "1 of 2 limits are on a stream that discharged nothing in the window: neither met nor exceeded.",
    ]
    (limits,) = view["tables"]
    assert limits["rows"][1][-2:] == [NO_DISCHARGE, NO_VALUE]
    dry = {**table, "passed": [NO_DISCHARGE, NO_DISCHARGE]}
    only = analysis_view({"kind": "evaluate", "evaluation": evaluation, "table": dry})
    assert only["lines"][1:] == [
        "2 of 2 limits are on a stream that discharged nothing in the window: neither met nor exceeded."
    ]


def test_a_scenario_whose_limits_were_all_dry_is_not_counted_as_met():
    """A scenario whose every limit is on a stream that discharged nothing
    writes ``compliant`` as ``no discharge`` (#2083): it met nothing, so the
    view says so apart from the runs that met every limit."""
    from aquakin_ui.results import NO_DISCHARGE, analysis_view

    record = {n: {"outcome": "finished", "parameters": {}} for n in ("base", "closed", "high")}
    comparison = {"base": {"compliant": "true"}, "closed": {"compliant": NO_DISCHARGE},
                  "high": {"compliant": "false"}}  # fmt: skip
    view = analysis_view({"kind": "scenarios", "steady": True, "scenarios": record, "comparison": comparison})
    assert view["lines"][1:3] == [
        "1 of 3 met every limit.",
        "1 of 3 discharged nothing on the streams their limits are on: neither met nor exceeded.",
    ]
