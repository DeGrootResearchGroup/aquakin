"""A permit limit checked on a series (``aquakin.plant.performance.check_limit``),
against values worked by hand; the trapezoid over the saved times is the
integral every time average in ``aquakin.plant.metrics`` uses."""

import numpy as np
import pytest

from aquakin.plant.performance import Limit, _load_unit, check_limit, limit_periods

DAYS = np.arange(0.0, 61.0)  # two 30-day periods, one sample a day
FLOW = 1000.0  # m³/d: a plant's flow, so the division guard EPS_Q is far below the tolerances


def test_a_monthly_mean_counts_the_worse_month():
    """``C = t`` on a constant flow: the first 30 days average 15, the next 45
    (a straight line, so the trapezoid is exact); the second month exceeds 40."""
    result = check_limit(DAYS, np.full(DAYS.shape, 100.0), DAYS, Limit("effluent", "TN", 40.0, period=30.0), "g_N/m³")
    assert result.value == pytest.approx(45.0, rel=1e-12)
    assert result.worst_start == 30.0 and result.periods == 2
    assert not result.passed and result.margin == pytest.approx(-5.0, rel=1e-12)
    assert result.unit == "g_N/m³"
    # Over 40 from t = 40 to 60: a third of the 60 days (the step at 40 is
    # split by the trapezoid between the samples at 40 and 41).
    assert result.time_over == pytest.approx(19.5 / 60.0, rel=1e-12)


def test_a_mean_is_weighted_by_flow():
    """``∫Q·C dt / ∫Q dt`` by the trapezoid: Q = 1, 2, 3 and C = 0, 1, 2 give
    (1 + 4) / (1.5 + 2.5) = 1.25, not the plain mean 1."""
    t = np.array([0.0, 1.0, 2.0])
    result = check_limit(t, t + 1.0, t, Limit("effluent", "TN", 2.0))
    assert result.value == pytest.approx(1.25, rel=1e-12)
    assert result.passed and result.periods == 1 and result.worst_start == 0.0


def test_a_part_period_at_the_end_is_left_out():
    """Over 70 days two whole months are counted; the high values after day 60
    fall in the part month and do not count."""
    t = np.arange(0.0, 71.0)
    c = np.where(t > 60.0, 1000.0, 5.0)
    result = check_limit(t, np.full(t.shape, FLOW), c, Limit("effluent", "TN", 10.0, period=30.0))
    assert result.value == pytest.approx(5.0, rel=1e-12) and result.passed
    assert result.periods == 2
    assert result.time_over > 0  # the part month is still over the limit


def test_a_window_shorter_than_one_period_is_taken_whole():
    t = np.arange(0.0, 11.0)
    result = check_limit(t, np.full(t.shape, FLOW), t, Limit("effluent", "TN", 10.0, period=30.0))
    assert result.value == pytest.approx(5.0, rel=1e-12) and result.periods == 0


def test_a_maximum_without_a_period_is_the_largest_value_and_its_time():
    c = np.array([1.0, 7.0, 3.0])
    result = check_limit(np.array([0.0, 1.0, 2.0]), np.full(3, FLOW), c, Limit("e", "SNH", 4.0, basis="max"))
    assert result.value == 7.0 and result.worst_start == 1.0 and not result.passed


def test_a_daily_maximum_is_the_largest_daily_mean():
    """Hourly samples of ``C = t`` over two days: the daily means are 0.5 and 1.5."""
    t = np.linspace(0.0, 2.0, 49)
    result = check_limit(t, np.full(t.shape, FLOW), t, Limit("e", "SNH", 2.0, basis="max", period=1.0))
    assert result.value == pytest.approx(1.5, rel=1e-12) and result.worst_start == 1.0
    assert result.periods == 2


def test_a_percentile_is_of_the_values_or_of_the_period_means():
    t = np.arange(1.0, 101.0)
    result = check_limit(t, np.full(t.shape, FLOW), t, Limit("e", "TSS", 90.0, basis="percentile", q=95))
    assert result.value == pytest.approx(np.percentile(t, 95), rel=1e-12)
    assert result.worst_start is None and not result.passed
    days = np.arange(0.0, 4.0, 0.5)  # periods [0,1], [1,2], [2,3] by their means
    monthly = check_limit(days, np.full(days.shape, FLOW), days, Limit("e", "TSS", 9.0, basis="percentile", q=50, period=1.0))
    assert monthly.value == pytest.approx(1.5, rel=1e-12)  # the median of 0.5, 1.5, 2.5


def test_a_percentile_weighs_each_sample_by_the_time_it_stands_for():
    """10 sampled 1001 times over the first day, then 1 once a day for nine
    days: 1 holds for nine of the ten days, so the median is 1, not the 10 of
    the most samples."""
    t = np.concatenate([np.linspace(0.0, 1.0, 1001), np.arange(2.0, 11.0)])
    c = np.where(t <= 1.0, 10.0, 1.0)
    median = check_limit(t, np.full(t.shape, FLOW), c, Limit("e", "TN", 5.0, basis="percentile", q=50))
    assert median.value == 1.0 and median.passed
    # Weights 1 for each daily sample (total 9), 0.001 for the dense day's
    # samples and 0.5005 for its last (at t = 1, the last 10 sorted): the 1s sit
    # at positions 0 to 8 of 10.5005 - 0.5005 = 10 and the first 10 at 9, so
    # the 85th percentile is halfway from 1 to 10.
    single = check_limit(t[:1], np.full(1, FLOW), c[:1], Limit("e", "TN", 5.0, basis="percentile", q=50))
    assert single.value == 10.0  # one sample is every percentile of itself
    q85 = check_limit(t, np.full(t.shape, FLOW), c, Limit("e", "TN", 5.0, basis="percentile", q=85))
    assert q85.value == pytest.approx(5.5, rel=1e-12)


def test_time_above_is_the_fraction_of_time_over_the_limit():
    """``C = t`` on 0..10 over 7.5: the indicator is 1 from the sample at 8, so
    the trapezoid gives (0.5 + 2) / 10 = 0.25, more than the 0.2 allowed."""
    t = np.arange(0.0, 11.0)
    result = check_limit(t, np.full(t.shape, FLOW), t, Limit("e", "TP", 7.5, basis="time_above", allowed=0.2))
    assert result.value == pytest.approx(0.25, rel=1e-12) and result.unit == "fraction"
    assert not result.passed and result.margin == pytest.approx(-0.05, rel=1e-12)
    assert result.worst_start is None


def test_a_load_is_the_mass_flow_in_the_unit_given():
    """1000 m³/d of 10 g/m³ is 10 kg/d with the gram-to-kilogram scale."""
    t = np.arange(0.0, 3.0)
    result = check_limit(
        t, np.full(3, 1000.0), np.full(3, 10.0), Limit("e", "TN", 12.0, basis="load"), "kg_N/d", load_scale=1e-3
    )
    assert result.value == pytest.approx(10.0, rel=1e-12) and result.unit == "kg_N/d"
    assert result.passed and result.time_over == 0.0


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"basis": "median"}, "basis must be one of"),
        ({"basis": "percentile"}, r"a percentile limit needs q in \(0, 100\]"),
        ({"basis": "percentile", "q": 120}, r"a percentile limit needs q in \(0, 100\]"),
        ({"q": 95}, "q is for a percentile limit, not a mean one"),
        ({"period": 0.0}, "period must be positive"),
        ({"basis": "time_above", "allowed": 1.0}, r"allowed must be in \[0, 1\)"),
        ({"allowed": 0.1}, "allowed is for a time_above limit, not a mean one"),
    ],
)
def test_a_limit_that_cannot_be_checked_is_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Limit("effluent", "TN", 10.0, **kwargs)


@pytest.mark.parametrize(
    ("unit", "expected"),
    [
        ("g_N/m³", (1e-3, "kg_N/d")),  # grams per m³ give kilograms a day
        ("kg_COD/m³", (1.0, "kg_COD/d")),  # ADM1's kilograms stay kilograms
        ("mg_COD/m³", (1.0, "mg_COD/d")),  # a unit per m³ keeps its own mass
        ("mg/L", (1e-3, "kg/d")),
        ("mg_COD/L", (1e-3, "kg_COD/d")),
        ("gCOD/L", (1.0, "kgCOD/d")),
        ("mol/m³", (1.0, "mol/d")),
        ("mol/L", (1000.0, "mol/d")),
        ("1/m³", (1.0, "1/d")),
        ("m³/d", (1.0, "")),  # not a concentration: no load
        ("K", (1.0, "")),
        ("", (1.0, "")),
    ],
)
def test_a_load_is_in_kilograms_where_the_concentration_is_in_grams(unit, expected):
    assert _load_unit(unit, "d") == expected


# --- a period is averaged whole, its edges included (#2000) -----------------

#: ``C = A + B t`` on a constant flow: linear between any saves, so the
#: trapezoid is exact wherever the saves fall, and a period's mean is the value
#: at its midpoint.
A, B = 3.0, 0.5


def _linear_mean(start, end):
    return A + B * (start + end) / 2.0


def _means(t, period, basis="mean", **kwargs):
    q = np.full(t.shape, FLOW)
    return limit_periods(t, q, A + B * t, Limit("effluent", "TN", 1e9, period=period, basis=basis), **kwargs)


def test_hourly_periods_keep_both_edge_saves_that_rounding_would_drop():
    """Hourly saves over 14 days (``linspace(0, 14, 337)``) with a one-hour
    period: each period's edges are saves only up to rounding, and 69 of the
    336 periods once kept one of the two, averaging a single sample. Every
    period now averages over the whole hour."""
    t = np.linspace(0.0, 14.0, 337)
    periods = _means(t, 1.0 / 24.0)
    starts = np.arange(336) / 24.0
    np.testing.assert_allclose(periods.means, _linear_mean(starts, starts + 1.0 / 24.0), rtol=1e-12)
    assert periods.bounds.shape == (336, 2)


def test_saves_off_the_edges_leave_no_time_out():
    """A save every 7 days and a 30-day period: days 28 to 30 belonged to
    neither period's saves. Each period's mean is now over its whole 30 days,
    the edges interpolated between the saves either side."""
    t = np.arange(0.0, 64.0, 7.0)  # 0, 7, ..., 63
    periods = _means(t, 30.0)
    np.testing.assert_allclose(periods.means, [_linear_mean(0, 30), _linear_mean(30, 60)], rtol=1e-12)
    np.testing.assert_array_equal(periods.bounds, [[0.0, 30.0], [30.0, 60.0]])


def test_a_save_just_inside_or_outside_an_edge_moves_the_mean_by_its_offset_only():
    """A save a hair off an edge is one more point of the same straight line:
    the mean stays the closed form, where a dropped save once changed it."""
    for nudge in (-1e-9, 0.0, 1e-9):
        t = np.array([0.0, 10.0 + nudge, 20.0, 30.0 + nudge, 40.0])
        periods = _means(t, 10.0)
        np.testing.assert_allclose(periods.means, _linear_mean(np.arange(4) * 10.0, np.arange(1, 5) * 10.0),
                                   rtol=1e-12)  # fmt: skip


def test_a_period_without_a_save_is_the_interpolated_mean():
    """Saves every 7 days and a one-day period: most periods hold no save. Each
    is the mean of the series interpolated between the saves either side,
    where it once stopped with an ``IndexError``."""
    t = np.arange(0.0, 15.0, 7.0)  # 0, 7, 14
    periods = _means(t, 1.0)
    starts = np.arange(14.0)
    np.testing.assert_allclose(periods.means, _linear_mean(starts, starts + 1.0), rtol=1e-12)


def test_a_load_period_is_averaged_whole_too():
    """A load limit averages the mass flow ``Q·C`` over each whole period, in
    the load's unit."""
    t = np.arange(0.0, 64.0, 7.0)
    periods = _means(t, 30.0, basis="load", load_scale=1e-3)
    expected = FLOW * np.array([_linear_mean(0, 30), _linear_mean(30, 60)]) * 1e-3
    np.testing.assert_allclose(periods.means, expected, rtol=1e-12)


def test_a_flow_weighted_period_mean_with_saves_off_the_edges():
    """A flow that doubles between days 10 and 20, and a concentration that
    falls from 4 to 1 there, averaged over 15-day periods whose edge at day 15
    has no save: worked by hand on ``Q`` and ``Q·C`` linear between the saves."""
    t = np.array([0.0, 10.0, 20.0, 40.0])
    q = np.array([1.0, 1.0, 2.0, 2.0])
    c = np.array([4.0, 4.0, 1.0, 1.0])
    result = check_limit(t, q, c, Limit("effluent", "TN", 10.0, period=15.0))
    # At day 15, Q = 1.5 and Q·C = 3. Over [0, 15]: ∫Q = 10 + 5 · (1 + 1.5) / 2
    # = 16.25 and ∫Q·C = 40 + 5 · (4 + 3) / 2 = 57.5. Over [15, 30]: ∫Q = 5 ·
    # 3.5 / 2 + 10 · 2 = 28.75 and ∫Q·C = 5 · 5 / 2 + 10 · 2 = 32.5.
    assert result.value == pytest.approx(57.5 / 16.25, rel=1e-12)
    assert result.worst_start == 0.0 and result.periods == 2
    means = limit_periods(t, q, c, Limit("effluent", "TN", 10.0, period=15.0)).means
    np.testing.assert_allclose(means, [57.5 / 16.25, 32.5 / 28.75], rtol=1e-12)


def test_the_worst_period_starts_at_its_edge_not_at_its_first_save():
    """With saves off the edges the worst period is reported from its start."""
    t = np.arange(0.0, 64.0, 7.0)
    result = check_limit(t, np.full(t.shape, FLOW), A + B * t, Limit("effluent", "TN", 1.0, period=30.0))
    assert result.worst_start == 30.0
    assert result.value == pytest.approx(_linear_mean(30, 60), rel=1e-12)


def test_the_periods_add_up_to_the_whole_window():
    """Each period is the trapezoid integral over that period alone, so over a
    span of whole periods their mean is the whole window's, saves anywhere."""
    t = np.sort(np.concatenate([[0.0, 60.0], np.random.default_rng(3).uniform(0.0, 60.0, 40)]))
    y = np.sin(t) + 2.0
    q = np.full(t.shape, FLOW)
    by_period = check_limit(t, q, y, Limit("effluent", "TN", 1e9, period=20.0, basis="load"), load_scale=1.0)
    means = limit_periods(t, q, y, Limit("effluent", "TN", 1e9, period=20.0, basis="load")).means
    whole = check_limit(t, q, y, Limit("effluent", "TN", 1e9, basis="load")).value
    assert by_period.periods == 3
    assert np.mean(means) == pytest.approx(whole, rel=1e-12)


# --- only what is discharged is judged (#2083) -------------------------------


def test_a_maximum_ignores_the_outlet_while_it_does_not_flow():
    """An SBR's outlet reads its mixed liquor (2211 g/m³) between decants and
    its clarified supernatant (0.1) while it decants: the largest TSS
    discharged is 0.1, not 2211."""
    t = np.linspace(0.0, 1.0, 25)
    decanting = (t >= 0.5) & (t <= 0.75)
    q = np.where(decanting, 500.0, 0.0)
    tss = np.where(decanting, 0.1, 2211.0)
    result = check_limit(t, q, tss, Limit("effluent", "TSS", 30.0, basis="max"))
    assert result.value == pytest.approx(0.1, rel=1e-12) and result.passed
    assert 0.5 <= result.worst_start <= 0.75


def test_a_percentile_of_period_means_leaves_out_the_periods_without_flow():
    """A bypass at 100 g/m³ that flows on 2 days in 10: the 70th percentile of
    its daily means is 100 over the days it flows, exceeded, where the eight
    dry days once counted as means of 0 and the limit read as met."""
    t = np.linspace(0.0, 10.0, 241)
    q = np.where((t > 3.0) & (t < 5.0), 2000.0, 0.0)
    result = check_limit(t, q, np.full(t.shape, 100.0),
                         Limit("bypass", "TSS", 50.0, basis="percentile", q=70.0, period=1.0))  # fmt: skip
    assert result.value == pytest.approx(100.0, rel=1e-12)
    assert not result.passed


def test_a_percentile_of_samples_weighs_only_the_discharge():
    """Without a period, a percentile is over the time the stream flows: half
    the discharge is at 2 and half at 8, so the median is between them, the
    100 read while dry left out."""
    t = np.linspace(0.0, 4.0, 401)
    q = np.where(t < 2.0, 100.0, 0.0)
    c = np.where(t < 1.0, 2.0, np.where(t < 2.0, 8.0, 100.0))
    result = check_limit(t, q, c, Limit("effluent", "TN", 50.0, basis="percentile", q=50.0))
    assert 2.0 <= result.value <= 8.0
    assert result.passed


def test_a_percentile_of_one_discharged_sample_is_that_sample():
    """A stream that flows at one saved time only: every percentile of its
    discharge is the value then."""
    t = np.linspace(0.0, 1.0, 11)
    q = np.where(np.isclose(t, 0.5), 10.0, 0.0)
    c = np.where(np.isclose(t, 0.5), 3.0, 99.0)
    result = check_limit(t, q, c, Limit("effluent", "TN", 5.0, basis="percentile", q=95.0))
    assert result.value == 3.0 and result.passed


def test_time_above_is_a_share_of_the_discharge_time():
    """Over 10 days a stream flows for the first 4, over its limit for the
    first 1 of those: a quarter of the discharge time, where it is over for
    the whole of the 6 dry days too."""
    t = np.linspace(0.0, 10.0, 1001)
    q = np.where(t <= 4.0, 100.0, 0.0)
    c = np.where((t <= 1.0) | (t > 4.0), 20.0, 5.0)
    result = check_limit(t, q, c, Limit("effluent", "TN", 10.0, basis="time_above", allowed=0.3))
    # The trapezoid splits the steps at 1 and 4 between their neighbouring
    # samples, 0.01 apart: a share of 1/4 to within that.
    assert result.value == pytest.approx(0.25, abs=0.01 / 4.0 + 1e-12)
    assert result.passed and result.time_over == result.value


def test_each_period_says_whether_the_stream_flows_in_it():
    """Two days of flow and two dry ones: the periods know which flowed, and a
    load limit's worst period is a flowing day's, 10,000 g/d."""
    t = np.linspace(0.0, 4.0, 97)
    q = np.where(t < 2.0, 1000.0, 0.0)
    c = np.full(t.shape, 10.0)
    daily = limit_periods(t, q, c, Limit("effluent", "TN", 1e9, basis="load", period=1.0))
    assert daily.flowing.tolist() == [True, True, False, False]
    load = check_limit(t, q, c, Limit("effluent", "TN", 1e9, basis="load", period=1.0))
    assert load.periods == 4 and load.value == pytest.approx(1e4, rel=1e-12)
    assert load.worst_start in (0.0, 1.0)


def test_a_stream_that_never_flows_is_neither_met_nor_exceeded():
    """With no discharge in the window there is nothing to judge (#2083): no
    value, no verdict, no margin, and it does not count against the plant's
    compliance, where it once read the dry outlet and reported exceeded."""
    from aquakin.plant.performance import PlantEvaluation

    t = np.linspace(0.0, 1.0, 11)
    dry = check_limit(t, np.zeros(t.shape), np.full(t.shape, 5.0), Limit("bypass", "TN", 1.0, basis="max"), "g/m³")
    assert (dry.value, dry.passed, dry.margin, dry.time_over) == (None, None, None, None)
    assert not dry.discharged and dry.unit == "g/m³"
    met = check_limit(t, np.full(t.shape, 10.0), np.full(t.shape, 0.5), Limit("effluent", "TN", 1.0, basis="max"))
    exceeded = check_limit(t, np.full(t.shape, 10.0), np.full(t.shape, 5.0), Limit("effluent", "TN", 1.0))
    assert met.discharged and met.passed and not exceeded.passed
    assert PlantEvaluation(roles={}, window=(0.0, 1.0), time_unit="d", compliance=[met, dry]).compliant
    assert not PlantEvaluation(roles={}, window=(0.0, 1.0), time_unit="d", compliance=[exceeded, dry]).compliant


def test_a_dry_limit_is_written_and_drawn_as_no_discharge():
    """The study writes the verdict ``no discharge`` (the editor reads it) and
    the compliance chart says so, with no value."""
    from aquakin.plant.charts import limit_chart
    from aquakin.plant.performance import PlantEvaluation
    from aquakin.study.common import NO_DISCHARGE
    from aquakin.study.evaluation import evaluation_figures

    t = np.linspace(0.0, 1.0, 11)
    limit = Limit("bypass", "TN", 1.0, basis="max")
    dry = check_limit(t, np.zeros(t.shape), np.full(t.shape, 5.0), limit, "g/m³")
    values, _ = evaluation_figures(PlantEvaluation(roles={}, window=(0.0, 1.0), time_unit="d", compliance=[dry]))
    assert values["limit_1.passed"] == NO_DISCHARGE and values["limit_1"] is None
    # Only dry limits: nothing was met, so a scenarios table does not count it as met.
    assert values["compliant"] == NO_DISCHARGE
    met = check_limit(t, np.full(t.shape, 10.0), np.full(t.shape, 0.5), Limit("effluent", "TN", 1.0, basis="max"))
    values, _ = evaluation_figures(PlantEvaluation(roles={}, window=(0.0, 1.0), time_unit="d", compliance=[met, dry]))
    assert values["compliant"] == "true"
    spec = limit_chart(t, np.zeros(t.shape), np.full(t.shape, 5.0), "g/m³", 1.0, limit, "d")
    assert spec.description.endswith("nothing discharged against 1, no discharge")
    # No limit line, so the chart's text counts no points over a limit nothing was judged by.
    assert spec.references == ()
    wet = limit_chart(t, np.full(t.shape, 10.0), np.full(t.shape, 5.0), "g/m³", 1.0, limit, "d")
    assert [r.value for r in wet.references] == [1.0]


@pytest.mark.parametrize(
    ("t", "expected"),
    [
        (np.linspace(0.0, 4.0, 5), 0),  # a save on every edge: two in each period
        (np.linspace(0.0, 4.0, 3), 4),  # one save every two periods: one in each
        (np.array([0.0, 0.5, 3.5, 4.0]), 2),  # none inside the middle two
        (np.linspace(0.0, 14.0, 337), 0),  # hourly, edges off by rounding (#2000)
    ],
)
def test_the_periods_that_hold_fewer_than_two_saves_are_counted(t, expected):
    """A period's mean is drawn between saves outside it when it holds fewer
    than two, its edges counted whatever their rounding (#2000)."""
    from aquakin.plant.performance import sparse_periods

    period = 1.0 / 24.0 if t.size == 337 else 1.0
    limit = Limit("effluent", "TN", 10.0, period=period)
    periods = limit_periods(t, np.ones_like(t), np.ones_like(t), limit)
    assert sparse_periods(t, periods) == expected


def test_a_load_is_per_day_on_any_clock():
    """The flow is per the plant's clock, so an hour of it is a 24th of the load."""
    assert _load_unit("g_N/m³", "h") == (pytest.approx(0.024), "kg_N/d")
    assert _load_unit("kg_COD/m³", "min") == (1440.0, "kg_COD/d")
