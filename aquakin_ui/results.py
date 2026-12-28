"""What the results view shows: tables of a steady state and of an analysis.

**Pure** (no aquakin, no trame). The worker reads a study's results:
``study_results`` gives everything but the series, with the results ``index``
saying what each table holds. This module turns them into rows of text the
page displays as they are. The charts come drawn: the worker's ``study_charts``
gives each as SVG, which the page shows as it is.
"""

from __future__ import annotations

import math
import re

__all__ = [
    "NO_VALUE",
    "analysis_view",
    "channels_of",
    "fmt",
    "series_streams",
    "steady_table",
    "warning_heading",
    "warning_lines",
]

#: What a missing (or not finite) value reads as: an en dash.
NO_VALUE = "\u2013"

#: What a run from before its warnings were kept says of them.
NOT_RECORDED = "Warnings were not recorded for this run; run the study again to see them."


def warning_lines(warnings: list[dict] | None) -> list[str]:
    """What a run warned about, a line each.

    Parameters
    ----------
    warnings : list of dict or None
        The worker's ``"warnings"`` of a study: each a ``"message"`` (or, past
        the messages kept of one kind, how many more were ``"left_out"``) and,
        in a scenarios study, the ``"scenarios"`` that raised it. ``None``: not
        recorded, which gives no line.

    Returns
    -------
    list of str
    """
    lines = []
    for warning in warnings or []:
        left_out = warning.get("left_out")
        line = f"{left_out} more warnings like these" if left_out else warning["message"]
        names = warning.get("scenarios")
        if names:
            which = "scenario" if len(names) == 1 else "scenarios"
            line = f"In {which} {', '.join(names)}: {line}"
        lines.append(line)
    return lines


def warning_heading(warnings: list[dict] | None) -> str:
    """How many different warnings a run raised, those left out included
    (``""`` for none, or not recorded)."""
    n = sum(w.get("left_out", 1) for w in warnings or [])
    return "" if n == 0 else "1 warning" if n == 1 else f"{n} warnings"


#: The ``passed`` cell of a limit on a stream that never flowed, as
#: ``compliance.csv`` writes it (``aquakin.study.common.NO_DISCHARGE``).
NO_DISCHARGE = "no discharge"


def fmt(value) -> str:
    """A value as the tables show it: four significant figures, thousands
    grouped, never an exponent between 0.001 and a billion (as the worker's
    charts write their tooltips)."""
    if value is None:
        return NO_VALUE
    value = float(value)
    if value == 0:
        return "0"
    size = abs(value)
    if size >= 1e9 or size < 1e-3:
        return f"{value:.3e}"
    if size >= 1000:
        return f"{value:,.0f}"
    decimals = max(0, 3 - math.floor(math.log10(size)))
    return f"{value:.{decimals}f}"


#: Below this a stream's flow or concentration is shown as about zero: in the
#: mass units a stream carries (g/m³, m³/d, counts per volume) it is far below
#: what can be measured, and a solver leaves such remainders of a washed-out
#: population (``7.149e-14``) where a reader looks for a value. A molar
#: concentration has its own threshold (:func:`negligible`).
NEGLIGIBLE = 1e-9

#: :data:`NEGLIGIBLE` g/m³ of a species of about 100 g/mol, in mol/m³: the
#: threshold of a molar concentration, before its unit's scale.
_NEGLIGIBLE_MOLAR = NEGLIGIBLE / 100.0

#: A molar concentration's unit: an amount of mol (with its prefix) per volume.
_MOLAR = re.compile(r"^([kmuµn]?)mol(?:_\w+)?/(m3|m³|L|l)$")
_AMOUNT = {"k": 1e3, "": 1.0, "m": 1e-3, "u": 1e-6, "µ": 1e-6, "n": 1e-9}
_VOLUME = {"m3": 1.0, "m³": 1.0, "L": 1e-3, "l": 1e-3}


def negligible(unit: str = "") -> float:
    """The size below which a value in ``unit`` is shown as about zero.

    :data:`NEGLIGIBLE` for a mass unit or an unknown one; for a molar
    concentration (``mol/L``, ``kmol/m3``, ``mmol/L``, ...) the same amount of
    a species of about 100 g/mol, so 1e-14 mol/L: a radical at 2e-13 mol/L or
    bromate at 5e-10 mol/L is a value, not a solver's remainder.
    """
    match = _MOLAR.match(unit.strip())
    if match is None:
        return NEGLIGIBLE
    amount, volume = match.groups()
    return _NEGLIGIBLE_MOLAR * _VOLUME[volume] / _AMOUNT[amount]


def amount(value, unit: str = "") -> str:
    """A stream's value as the tables show it: :func:`fmt`, except that a
    non-zero value smaller than :func:`negligible` of its ``unit`` either side
    of zero is ``"≈ 0"`` (not ``"0"``, which would claim an exact zero)."""
    if value is not None and 0 < abs(float(value)) < negligible(unit):
        return "≈ 0"
    return fmt(value)


def _unit(units: dict, stream: str, channel: str) -> str:
    return (units.get(stream) or {}).get(channel, "")


def _steady_row(channel: str, values: dict, units: dict, streams: list[str]) -> dict:
    """One channel's row of :func:`steady_table`.

    The row's unit is the one unit the streams holding the channel give it (a
    stream that names none takes it). When they give different units (an
    effluent's TSS in g/m³ and a digester's in kg/m³), the row names none and
    each value carries its own stream's unit, so no value is read in another's.
    """
    held = [s for s in streams if values[s].get(channel) is not None]
    named = list(dict.fromkeys(u for s in held or streams if (u := _unit(units, s, channel))))
    if len(named) <= 1:
        unit = named[0] if named else ""
        texts = [amount(values[s].get(channel), unit) for s in streams]
        return {"channel": channel, "unit": unit, "values": texts}
    texts = []
    for s in streams:
        own = _unit(units, s, channel)
        text = amount(values[s].get(channel), own)
        texts.append(f"{text} {own}" if own and s in held else text)
    return {"channel": channel, "unit": "", "values": texts}


def steady_table(values: dict, units: dict) -> dict:
    """``{stream: {channel: value}}`` as a table: a column per stream, a row per
    channel (in the order they first appear), each with its unit, or, where the
    streams give the channel different units, each value with its own.

    Returns
    -------
    dict
        ``{"columns": [stream, ...], "rows": [{"channel", "unit", "values": [text]}]}``.
    """
    streams = list(values)
    channels: list[str] = []
    for stream in streams:
        channels += [c for c in values[stream] if c not in channels]
    return {"columns": streams, "rows": [_steady_row(c, values, units, streams) for c in channels]}


#: A simulation's tables in time, in the order their channels are offered:
#: the measurements first, then each stream's flow, species and temperature.
SERIES_TABLES = ("measured", "streams")


def _groups(index: dict, table: str) -> dict:
    return (index.get("tables", {}).get(table) or {}).get("groups") or {}


def series_streams(index: dict) -> list[str]:
    """The streams a run in time recorded, in the order of :data:`SERIES_TABLES`."""
    out: list[str] = []
    for table in SERIES_TABLES:
        out += [s for s in _groups(index, table) if s not in out]
    return out


def channels_of(index: dict, stream: str, tables=SERIES_TABLES) -> list[str]:
    """The channels a run in time recorded for ``stream``: its measurements
    first, then its flow, species and temperature (those of ``tables`` only,
    when given)."""
    out: list[str] = []
    for table in tables:
        out += [c for c in _groups(index, table).get(stream, []) if c not in out]
    return out


def _table(title: str, columns: list[str], rows: list[list]) -> dict:
    return {"title": title, "columns": columns, "rows": rows}


def _fisher_view(results: dict, summary: dict, lines: list, tables: list) -> None:
    """A Fisher study: the parameters' values and standard deviations, the design
    criteria and the information matrix."""
    values = summary.get("values") or {}
    std = summary.get("std")
    tables.append(
        _table(
            "Parameters",
            ["parameter", "value", "standard deviation"],
            [[n, fmt(v), fmt((std or {}).get(n))] for n, v in values.items()],
        )
    )
    if std is None:
        lines.append(
            "The information matrix is singular: these measurements cannot tell the "
            "free parameters apart."
        )
    criteria = summary.get("criteria") or {}
    tables.append(
        _table(
            "Design criteria",
            ["criterion", "value"],
            [[c, fmt(v)] for c, v in criteria.items()],
        )
    )
    matrix = results.get("matrix")
    if matrix:
        tables.append(
            _table(
                "Information matrix (log-parameters where transformed)",
                ["", *matrix["names"]],
                [
                    [n, *(fmt(v) for v in row)]
                    for n, row in zip(matrix["names"], matrix["rows"], strict=True)
                ],
            )
        )


def _rank_view(results: dict, summary: dict, lines: list, tables: list) -> None:
    """A rank study: the sensor sets, best first."""
    table = results.get("table") or {}
    criterion = results.get("criterion", "D")
    n = len(table.get("candidate") or [])
    rows = [
        [
            str(i + 1),
            table["candidate"][i],
            fmt((table.get(criterion) or [None] * n)[i]),
            fmt((table.get("improvement") or [None] * n)[i]),
        ]
        for i in range(n)
    ]
    tables.append(
        _table("Sensor sets, best first", ["rank", "sensor set", criterion, "improvement"], rows)
    )
    lines.append(
        "Improvement is over the sensors already in place (the base); it is empty "
        "when there is no base."
    )


def _between(bounds) -> str:
    """An interval as ``low to high``."""
    low, high = bounds or (None, None)
    return NO_VALUE if low is None or high is None else f"{fmt(low)} to {fmt(high)}"


def _calibrate_view(results: dict, summary: dict, lines: list, tables: list) -> None:
    """A calibration: the fitted parameters, how the fit ended and any estimated
    measurement error (its charts of fit and data come drawn)."""
    fitted = summary.get("fitted") or {}
    std = summary.get("std") or {}
    status = summary.get("std_status") or {}
    interval = summary.get("interval_95") or {}  # none in an older or uncorrected fit
    if fitted:
        tables.append(
            _table(
                "Fitted parameters",
                [
                    "parameter",
                    "value",
                    "standard deviation",
                    *(["95 % interval"] if interval else []),
                ],
                [
                    [n, fmt(v), status.get(n) or fmt(std.get(n))]
                    + ([NO_VALUE if n in status else _between(interval.get(n))] if interval else [])
                    for n, v in fitted.items()
                ],
            )
        )
    if summary:
        state = "converged" if summary.get("converged") else "did not converge"
        lines.append(
            f"The fit {state} after {summary.get('iterations')} iterations "
            f"({summary.get('message')})."
        )
    estimate = summary.get("sigma_estimate")
    if estimate:
        tables.append(
            _table(
                "Estimated measurement error",
                ["channel", "standard deviation"],
                [[n, fmt(v)] for n, v in estimate.items()],
            )
        )


def _profile_view(results: dict, summary: dict, lines: list, tables: list) -> None:
    """A profile: the best value and interval, and its table (its chart comes drawn)."""
    table = results.get("table") or {}
    parameter = summary.get("parameter")
    low, high = (summary.get("ci") or [None, None])[:2]
    bounds = (
        "below the grid" if low is None else fmt(low),
        "above the grid" if high is None else fmt(high),
    )
    level = summary.get("level")
    if level is None:  # an older result, which kept its threshold alone
        level = math.erf(math.sqrt(max(summary.get("delta", 1.92), 0.0)))
    lines.append(
        f"Best of the grid: {parameter} = {fmt(summary.get('mle'))}. {100 * level:.3g} % interval: "
        f"{bounds[0]} to {bounds[1]} (where the curve stays under the threshold)."
    )
    if isinstance(parameter, str) and parameter in table:
        loss, delta = table.get("loss"), table.get("delta_loss")
        # A table without its loss columns gives an empty table, not an error.
        rows = (
            [
                [fmt(x), fmt(v), fmt(d)]
                for x, v, d in zip(table[parameter], loss, delta, strict=True)
            ]
            if loss and delta
            else []
        )
        tables.append(_table("Profile", [parameter, "loss", "rise from the best"], rows))


#: The diagnostics a posterior's draws should meet before they are used: R-hat
#: below this (the chains agree), and at least this many effective draws.
R_HAT_LIMIT, ESS_FLOOR = 1.01, 100


def _posterior_view(results: dict, summary: dict, lines: list, tables: list) -> None:
    """A posterior: each parameter's summary and diagnostics, and a warning for
    any that fail them (its histograms come drawn)."""
    parameters = summary.get("parameters") or {}
    lines.append(
        f"{summary.get('n_chains')} chains of {summary.get('n_draws')} draws each, sampling "
        f"the fit of {summary.get('fit')} (prior flat in the {summary.get('prior_space')} "
        f"coordinates). Acceptance rate per chain: "
        + ", ".join(fmt(a) for a in summary.get("acceptance_rate") or [])
        + "."
    )
    unmixed = [n for n, p in parameters.items() if (p.get("r_hat") or 0) > R_HAT_LIMIT]
    few = [n for n, p in parameters.items() if (p.get("ess_bulk") or 0) < ESS_FLOOR]
    problems = []
    if unmixed:
        problems.append(f"R-hat above {R_HAT_LIMIT} for {', '.join(unmixed)}")
    if few:
        problems.append(f"fewer than {ESS_FLOOR} effective draws for {', '.join(few)}")
    if problems:
        lines.append(
            "Not enough to rely on yet: " + "; ".join(problems) + ". Run it again with more draws."
        )
    tables.append(
        _table(
            "Parameters",
            ["parameter", "optimum", "mean", "std", "5 %", "median", "95 %", "R-hat", "ESS"],
            [
                [
                    n,
                    *(
                        fmt(p.get(k))
                        for k in (
                            "optimum",
                            "mean",
                            "std",
                            "q05",
                            "q50",
                            "q95",
                            "r_hat",
                            "ess_bulk",
                        )
                    ),
                ]
                for n, p in parameters.items()
            ],
        )
    )


#: The kind of study shown by the editor's own tables and charts (a steady state
#: or a run in time), not by :func:`analysis_view`.
SIMULATE = "simulate"


def _design_view(results: dict, summary: dict, lines: list, tables: list) -> None:
    """A design: the criterion before and after, the optimized experiments, and
    each parameter's standard deviation at the start and at the optimum."""
    scored = ", ".join(summary.get("subset") or []) or "every free parameter"
    state = "converged" if summary.get("converged") else "did not converge"
    lines.append(
        f"{summary.get('criterion')} criterion, scoring {scored}: {fmt(summary.get('start'))} "
        f"at the start, {fmt(summary.get('optimum'))} at the optimum. The optimizer "
        f"{state} after {summary.get('iterations')} iterations ({summary.get('message')})."
    )
    tables.append(
        _table(
            "Optimized experiments",
            ["experiment", "initial concentrations", "sampling times"],
            [
                [
                    str(i + 1),
                    ", ".join(f"{s} {fmt(v)}" for s, v in (e.get("initial") or {}).items()),
                    ", ".join(fmt(t) for t in e.get("t_obs") or []),
                ]
                for i, e in enumerate(summary.get("experiments") or [])
            ],
        )
    )
    std = summary.get("std") or {}
    tables.append(
        _table(
            "Standard deviations",
            ["parameter", "at the start", "at the optimum"],
            [[n, fmt(s.get("start")), fmt(s.get("optimum"))] for n, s in std.items()],
        )
    )
    lines.append(
        "The experiments are written in design.yaml as an experiments: list, to paste into "
        "a fisher or calibrate study."
    )


#: The sections of an evaluation shown as tables of figures, with their titles.
_FIGURE_SECTIONS = (
    ("energy", "Energy"),
    ("oxygen", "Oxygen"),
    ("sludge", "Sludge"),
    ("digester", "Digester"),
    ("dosing", "Dosing"),
    ("indices", "Benchmark indices"),
    ("cost", "Operating cost"),
    ("carbon", "Carbon footprint"),
)


def _prices_used(prices: dict, lines: list, tables: list) -> None:
    """The prices an operating cost was computed with, each marked given or default;
    nothing for results saved before they were recorded."""
    if not prices:
        return
    rows = [
        [name, fmt(p.get("value")), p.get("unit") or "", "default" if p.get("default") else "given"]
        for name, p in prices.items()
    ]
    tables.append(_table("Prices used", ["price", "value", "unit", "source"], rows))
    if any(p.get("default") for p in prices.values()):
        lines.append(
            "A price marked default was not given: it is a representative figure in USD, "
            "whatever the currency named."
        )


def _evaluate_view(results: dict, summary: dict, lines: list, tables: list) -> None:
    """An evaluation: the window, whether every limit was met, the effluent,
    each limit, and every other figure with its unit; then what was left out."""
    ev = results.get("evaluation") or {}
    start, end = (ev.get("window") or [None, None])[:2]
    unit = ev.get("time_unit") or ""
    lines.append(f"Evaluated from {fmt(start)} to {fmt(end)} {unit}".rstrip() + ".")
    limits = results.get("table") or {}
    passed = limits.get("passed") or []
    if passed:
        failed = passed.count("false")
        dry = passed.count(NO_DISCHARGE)
        judged = len(passed) - dry
        if judged:
            lines.append(
                ("Every limit was met." if not dry else f"Every limit judged ({judged}) was met.")
                if not failed
                else f"{failed} of {judged} limits judged were not met."
            )
        if dry:
            lines.append(
                f"{dry} of {len(passed)} limits are on a stream that discharged nothing "
                "in the window: neither met nor exceeded."
            )
    effluent = ev.get("effluent") or {}
    if effluent:
        tables.append(
            _table(
                "Effluent",
                ["channel", "mean", "unit", "load", "load unit"],
                [
                    [
                        c,
                        fmt(v.get("mean")),
                        v.get("unit") or "",
                        fmt(v.get("load")),
                        v.get("load_unit") or "",
                    ]
                    for c, v in effluent.items()
                ],
            )
        )
    if passed:
        columns = ["stream", "channel", "basis", "max", "value", "unit", "passed", "margin"]
        tables.append(
            _table(
                "Limits",
                ["stream", "channel", "statistic", "limit", "value", "unit", "met", "margin"],
                [
                    [v if isinstance(v, str) else fmt(v) for v in (limits[c][i] for c in columns)]
                    for i in range(len(passed))
                ],
            )
        )
    units = ev.get("units") or {}
    for section, title in _FIGURE_SECTIONS:
        figures = ev.get(section) or {}
        shown = units.get(section) or {}
        rows = [[k, fmt(figures[k]), u] for k, u in shown.items() if k in figures]
        if rows:
            tables.append(_table(title, ["figure", "value", "unit"], rows))
    if reason := (ev.get("carbon") or {}).get("n2o_reason"):
        lines.append(f"Direct N2O not counted: {reason}.")
    lines.extend(f"Left out: {note}" for note in ev.get("notes") or [])
    _prices_used((ev.get("cost") or {}).get("prices") or {}, lines, tables)


def _scenarios_view(results: dict, summary: dict, lines: list, tables: list) -> None:
    """Scenarios: each run's parameter values and whether it ran, with the
    error of one that did not; then the comparison, a row per figure and a
    column per scenario."""
    record = results.get("scenarios") or {}
    ran = sum(1 for r in record.values() if r.get("outcome") == "finished")
    what = "the steady state" if results.get("steady") else "a run in time"
    lines.append(f"{ran} of {len(record)} scenarios ran, each {what}.")
    comparison = results.get("comparison") or {}
    verdicts = [row.get("compliant") for row in comparison.values()]
    if any(v is not None for v in verdicts):
        lines.append(f"{verdicts.count('true')} of {ran} met every limit.")
        dry = verdicts.count(NO_DISCHARGE)
        if dry:
            lines.append(
                f"{dry} of {ran} discharged nothing on the streams their limits are on: "
                "neither met nor exceeded."
            )
    tables.append(
        _table(
            "Scenarios",
            ["scenario", "parameters", "outcome"],
            [
                [
                    name,
                    ", ".join(
                        [f"{k} = {fmt(v)}" for k, v in (r.get("parameters") or {}).items()]
                        + [f"{k} from {v}" for k, v in (r.get("influents") or {}).items()]
                    )
                    or "the study's own",
                    "ran" if r.get("outcome") == "finished" else f"failed: {r.get('error')}",
                ]
                for name, r in record.items()
            ],
        )
    )
    if comparison:
        tables.append(_comparison_table(comparison, results.get("units") or {}))
    _prices_used(results.get("prices") or {}, lines, tables)


def unmet_limits(results: dict) -> str:
    """Names the scenarios that failed a limit, whose columns a wide table may
    hold out of sight.

    Parameters
    ----------
    results : dict
        As :func:`analysis_view` takes them.

    Returns
    -------
    str
        A sentence; empty when no scenario failed one, or for another kind.
    """
    comparison = results.get("comparison") or {}
    failed = [name for name, row in comparison.items() if row.get("compliant") == "false"]
    return f"A limit was not met by: {', '.join(failed)}." if failed else ""


def _comparison_table(comparison: dict, units: dict) -> dict:
    """``{scenario: {column: value}}`` turned on its side: a row per parameter
    and figure, with its unit, and a column per scenario (a run that did not
    finish has no figures)."""
    names = list(comparison)
    columns = list(dict.fromkeys(c for row in comparison.values() for c in row))

    def cell(value):
        return value if isinstance(value, str) else fmt(value)

    return _table(
        "Comparison",
        ["figure", "unit", *names],
        [[c, units.get(c, ""), *(cell(comparison[n].get(c)) for n in names)] for c in columns],
    )


#: Each other kind's view; ``tests/ui/test_protocol.py`` pins that these and
#: :data:`SIMULATE` are exactly aquakin's study kinds.
ANALYSIS_VIEWS = {
    "fisher": _fisher_view,
    "rank": _rank_view,
    "calibrate": _calibrate_view,
    "profile": _profile_view,
    "posterior": _posterior_view,
    "design": _design_view,
    "evaluate": _evaluate_view,
    "scenarios": _scenarios_view,
}


def analysis_view(results: dict) -> dict:
    """What an analysis study found, ready to show.

    Parameters
    ----------
    results : dict
        The worker's ``study_results`` reply, with ``"charts"``: its
        ``study_charts`` reply, the charts drawn as SVG.

    Returns
    -------
    dict
        ``{"lines": [text], "tables": [{"title", "columns", "rows"}],
        "charts": [{"channel", "svg"}]}``; every number as text, the charts as
        the worker drew them.

    Raises
    ------
    ValueError
        If the kind has no view here (rather than drawing it as another kind).
    """
    kind = results["kind"]
    view = ANALYSIS_VIEWS.get(kind)
    if view is None:
        raise ValueError(f"no view for a {kind!r} study")
    lines: list[str] = []
    tables: list[dict] = []
    view(results, results.get("summary") or {}, lines, tables)
    return {"lines": lines, "tables": tables, "charts": results.get("charts") or []}
