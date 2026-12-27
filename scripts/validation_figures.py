"""Draw the figures of the Verification and validation pages, ``docs/vv_<model>.md``.

Each figure plots a shipped model against the published data its validation
test checks, from the same digitized data and the same simulation set-up: the
module constants and plain functions of ``tests/validation/test_*.py``. Nothing
here holds a second copy of a data point.

One style throughout: measured data as black markers with their error bars,
the model as lines (the shipped defaults solid, a paper's own parameter set
dashed, a calibrated set dotted and labelled as a fit to the same data), and
the source under each figure.

The solves take minutes, so the figures are committed under
``docs/images/validation/`` rather than drawn by the docs build. Redraw them
after a change that moves a shipped model's numbers::

    python scripts/validation_figures.py                 # every figure
    python scripts/validation_figures.py --only uv_h2o2_oh_removal
    python scripts/validation_figures.py --out /tmp/figs --list

``tests/unit/test_validation_page.py`` checks that every figure the pages show
is committed and every validation module has a figure here or a reason for
none (``NO_FIGURE``); the ``slow`` ``tests/integration/test_validation_figures.py``
draws each into a temporary directory.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import _checkout
import matplotlib as mpl

import aquakin

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = _checkout.ROOT
OUT = ROOT / "docs" / "images" / "validation"

#: The line style of each parameter set, so a reader can tell them apart on
#: every figure.
SHIPPED = {"color": "#1f5f9e", "linestyle": "-", "linewidth": 1.8}
PAPER_SET = {"color": "#c25a1c", "linestyle": "--", "linewidth": 1.8}
CALIBRATED = {"color": "#2e8540", "linestyle": ":", "linewidth": 2.2}
MEASURED = {"color": "black", "linestyle": "none", "marker": "o", "markersize": 4.5, "capsize": 2.5}
#: A published model curve (the paper's own simulation), not a measurement.
PUBLISHED_MODEL = {"color": "#7a7a7a", "linestyle": "none", "marker": "s", "markersize": 5, "fillstyle": "none"}


#: Species names as a legend writes them.
ION = {"SNO2": "NO₂⁻", "SNO3": "NO₃⁻", "SNH4": "NH₄⁺", "SNH": "NH₄⁺", "SNO": "NO₃⁻", "SPO": "PO₄³⁻", "SPO4": "PO₄³⁻"}


@dataclass(frozen=True)
class Figure:
    """One figure of the pages: the validation modules whose cases it plots,
    the function that draws it and the source line printed under it."""

    modules: tuple[str, ...]
    draw: Callable[[], plt.Figure]
    source: str


#: Figure name (its file is ``<name>.png``) -> the figure.
FIGURES: dict[str, Figure] = {}

_BENCHMARK = "a benchmark reference implementation, not published measurements (stated on its model's page, without a figure)"
_PLANTWIDE = "a plant-wide example model against another model or a reference implementation, not measurements"
_ANALYTICAL = "an analytical solution, not published measurements (not a model's validation)"

#: Validation modules with no figure on the pages, and why.
NO_FIGURE = {
    "test_adm1_bsm2_steadystate": _BENCHMARK,
    "test_adm1_izzett_retention": "a miss at two retention times, its numbers in a table on the page",
    "test_adm1_siegrist_step": "a partial result (propionate misses), its numbers in a table on the page",
    "test_asm2d_tud_holten": "a recorded finding (the plant does not nitrify), its numbers stated on the page",
    "test_asm1_ammonia_limitation_bsm1": "two shipped models compared with each other on BSM1, not with measurements",
    "test_biofilm_analytical": _ANALYTICAL,
    "test_bm1_biofilm_benchmark": _BENCHMARK,
    "test_bm3_biofilm_benchmark": _BENCHMARK,
    "test_bsm1_closed_loop": _BENCHMARK,
    "test_bsm1_dry_weather": _BENCHMARK,
    "test_bsm1_weather": _BENCHMARK,
    "test_bsm2_digester_unit": _BENCHMARK,
    "test_bsm2_steadystate": _BENCHMARK,
    "test_plantwide_bio_p_a2o": _PLANTWIDE,
    "test_plantwide_bio_p_full_scale": "a recorded finding (a plant-wide example model describes neither plant), its numbers in the design note",
    "test_plantwide_bio_p_competition": _PLANTWIDE,
    "test_plantwide_core_bsm1": _PLANTWIDE,
    "test_plantwide_core_digester": _PLANTWIDE,
    "test_plantwide_nitrite_bsm1": _PLANTWIDE,
    "test_primclar_vs_bsm2_reference": _BENCHMARK,
    "test_takacs_vs_bsm1_reference": _BENCHMARK,
}


def figure(name: str, modules: str | tuple[str, ...], source: str):
    """Register the decorated function as the figure ``name``, drawn from the
    cases of the validation module(s) ``modules``."""

    def register(draw):
        FIGURES[name] = Figure((modules,) if isinstance(modules, str) else modules, draw, source)
        return draw

    return register


def validation_module(module: str):
    """Import ``tests/validation/<module>.py``, with that folder on the path
    as pytest puts it, for the modules that import a sibling by its bare name."""
    import importlib
    import sys

    folder = str(ROOT / "tests" / "validation")
    if folder not in sys.path:
        sys.path.append(folder)
    return importlib.import_module(f"tests.validation.{module}")


def legend_below(fig: plt.Figure, ncol: int = 2) -> None:
    """One legend for the whole figure, under its panels: each label once."""
    seen = {}
    for ax in fig.axes:
        for handle, label in zip(*ax.get_legend_handles_labels(), strict=True):
            seen.setdefault(label, handle)
    fig.tight_layout()
    # loc 9 is matplotlib's code for the middle of the legend's top edge.
    fig.legend(list(seen.values()), list(seen), loc=9, bbox_to_anchor=(0.5, 0.0), ncol=ncol,
               fontsize=7.5, frameon=False)


def save(fig: plt.Figure, name: str, out: Path) -> Path:
    """Write ``fig`` to ``out/<name>.png`` with its source line under it (and
    under its legend, when the legend is below the panels)."""
    if not fig.legends:
        fig.tight_layout()
    fig.canvas.draw()
    bottom = min([0.0] + [leg.get_window_extent().transformed(fig.transFigure.inverted()).y0 for leg in fig.legends])
    fig.text(0.01, bottom - 0.01, f"Data: {FIGURES[name].source}", fontsize=7, color="#444444", va="top")
    path = out / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    return path


# --- uv_h2o2 -----------------------------------------------------------------


@figure(
    "uv_h2o2_oh_removal",
    "test_uv_h2o2_published",
    "Wols & Hofman-Caris (2012), Chem. Eng. J. 210, Fig. 1 and Tables 2 and 4",
)
def uv_h2o2_oh_removal():
    v = validation_module("test_uv_h2o2_published")
    model = aquakin.load_model("uv_h2o2")
    doses = np.linspace(0.0, 480.0, 49)
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.plot(doses, v.target_removal(model, doses), label="aquakin, shipped defaults", **SHIPPED)
    ax.plot(v.DOSES, v.MODEL_C_H2O2 - v.MODEL_C_NO_H2O2, label="paper's own simulation (approach C)", **PUBLISHED_MODEL)
    ax.errorbar(
        v.DOSES,
        v.MEASURED_H2O2 - v.MEASURED_NO_H2O2,
        yerr=np.hypot(v.ERROR_H2O2, v.ERROR_NO_H2O2),
        label="measured",
        **MEASURED,
    )
    ax.set(xlabel="UV dose (mJ/cm²)", ylabel="OH-radical removal, -ln(C/C₀)", xlim=(0, 480), ylim=(0, None))
    ax.set_title("Atrazine with 10 mg/L H₂O₂, low-pressure lamp", fontsize=9)
    legend_below(fig, ncol=1)
    return fig


@figure(
    "uv_h2o2_carbonate",
    "test_uv_h2o2_published",
    "Liao & Gurol (1995), Environ. Sci. Technol. 29(12), Fig. 4 (CSTR, 7.76 min, pH 8.2)",
)
def uv_h2o2_carbonate():
    v = validation_module("test_uv_h2o2_published")
    model = aquakin.load_model("uv_h2o2")
    carbonate = np.geomspace(2.0, 100.0, 15)
    modelled = np.array([v.liao_figure_4(model, c * 1e-3) for c in carbonate])
    measured = np.array(v.LIAO_FIGURE_4)
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    ax.plot(carbonate, modelled[:, 0], label="aquakin, n-chlorobutane", **SHIPPED)
    ax.plot(carbonate, modelled[:, 1], label="aquakin, H₂O₂", **{**SHIPPED, "linestyle": "-.", "color": "#5b8fc7"})
    ax.errorbar(measured[:, 0], measured[:, 1], yerr=v.LIAO_READING, label="measured n-chlorobutane", **MEASURED)
    ax.errorbar(measured[:, 0], measured[:, 2], yerr=v.H2O2_BIAS * measured[:, 2] + v.LIAO_READING,
                label="measured H₂O₂ (±10 % method bias)", **{**MEASURED, "marker": "^"})
    ax.set(xscale="log", xlabel="carbonate total C_T (mM)", ylabel="C / C₀ at steady state", ylim=(0, 1))
    legend_below(fig, ncol=2)
    return fig


# --- asm3_2step (Kaelin et al. 2009) ------------------------------------------


@figure(
    "asm3_2step_growth_rate",
    "test_asm3_2step_kaelin",
    "Kaelin et al. (2009), Water Res. 43(6), Fig. 3 and Table 5",
)
def asm3_2step_growth_rate():
    v = validation_module("test_asm3_2step_kaelin")
    model = aquakin.load_model("asm3_2step")
    plant = v.build_growth_batch(model)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), sharey=True)
    for ax, population in zip(axes, sorted(v.POPULATIONS), strict=True):
        temps = sorted(v.FIG_3[population])
        measured = np.array([v.FIG_3[population][t] for t in temps])
        mean, sd = v.TABLE_5[population]
        modelled = [v.net_growth_rate(plant, model, population, t) for t in temps]
        ax.plot(temps, modelled, label="aquakin, shipped defaults", **SHIPPED)
        ax.errorbar(temps, measured, yerr=sd / mean * measured, label="measured (±1 s.d. of Table 5)", **MEASURED)
        ax.set(title=population, xlabel="temperature (°C)")
    axes[0].set_ylabel("net growth rate µ - b (1/d)")
    legend_below(fig, ncol=3)
    return fig


@figure(
    "asm3_2step_denitrification",
    "test_asm3_2step_kaelin",
    "Kaelin et al. (2009), Water Res. 43(6), Fig. 4",
)
def asm3_2step_denitrification():
    v = validation_module("test_asm3_2step_kaelin")
    reactor = v.build_anoxic_batch(aquakin.load_model("asm3_2step"))
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
    titles = {"with_acetate": "with acetate", "without_substrate": "without substrate"}
    for ax, panel in zip(axes, sorted(v.PANELS), strict=True):
        for eta, style, label in ((None, PAPER_SET, "paper's batch-fit η"), ({}, SHIPPED, "shipped defaults")):
            _, _, (t, no3, no2) = v.fit_panel(reactor, panel, eta)
            ax.plot(t, no3, **style, label=f"aquakin, {label} (heterotrophs fitted to NO₃⁻)")
            ax.plot(t, no2, **{**style, "linewidth": 1.2})
        for species, marker in (("NO3", "o"), ("NO2", "^")):
            t_data, c_data = np.array(v.FIG_4[panel][species]).T
            ax.errorbar(t_data, c_data, label=f"measured {ION['S' + species]}", **{**MEASURED, "marker": marker})
        ax.set(title=titles[panel], xlabel="time (d)", ylabel="g N/m³")
    legend_below(fig, ncol=4)
    return fig


# --- asm3_2step_anammox (Strous et al. 1997, 1998) -----------------------------


@figure(
    "anammox_conversions",
    "test_asm3_2step_anammox_strous",
    "Strous et al. (1998), Appl. Microbiol. Biotechnol. 50(5), Table 3 (before reconciliation)",
)
def anammox_conversions():
    v = validation_module("test_asm3_2step_anammox_strous")
    conversions = v.batch_conversions(aquakin.load_model("asm3_2step_anammox"))
    labels = {"NO2": "NO₂⁻ consumed", "NO3": "NO₃⁻ formed", "N2": "N₂ formed (mol N)", "biomass": "biomass (C-mol)"}
    fig, axes = plt.subplots(1, len(v.RATIOS), figsize=(8.0, 2.8))
    for ax, (compound, n_atoms) in zip(axes, v.RATIOS, strict=True):
        measured, sd = v.measured_ratio(compound, n_atoms)
        modelled = conversions[compound] / conversions["NH4"]
        ax.errorbar([0], [measured], yerr=[2 * sd], label="measured (±2 s.d.)", **MEASURED)
        ax.plot([-0.3, 0.3], [modelled] * 2, label="aquakin, shipped defaults", **SHIPPED)
        ax.set(xticks=[], xlim=(-0.6, 0.6))
        ax.set_title(labels[compound], fontsize=9)
        ax.tick_params(labelsize=8)
        ax.margins(y=0.4)
    axes[0].set_ylabel("per mol NH₄⁺ consumed")
    legend_below(fig, ncol=2)
    return fig


@figure(
    "anammox_oxygen",
    ("test_asm3_2step_anammox_oxygen_inhibition", "test_asm3_2step_anammox_oxygen_calibration"),
    "Strous et al. (1997), Appl. Environ. Microbiol. 63(6), Fig. 2",
)
def anammox_oxygen():
    reference = validation_module("anammox_oxygen_reference")
    v = validation_module("test_asm3_2step_anammox_oxygen_inhibition")
    reactor = reference.build_reactor(aquakin.load_model("asm3_2step_anammox"))
    activity = v.panel_b_activity(reactor)
    titles = {"A_microaerobic": "A: 0.5 % of air saturation", "B_anaerobic": "B: anaerobic (activity fitted)"}
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
    for ax, panel in zip(axes, ("A_microaerobic", "B_anaerobic"), strict=True):
        C0, _, times = reference.panel_data(reactor.model, panel)
        t = np.linspace(0.0, float(times[-1]), 101)
        sol = reactor.solve(C0, (0.0, t[-1]), t_eval=t, params=activity)
        data = np.array(reference.FIG_2[panel])
        for k, (species, marker) in enumerate((("SNO2", "o"), ("SNH4", "^"))):
            c = np.asarray(sol.C_named(species)) / reference.N_MOLAR_MASS
            ax.plot(t * 24.0, c, **{**SHIPPED, "linewidth": 1.8 - 0.6 * k},
                    label="aquakin, shipped K_O2" if k == 0 else None)
            ax.errorbar(data[:, 0], data[:, 1 + k], label=f"measured {ION[species]}",
                        **{**MEASURED, "marker": marker})
        ax.set(title=titles[panel], xlabel="time (h)")
    axes[0].set_ylabel("mM")
    legend_below(fig, ncol=3)
    return fig


# --- asm3_2step_comammox (Kits et al. 2017) --------------------------------------


@figure(
    "comammox_kinetics",
    ("test_asm3_2step_comammox_kits", "test_asm3_2step_comammox_kits_calibration"),
    "Kits et al. (2017), Nature 549, Fig. 1a",
)
def comammox_kinetics():
    v = validation_module("test_asm3_2step_comammox_kits_calibration")
    model = aquakin.load_model("asm3_2step_comammox")
    reactor = v.build_reactor(model)
    s = np.geomspace(0.1, 300.0, 80)
    fit = v.fit_kinetics(reactor)
    k_m, v_max = v.KITS_FIT
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    ax.plot(s, [v.uptake_rate_um_per_h(reactor, model.default_parameters(), x) for x in s],
            label="aquakin, shipped defaults", **SHIPPED)
    ax.plot(s, [v.uptake_rate_um_per_h(reactor, fit.params, x) for x in s],
            label=f"fit to these points: {fit_label(fit, ('mu_CMX', 'K_NH4_CMX'))}", **CALIBRATED)
    ax.plot(s, v_max * s / (k_m + s), color="#7a7a7a", linewidth=1.0, label="Kits et al.'s Michaelis-Menten fit")
    sv, rate = np.array(v.FIG_1A).T
    ax.errorbar(sv, rate, yerr=0.5, label="measured", **MEASURED)
    ax.set(xscale="log", xlabel="total ammonium (µM)", ylabel="NH₄⁺ oxidation rate (µM N/h)", ylim=(0, 140))
    ax.set_title("37 °C, the shipped rate runs off the top of the axis", fontsize=9)
    legend_below(fig, ncol=1)
    return fig


def fit_label(fit, names, std=None) -> str:
    """``name = value ± s.d.`` of each fitted parameter, for a legend. ``std`` by name
    replaces the fit's own standard deviations: a fit with a stated noise takes them
    from ``fit_uncertainty``, widened by the misfit as on the pages."""
    std = std or getattr(fit, "params_named_std", None) or {}
    bound = getattr(fit, "at_bound", None) or {}
    parts = []
    for name in names:
        value = fit.params_named[name]
        if name in bound:
            parts.append(f"{name} = {value:.3g} (on its {bound[name]} bound)")
        elif name in std and np.isfinite(std[name]):
            parts.append(f"{name} = {value:.3g} ± {std[name]:.2g}")
        else:
            parts.append(f"{name} = {value:.3g}")
    return ", ".join(parts)


# --- asm3 (Koch et al. 2000) ---------------------------------------------------

KOCH_TITLES = {
    "fig4_diluted": "Fig. 4, 1:3 mixture, 15 °C",
    "fig4_concentrated": "Fig. 4, 1:4 mixture, 15 °C",
    "fig5": "Fig. 5, anoxic, dosed at 0.021 d, 20 °C",
    "fig2_left": "Fig. 2 left, acetate, 15 °C",
    "fig2_right": "Fig. 2 right, acetate, 15 °C",
    "fig3": "Fig. 3, fermentation products, 10 °C",
}


def koch_rates(v, model, params, name, T_kelvin):
    """The case's acceptor consumption rate on a dense grid, with its
    unpublished start fitted at ``params``."""
    case = v.CASES[name]
    reactor = aquakin.BatchReactor(model, aquakin.SpatialConditions.uniform(1, T=T_kelvin))
    _, fitted = v.fit_unpublished_start(model, reactor, params, case)
    t_end = case["data"][-1][0]
    grid = np.linspace(case["data"][0][0], t_end, 200)
    if case["pulse"] is not None:
        # Just after the dose, so the jump shows; never at it (the solve splits there).
        grid = np.union1d(grid[grid != case["pulse"]], [case["pulse"] + 1e-5])
    dense = {**case, "data": [(t, 0.0) for t in grid]}
    return grid, v.modelled_rates(model, reactor, params, dense, fitted)


@figure(
    "asm3_koch_batch",
    "test_asm3_koch_batch",
    "Koch et al. (2000), Water Res. 34(14), Figs 4 and 5 and Table 3",
)
def asm3_koch_batch():
    v = validation_module("test_asm3_koch_batch")
    model = aquakin.load_model("asm3")
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0))
    for ax, name in zip(axes, ("fig4_diluted", "fig4_concentrated", "fig5"), strict=True):
        case = v.CASES[name]
        t, rate = koch_rates(v, model, v.koch_parameters(model, case["T"]), name, 293.15)
        ax.plot(t, rate, label="aquakin, Koch et al.'s Table 3", **PAPER_SET)
        t, rate = koch_rates(v, model, model.default_parameters(), name, 273.15 + case["T"])
        ax.plot(t, rate, label="aquakin, shipped defaults (Gujer 1999)", **SHIPPED)
        td, yd = np.array(case["data"]).T
        ax.errorbar(td, yd, label="measured", **MEASURED)
        unit = "O₂ uptake (g O₂/m³/d)" if case["acceptor"] == "SO2" else "denitrification (g N/m³/d)"
        ax.set(xlabel="time (d)", ylabel=unit)
        ax.set_title(KOCH_TITLES[name], fontsize=9)
    legend_below(fig, ncol=3)
    return fig


@figure(
    "asm3_koch_calibration",
    "test_asm3_koch_batch",
    "Koch et al. (2000), Water Res. 34(14), Figs 2 and 3 (calibration checks, not validation)",
)
def asm3_koch_calibration():
    v = validation_module("test_asm3_koch_batch")
    widened = validation_module("fit_uncertainty").standard_deviations
    model = aquakin.load_model("asm3")
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.2))
    for ax, name in zip(axes, ("fig2_left", "fig2_right", "fig3"), strict=True):
        case = v.CALIBRATION_CASES[name]
        result, _ = v.calibration_check(model, name)
        td, yd = np.array(case["data"]).T
        t = np.linspace(0.0, td[-1] - case["pulse"], 200)[1:]
        ax.plot(t + case["pulse"], v.fitted_uptake(model, result, t), **CALIBRATED,
                label=f"fit to these data, {KOCH_TITLES[name].split(',')[0]}: "
                + fit_label(result, case["free"], widened(result)))
        ax.errorbar(td, yd, label="measured", **MEASURED)
        ax.set(xlabel="time (d)", ylabel="O₂ uptake (g O₂/m³/d)")
        ax.set_title(KOCH_TITLES[name], fontsize=9)
    legend_below(fig, ncol=1)
    return fig


# --- asm3_biop (Rieger et al. 2001) -----------------------------------------------


@figure(
    "asm3_biop_anaerobic",
    "test_asm3_biop_rieger_calibration",
    "Rieger et al. (2001), Water Res. 35(16), Fig. 3 (anaerobic phase; calibration check)",
)
def asm3_biop_anaerobic():
    v = validation_module("test_asm3_biop_rieger_calibration")
    widened = validation_module("fit_uncertainty").standard_deviations
    model = aquakin.load_model("asm3_biop")
    t = np.linspace(0.0, 0.25 - v.DOSE_TIME, 120)[1:]
    curves = [(model.default_parameters(), SHIPPED, "aquakin, shipped defaults (Rieger's Table 4)")]
    for free in (("qPHA",), ("qPHA", "YPO4", "KSS_PAO")):
        result, _ = v.calibration_check(model, free)
        style = CALIBRATED if len(free) == 1 else {**CALIBRATED, "color": "#7fb77e"}
        label = "fit to these data: " + fit_label(result, free, widened(result))
        curves.append((result.params, style, label))
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    for params, style, label in curves:
        course = v.anaerobic_course(model, params, t)
        for k, ax in enumerate(axes):
            ax.plot(t + v.DOSE_TIME, course[:, k], label=label, **style)
    for ax, series, ylabel in zip(axes, (v.PO4_A, v.SCOD_A), ("phosphate (g P/m³)", "filtered COD (g COD/m³)"),
                                  strict=True):
        td, yd = np.array([p for p in series if p[0] <= 0.25]).T
        ax.errorbar(td, yd, label="measured (batch A)", **MEASURED)
        ax.set(xlabel="time (d)", ylabel=ylabel)
    legend_below(fig, ncol=1)
    return fig


# --- asm2d_tud (Meijer 2004; Smolders et al. 1995a; Kuba et al. 1996) ----------

#: The measured series of each cycle figure, with the model species and the
#: axis label.
TUD_SERIES = {
    "Ac": ("SA", "acetate (g COD/m³)"),
    "PO4": ("SPO", "phosphate (g P/m³)"),
    "PHB": ("XPHA", "PHB (g COD/m³)"),
    "GLY": ("XGLY", "glycogen (g COD/m³)"),
    "NH4": ("SNH", "ammonium (g N/m³)"),
    "NO3": ("SNO", "nitrate (g N/m³)"),
}


def tud_cycle_figure(v, model, cases, names, run):
    """One column per case, one row per measured series: the measured points
    and each parameter set's modelled cycle, from ``run(case, params) ->
    [(t, states), ...]`` (Kuba's 20 and 25 °C, shaded between)."""
    fig, axes = plt.subplots(len(names), len(cases), figsize=(2.9 * len(cases) + 0.8, 1.75 * len(names)),
                             squeeze=False, sharex=True)
    for column, case in zip(axes.T, cases, strict=True):
        runs = [(None, SHIPPED, "aquakin, shipped defaults")]
        if case in v.LAB_SET_CASES:
            runs.append((v.lab_parameters(model, "A/O" if case.startswith("smolders") else "A2"), PAPER_SET,
                         "aquakin, Meijer's lab-scale set (anaerobic phase)"))
        if case in v.CALIBRATED:
            runs.append((v.calibrated_parameters(model, case), CALIBRATED,
                         "calibration check: rates fitted to these data (values on the page)"))
        for params, style, label in runs:
            cycles = run(case, params)
            for ax, name in zip(column, names, strict=True):
                species = TUD_SERIES[name][0]
                t, states = cycles[0]
                ax.plot(t, states[species], label=label, **style)
                if len(cycles) > 1:
                    ax.fill_between(t, states[species], cycles[1][1][species], color=style["color"], alpha=0.15,
                                    linewidth=0)
        data, srt = v.CASES[case]
        for ax, name in zip(column, names, strict=True):
            if data[srt].get(name):
                td, yd = np.array(data[srt][name]).T
                ax.errorbar(td, yd, label="measured", **{**MEASURED, "markersize": 3.5})
            ax.tick_params(labelsize=7)
        title = case.replace("-", ", sludge age ").replace("smolders", "Smolders").replace("kuba", "Kuba")
        column[0].set_title(title, fontsize=9)
        column[-1].set_xlabel("time (d)", fontsize=8)
    for ax, name in zip(axes[:, 0], names, strict=True):
        ax.set_ylabel(TUD_SERIES[name][1], fontsize=7.5)
    legend_below(fig, ncol=2)
    return fig


@figure(
    "asm2d_tud_smolders",
    "test_asm2d_tud_lab_sbr",
    "Smolders et al. (1995a) A/O SBR cycles as replotted in Meijer (2004), PhD thesis, TU Delft, Fig. 6.3",
)
def asm2d_tud_smolders():
    v = validation_module("test_asm2d_tud_lab_sbr")
    model = aquakin.load_model("asm2d_tud")
    cases = [f"smolders-{srt}d" for srt in sorted(v.SMOLDERS_X_PAO)]

    def run(case, params):
        return [v.smolders_cycle(model, v.CASES[case][1], params)]

    return tud_cycle_figure(v, model, cases, ["Ac", "PO4", "PHB", "GLY", "NH4"], run)


@figure(
    "asm2d_tud_kuba",
    "test_asm2d_tud_lab_sbr",
    "Kuba et al. (1996) A2 SBR cycles as replotted in Meijer (2004), PhD thesis, TU Delft, Fig. 6.1; "
    "shading: 20-25 °C",
)
def asm2d_tud_kuba():
    v = validation_module("test_asm2d_tud_lab_sbr")
    model = aquakin.load_model("asm2d_tud")
    cases = [f"kuba-{srt}d" for srt in sorted(v.KUBA_X_PAO)]

    def run(case, params):
        # From the end of the fill: until then the model holds the thickened heel
        # (about twice the t = 0 samples), which the samples do not measure.
        cycles = []
        for T in v.KUBA_T:
            t, states = v.kuba_cycle(model, v.CASES[case][1], T, params)
            keep = t >= v.KUBA_FILL
            cycles.append((t[keep], {k: x[keep] for k, x in states.items()}))
        return cycles

    return tud_cycle_figure(v, model, cases, ["Ac", "PO4", "PHB", "GLY", "NO3"], run)


# --- asm2d (BSM1-P, Gernaey & Jorgensen 2004) -------------------------------------


@figure(
    "asm2d_bsm1p",
    "test_asm2d_bsm1p",
    "Gernaey & Jorgensen (2004), Control Eng. Pract. 12(3), Fig. 5 (the plain-ASM2d stars) and Tables 1, 3 and 4",
)
def asm2d_bsm1p():
    v = validation_module("test_asm2d_bsm1p")
    model = aquakin.load_model("asm2d")
    effluent = v.steady_state_effluents(model)
    panels = (
        ("XTSS", v.EFFLUENT_TSS, "effluent suspended solids (g/m³)", v.EFFLUENT_TSS_ABS),
        ("SNH4", v.EFFLUENT_NH4, "effluent ammonium (g N/m³), not asserted", None),
        ("SPO4", v.EFFLUENT_PO4, "effluent phosphate (g P/m³), not asserted", None),
    )
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.9))
    q = np.array(v.QWS)
    for ax, (species, published, title, err) in zip(axes, panels, strict=True):
        modelled = [float(effluent[x].C[effluent[x].model.species.index(species)]) for x in q]
        ax.plot(q, modelled, marker="o", label="aquakin, Table 3 at 15 °C", **PAPER_SET)
        ax.errorbar(
            q,
            [published[x] for x in q],
            yerr=err,
            label="the paper's plain-ASM2d simulation",
            **{**PUBLISHED_MODEL, "marker": "*", "markersize": 9, "capsize": 2.5},
        )
        ax.set(xlabel="waste sludge flow Qws (m³/d)")
        ax.set_title(title, fontsize=9)
    legend_below(fig, ncol=2)
    return fig


# --- asm2d_chemp and the precipitation models -------------------------------------

COEXISTENCE_SOURCE = (
    "the strengite-Fe(OH)3 coexistence line from the solubility products of Batstone & Flores-Alsina (2022), "
    "Table 3.3, at 25 °C"
)


@figure("asm2d_chemp_saturation", "test_asm2d_chemp_thermodynamics", COEXISTENCE_SOURCE)
def asm2d_chemp_saturation():
    v = validation_module("test_asm2d_chemp_thermodynamics")
    model = aquakin.load_model("asm2d_chemp")
    ph = np.linspace(4.0, 7.0, 13)
    si = np.array([v.saturation_indices(model, x) for x in ph])
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.axhspan(-v.SI_TOLERANCE, v.SI_TOLERANCE, color="#dddddd", label="the tolerance (the acid constants)")
    ax.axhline(0.0, color="black", linewidth=0.8, label="on the published line, both saturated (SI = 0)")
    ax.plot(ph, si[:, 0], label="aquakin, strengite", **SHIPPED)
    ax.plot(ph, si[:, 1], label="aquakin, Fe(OH)₃", **{**SHIPPED, "linestyle": "-.", "color": "#5b8fc7"})
    ax.set(xlabel="pH", ylabel="saturation index", ylim=(-0.3, 0.3))
    legend_below(fig, ncol=2)
    return fig


def dissolved_log10_p(model, C) -> float:
    """log10 of the dissolved phosphate of state ``C`` (mol/m3) in mol/L."""
    return float(np.log10(C[list(model.species).index("S_PO4")] * 1e-3))


@figure("precipitation_coexistence", "test_precipitation_metal_phosphate_coexistence", COEXISTENCE_SOURCE)
def precipitation_coexistence():
    from tests.precipitation_reference import coexistence_log10_p

    v = validation_module("test_precipitation_metal_phosphate_coexistence")
    equilibrium = aquakin.load_model("precipitation_metal_phosphate_equilibrium")
    ph = np.linspace(4.0, 7.0, 13)
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    ax.plot(ph, [coexistence_log10_p(x) for x in ph], color="black", linewidth=1.0, label="closed form")
    log_p = [dissolved_log10_p(equilibrium, v.equilibrium_state(equilibrium, x)) for x in ph]
    ax.plot(ph, log_p, label="aquakin, precipitation_metal_phosphate_equilibrium",
            **{**SHIPPED, "linestyle": "none", "marker": "o"})
    for name, days, marker in (
        ("precipitation_metal_phosphate", 300.0, "s"),
        ("precipitation_metal_phosphate_bounded", 5.0, "^"),
    ):
        model = aquakin.load_model(name)
        points = [(x, dissolved_log10_p(model, v.relaxed_state(model, x, days))) for x in (5.0, 7.0)]
        ax.plot(*np.array(points).T, linestyle="none", marker=marker, markersize=8, fillstyle="none",
                color=PAPER_SET["color"], label=f"aquakin, {name} after a {days:g} d batch")
    ax.set(xlabel="pH", ylabel="log₁₀ dissolved P (mol/L)")
    legend_below(fig, ncol=1)
    return fig


@figure(
    "precipitation_calcite_titrations",
    "test_precipitation_struvite_calcite_published",
    "Kazadi Mbamba et al. (2015), Water Res. 68, Fig. 1 and p. 347",
)
def precipitation_calcite_titrations():
    import tempfile

    v = validation_module("test_precipitation_struvite_calcite_published")
    with tempfile.TemporaryDirectory() as directory:
        model = v.load_titration_model(Path(directory))
    params = model.default_parameters()
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.9), sharey=True)
    t = np.linspace(v.PH_TIMES_MIN[0], v.PH_TIMES_MIN[-1], 200)
    for ax, name in zip(axes, sorted(v.TITRATIONS), strict=True):
        ax.plot(t, v.simulate_titration(model, params, name, t), label="aquakin, shipped k (the paper's fit)",
                **SHIPPED)
        td, ca = np.array(v.CALCIUM[name]).T
        ax.errorbar(td, ca, yerr=1.0, label="measured", **MEASURED)
        seed = v.TITRATIONS[name]["seed_mg_L"]
        ax.set(xlabel="time (min)")
        ax.set_title(f"titration {name}: " + (f"{seed:g} mg/L seed" if seed else "unseeded"), fontsize=9)
    axes[0].set_ylabel("dissolved calcium (g/m³)")
    legend_below(fig, ncol=2)
    return fig


@figure(
    "precipitation_struvite_solubility",
    "test_precipitation_struvite_calcite_published",
    "Ohlinger et al. (1998), Water Res. 32(12), Fig. 3, curves 3 and 4 (MINTEQA2, I = 0.1 M)",
)
def precipitation_struvite_solubility():
    import tempfile

    v = validation_module("test_precipitation_struvite_calcite_published")
    model = aquakin.load_model("precipitation_struvite_calcite")
    with tempfile.TemporaryDirectory() as directory:
        fixed = v.load_fixed_ionic_strength_model(Path(directory))
    ph = np.linspace(6.0, 9.5, 29)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2), sharey=True)
    panels = (
        (axes[0], [v.struvite_pps(model, x) for x in ph], v.OHLINGER_CURVE_3,
         "trace totals: the ion pairs negligible", "curve 3, without complexes"),
        (axes[1], [v.saturating_pps(fixed, x) for x in ph], v.OHLINGER_CURVE_4,
         "saturating totals: the ion pairs act", "curve 4, with complexes"),
    )
    for ax, simulated, curve, title, label in panels:
        ax.plot(ph, simulated, label="aquakin, shipped defaults", **SHIPPED)
        pv, pps = np.array(curve).T
        ax.errorbar(pv, pps, yerr=0.04, label=f"MINTEQA2, {label}", **{**PUBLISHED_MODEL, "capsize": 2.5})
        ax.set(xlabel="pH")
        ax.set_title(title, fontsize=9)
    axes[0].set_ylabel("pPs = -log₁₀(C_Mg C_NH₃ C_PO₄)")
    legend_below(fig, ncol=3)
    return fig


# --- ozone_bromate (Haag & Hoigné 1983; von Gunten & Hoigné 1994) -----------------


@figure(
    "ozone_bromate_ozone_decay",
    "test_ozone_bromate_published",
    "Haag & Hoigné (1983), Environ. Sci. Technol. 17(5), Table I",
)
def ozone_bromate_ozone_decay():
    v = validation_module("test_ozone_bromate_published")
    model = aquakin.load_model("ozone_bromate")
    ph = np.array([row[0] for row in v.TABLE_I])
    measured = np.array([row[-1] for row in v.TABLE_I])
    modelled = np.array([v.steady_state_k(model, *row) for row in v.TABLE_I])
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.plot(ph, modelled, label="aquakin, shipped defaults", **{**SHIPPED, "linestyle": "none", "marker": "s",
                                                                 "fillstyle": "none", "markersize": 6})
    ax.errorbar(ph, measured, label="measured", **MEASURED)
    ax.set(xlabel="pH", ylabel="k_ss (M⁻¹ s⁻¹)", yscale="log")
    ax.set_title("Steady-state ozone decay with bromine, 20 °C", fontsize=9)
    legend_below(fig, ncol=2)
    return fig


@figure(
    "ozone_bromate_bromate",
    "test_ozone_bromate_published",
    "von Gunten & Hoigné (1994), Environ. Sci. Technol. 28(7), Fig. 10",
)
def ozone_bromate_bromate():
    v = validation_module("test_ozone_bromate_published")
    model = aquakin.load_model("ozone_bromate")
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.0), sharey=True)
    runs = (
        (v.FIGURE_10, v.FIGURE_10_SCAVENGING, 0.0, "OH scavenged (tert-butanol): circles"),
        (v.FIGURE_10_SQUARES, 0.0, v.CARBONATE_TOTAL, "OH radicals active, 2.5 mM carbonate: squares"),
    )
    for ax, (data, scavenging, carbonate, title) in zip(axes, runs, strict=True):
        _, ct, bromate = v.figure_10_bromate(model, scavenging, carbonate=carbonate)
        keep = ct <= 1.1 * data[-1][0]
        ax.plot(ct[keep], bromate[keep], label="aquakin, shipped defaults", **SHIPPED)
        exposure, measured = np.array(data).T
        ax.errorbar(exposure, measured, label="measured", **MEASURED)
        ax.set(xlabel="ozone exposure (mg/L min)")
        ax.set_title(title, fontsize=9)
    axes[0].set_ylabel("bromate (µg/L)")
    legend_below(fig, ncol=2)
    return fig


@figure(
    "ozone_bromate_haag_calibration",
    "test_ozone_bromate_published",
    "Haag & Hoigné (1983), Environ. Sci. Technol. 17(5), Fig. 4 (calibration check, not validation)",
)
def ozone_bromate_haag_calibration():
    v = validation_module("test_ozone_bromate_published")
    model = aquakin.load_model("ozone_bromate")
    fit = v.calibrate_haag_k_red(model)
    name = "O3_OBr_reduction.k_red"
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.0))
    for overrides, style, label in (
        ({}, SHIPPED, "aquakin, shipped defaults"),
        ({name: fit.params_named[name]}, CALIBRATED, "fit to the bromate: " + fit_label(fit, (name,))),
    ):
        for ax, data, values in zip(axes, (v.HAAG_FIGURE_4_BROMATE, v.HAAG_FIGURE_4_HOBR),
                                    v.haag_figure_4(model, overrides), strict=True):
            ax.plot(np.array(data)[:, 0], values, label=label, **style)
    for ax, data, ylabel in zip(axes, (v.HAAG_FIGURE_4_BROMATE, v.HAAG_FIGURE_4_HOBR),
                                ("bromate (µM)", "HOBr (µM)"), strict=True):
        t, c = np.array(data).T
        ax.errorbar(t, c, yerr=1.0, label="measured", **MEASURED)
        ax.set(xlabel="time (min)", ylabel=ylabel)
    legend_below(fig, ncol=1)
    return fig


# --- wats_sewer (Nielsen et al. 2005, 2006, 2008) ------------------------------------


@figure(
    "wats_sewer_formation",
    "test_wats_sewer_published",
    "Nielsen et al. (2008), Water Environ. Res. 80(1), Fig. 5 and the class constants of p. 20",
)
def wats_sewer_formation():
    v = validation_module("test_wats_sewer_published")
    model = aquakin.load_model("wats_sewer")
    s = np.linspace(40.0, 175.0, 60)
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    low, high = (v.areal_formation_rate(model, k, s) for k in v.ALL_CLASSES)
    ax.fill_between(s, low, high, color="#dddddd", linewidth=0, label="aquakin, the published classes (a = 0.001-0.010)")
    low, high = (v.areal_formation_rate(model, k, s) for k in v.MIXED_CLASS)
    ax.fill_between(s, low, high, color=PAPER_SET["color"], alpha=0.25, linewidth=0,
                    label="aquakin, the mixed class (a = 0.003-0.006)")
    shipped = float(model.parameter_values()[model.param_index["a_h2s"]]) / v.HOURS_PER_DAY
    ax.plot(s, v.areal_formation_rate(model, shipped, s), label=f"aquakin, shipped a = {shipped:.4g} (domestic class)",
            **SHIPPED)
    substrate, rate = np.array(v.FORMATION_RATES).T
    ax.errorbar(substrate, rate, yerr=0.3, label="measured", **MEASURED)
    ax.set(xlabel="readily degradable COD (g COD/m³)", ylabel="sulfide formation (mg S m⁻² h⁻¹)")
    legend_below(fig, ncol=1)
    return fig


@figure(
    "wats_sewer_oxidation",
    "test_wats_sewer_published",
    "Nielsen et al. (2006), Water Environ. Res. 78(3), Fig. 2a; Nielsen et al. (2005), Water Res. 39, Fig. 3; "
    "Nielsen et al. (2004), Table 4",
)
def wats_sewer_oxidation():
    v = validation_module("test_wats_sewer_published")
    model = aquakin.load_model("wats_sewer")
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2))
    t, measured = np.array(v.STERILE_SULFIDE).T
    for rates, style, label in (
        (v.LOW_RATE, {**PAPER_SET, "linestyle": "--"}, "aquakin, Nielsen 2004 low-rate set (½ x shipped)"),
        ({}, SHIPPED, "aquakin, shipped defaults (the average set)"),
        (v.HIGH_RATE, {**PAPER_SET, "linestyle": "-."}, "aquakin, Nielsen 2004 high-rate set (2 x shipped)"),
    ):
        sulfide, _ = v.sterile_run(model, rates)
        axes[0].plot(t, sulfide, label=label, **style)
    axes[0].errorbar(t, measured, yerr=v.SULFIDE_READING, label="measured", **MEASURED)
    axes[0].set(xlabel="time (h)", ylabel="sulfide (g S/m³)")
    axes[0].set_title("chemical oxidation, sterilized wastewater", fontsize=9)
    t, measured = np.array(v.BIOFILM_SULFIDE).T
    k_12_o2 = v.biofilm_k_12_o2(model)
    slow, fast = (v.biofilm_sulfide(model, k_sox_f_scale=x, k_12_o2=k_12_o2) for x in v.REPLICATE_SPREAD)
    axes[1].fill_between(t, slow, fast, color=PAPER_SET["color"], alpha=0.25, linewidth=0,
                         label=f"aquakin, k_12_O2 = {k_12_o2:.2g} from the first cycle, k_sox_f x 0.6-1.4")
    axes[1].plot(t, v.biofilm_sulfide(model), label="aquakin, shipped defaults", **SHIPPED)
    axes[1].errorbar(t, measured, yerr=v.SULFIDE_READING, label="measured", **MEASURED)
    axes[1].set(xlabel="time (h)")
    axes[1].set_title("biofilm oxidation, second aeration cycle", fontsize=9)
    legend_below(fig, ncol=2)
    return fig


# --- asmn_n2o and the ASM3 N2O models (Pocquet et al. 2016) ----------------------------


@figure(
    "n2o_emission_factor",
    "test_asmn_n2o_pocquet_batch",
    "Pocquet et al. (2016), Water Res. 88, Table 1",
)
def n2o_emission_factor():
    v = validation_module("test_asmn_n2o_pocquet_batch")
    hno2_end = np.array([row[2] for row in v.TABLE_1])
    measured = np.array([row[3] for row in v.TABLE_1])
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    styles = (SHIPPED, {**SHIPPED, "linestyle": "--", "color": "#5b8fc7"}, {**SHIPPED, "linestyle": ":",
                                                                           "color": "#0b3560"})
    for (name, names), style in zip(sorted(v.MODELS.items()), styles, strict=True):
        ef = v.table1_emission_factors(aquakin.load_model(name), names)
        ax.plot(hno2_end, 100.0 * ef, marker="s", fillstyle="none", label=f"aquakin, {name}, shipped defaults", **style)
    ax.errorbar(hno2_end, 100.0 * measured, yerr=10.0 * measured, label="measured (±10 %)", **MEASURED)
    ax.set(xlabel="HNO₂ at the end of the test (µg N/L)", ylabel="N₂O emission factor (%)")
    legend_below(fig, ncol=1)
    return fig


# --- full-scale plants and reactors -------------------------------------------


@figure(
    "asm1_zele",
    "test_asm1_zele_petersen",
    "Petersen et al. (2002), J. Hydroinformatics 4(1), Figs 16 and 17 (Zele WWTP)",
)
def asm1_zele():
    import aquakin

    v = validation_module("test_asm1_zele_petersen")
    ref = v.ref
    model = aquakin.load_model("asm1")
    influent = v.characterize_influent()
    runs = (
        (v.run_campaign(model, influent, None, do=v.DO_CENTRAL), SHIPPED, "aquakin, shipped defaults"),
        (v.run_campaign(model, influent, ref.TABLE5_CALIBRATED, do=v.DO_CENTRAL), PAPER_SET,
         "aquakin, the authors' calibrated constants"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.3), sharex=True)
    for ax, species, label in zip(axes, ("SNH", "SS"), ("effluent NH₄⁺ (g N/m³)", "effluent S_S (g COD/m³)"),
                                  strict=True):
        for run, style, name in runs:
            ax.plot(run.t, run.effluent[species], label=name, **style)
        ax.plot(getattr(ref, f"AUTHORS_{species}_T"), getattr(ref, f"AUTHORS_{species}"),
                color=PUBLISHED_MODEL["color"], linewidth=1.2, label="authors' simulation")
        ax.plot(getattr(ref, f"EFFLUENT_{species}_T"), getattr(ref, f"EFFLUENT_{species}"),
                **{k: val for k, val in MEASURED.items() if k != "capsize"}, label="measured")
        ax.set(xlabel="time (d)", ylabel=label)
        ax.set_ylim(bottom=0.0)
    legend_below(fig, ncol=2)
    return fig


@figure(
    "asm2d_tud_hardenberg",
    "test_asm2d_tud_hardenberg",
    "Meijer et al. (2001), Water Res. 35(11), Table 3 (WWTP Hardenberg)",
)
def asm2d_tud_hardenberg():
    import aquakin

    v = validation_module("test_asm2d_tud_hardenberg")
    model = aquakin.load_model("asm2d_tud")
    plant = v.hardenberg_plant(model, 207.0, v.MAIN)
    a = v.solve(model, plant, "A")
    steady = {"A": a, "B": v.solve(model, plant, "B", start=a)}
    targets = [(t, band) for t, band in v.comparisons("B", "measured")]
    units = {"PO4": "PO₄", "NH4": "NH₄", "NOx": "NOₓ", "Ptot": "P tot", "X": "solids"}
    labels = [f"{t.zone} {units[t.variable]}" for t, _ in targets]
    x = np.arange(len(targets))
    fig, ax = plt.subplots(figsize=(8.2, 3.4))
    for i, (t, (low, high)) in enumerate(targets):
        ax.add_patch(plt.Rectangle((i - 0.3, low / t.measured), 0.6, (high - low) / t.measured,
                                   color="#d9d9d9", zorder=0, label="measured average ± 1 s.d."))
    ax.axhline(1.0, color="black", linewidth=0.8, zorder=1)
    for run, style, marker, dx, name in (("B", SHIPPED, "o", -0.12, "aquakin, shipped defaults"),
                                         ("A", PAPER_SET, "s", 0.12, "aquakin, the authors' Table 7 constants")):
        values = v.run_values(run)
        ratios = [v.zone_value(model, steady[run].streams, values, t.zone, t.variable) / t.measured
                  for t, _ in targets]
        ax.plot(x + dx, ratios, linestyle="none", marker=marker, markersize=6, color=style["color"], label=name,
                zorder=2)
    ax.set_xticks(x, labels, rotation=30, ha="right", fontsize=8)
    ax.set(ylabel="model / measured average", xlim=(-0.6, len(targets) - 0.4))
    legend_below(fig, ncol=3)
    return fig


@figure("n2o_sbr_cycles", "test_n2o_pocquet_sbr", "Pocquet et al. (2016), Water Res. 88, Fig. 4 and SI Fig. S6")
def n2o_sbr_cycles():
    import aquakin

    v = validation_module("test_n2o_pocquet_sbr")
    c = v.cycle_columns(v.CYCLES)
    sub = v.CYCLES[:: v.SUBSET_STEP]
    hno2_sub = v.cycle_columns(sub)["hno2"]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4))
    styles = (SHIPPED, {**SHIPPED, "color": "#5b8fc7"}, {**SHIPPED, "color": "#0b3560"})
    markers = ("^", "v", "D")
    for (name, names), style, marker in zip(sorted(v.MODELS.items()), styles, markers, strict=True):
        n2o, no, _, _ = v.cycle_emissions(aquakin.load_model(name), names, sub)
        for ax, ef in zip(axes, (n2o, no), strict=True):
            ax.plot(hno2_sub, 100.0 * ef, linestyle="none", marker=marker, markersize=3.5, fillstyle="none",
                    color=style["color"], label=f"aquakin, {name}, shipped defaults (every 4th cycle)")
    for ax, q, label in zip(axes, ("n2o", "no"), ("N₂O", "NO"), strict=True):
        ax.plot(c["hno2"], 100.0 * c[f"{q}_sim"], **{**PUBLISHED_MODEL, "markersize": 3.5},
                label="authors' simulation")
        ax.plot(c["hno2"], 100.0 * c[q], linestyle="none", marker="o", markersize=2.5, color="black",
                label="measured (one point per cycle)")
        ax.set(xlabel="maximum HNO₂ in the cycle (µg N/L)", ylabel=f"{label} emission factor (%)")
    legend_below(fig, ncol=2)
    return fig


@figure(
    "uv_h2o2_audenaert",
    "test_uv_h2o2_audenaert",
    "Audenaert et al. (2011), Chem. Eng. J. 171, Table 4 and Fig. 9 (validation runs)",
)
def uv_h2o2_audenaert():
    import aquakin

    v = validation_module("test_uv_h2o2_audenaert")
    fig9 = np.asarray(v.VALIDATION_FIGURE_9)
    ours = v.consumed_h2o2(aquakin.load_model("uv_h2o2"),
                           v.with_measured_influent(v.VALIDATION_RUNS, v.VALIDATION_FIGURE_9))
    measured = fig9[:, 0] - fig9[:, 2]
    # The rule's interval: the measured effluent's 95 % CI and the reading error.
    ci = fig9[:, 3] + v.READING
    authors = fig9[:, 0] - fig9[:, 4]
    x = np.arange(1, len(measured) + 1)
    w = 0.27
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    ax.bar(x - w, measured, w, color="#bdbdbd", edgecolor="black", linewidth=0.6, label="measured")
    ax.errorbar(x - w, measured, yerr=ci, color="black", linestyle="none", capsize=2.5,
                label="measured effluent's 95 % CI")
    ax.bar(x, ours, w, color=SHIPPED["color"], label="aquakin, shipped defaults")
    ax.bar(x + w, authors, w, color="white", edgecolor=PUBLISHED_MODEL["color"], hatch="///",
           label="authors' prediction")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(x, [f"run {i}" for i in x])
    ax.set(ylabel="H₂O₂ consumed (mM)")
    legend_below(fig, ncol=2)
    return fig


# --- asm3_biop (Smolders, Makinia) and wats_sewer carbon ---------------------


@figure(
    "asm3_biop_smolders",
    "test_asm3_biop_delft_haarlem",
    "Smolders et al. (1995a) A/O SBR cycles as replotted in Meijer (2004), PhD thesis, TU Delft, Fig. 6.3",
)
def asm3_biop_smolders():
    v = validation_module("test_asm3_biop_delft_haarlem")
    model = aquakin.load_model("asm3_biop")
    fitted = {name: v.CALIBRATED[name][0] for name in v.CALIBRATION_FREE}
    sets = (
        (None, SHIPPED, "aquakin, shipped defaults"),
        (model.parameter_values(fitted), CALIBRATED,
         "calibration check: YPO4 and qPHA fitted, both beyond their published ranges"),
    )
    srts = (5, 8, 20)
    series = (("Ac", "acetate (g COD/m³)"), ("PO4", "PO₄³⁻ (g P/m³)"), ("PHB", "PHA (g COD/m³)"),
              ("PP", "poly-P (g P/m³)"))
    fig, axes = plt.subplots(len(srts), len(series), figsize=(9.6, 6.6), sharex=True)
    for row, srt in zip(axes, srts, strict=True):
        for params, style, label in sets:
            t, states = v.smolders_cycle(model, srt, params, start=v.smolders_start)
            for ax, (name, _) in zip(row, series, strict=True):
                ax.plot(24.0 * t, states[v.MEASURED_AS[name]], label=label, **style)
        for ax, (name, ylabel) in zip(row, series, strict=True):
            pts = np.array(v.SMOLDERS[srt][name])
            ax.plot(24.0 * pts[:, 0], pts[:, 1], label="measured",
                    **{k: val for k, val in MEASURED.items() if k != "capsize"})
            ax.axvline(24.0 * v.SMOLDERS_ANAEROBIC, color="#999999", linewidth=0.6)
            ax.set_ylabel(ylabel, fontsize=7.5)
            ax.tick_params(labelsize=7)
        row[0].set_title(f"{srt} d sludge age", loc="left", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("time (h)")
    legend_below(fig, ncol=2)
    return fig


@figure(
    "asm3_biop_makinia",
    "test_asm3_biop_makinia_batch",
    "Makinia et al. (2005), Water Res. 39(8), Figs 4a and 4b (Hanover-Gümmerwald pilot sludge)",
)
def asm3_biop_makinia():
    v = validation_module("test_asm3_biop_makinia_batch")
    model = aquakin.load_model("asm3_biop")
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.2))
    ax = axes[0]
    measured = {name: np.array([p[1] for p in points]) for name, (_, _, points) in v.FIG_4A.items()}

    def specific_rates(series):
        temps, logs = [], []
        for name, (T, mlss, points) in v.FIG_4A.items():
            times = np.array([p[0] for p in points])
            temps.append(T)
            logs.append(np.log(v.nitrification_rate(times, np.asarray(series[name])) / mlss))
        return np.array(temps), np.array(logs)

    runs = [(measured, None, "measured")]
    for do, color in zip(v.DOS, (SHIPPED["color"], "#5b8fc7"), strict=True):
        runs.append((v.nitrification_runs(model, {}, do), color, f"aquakin, shipped defaults, DO {do:g}"))
    for series, color, label in runs:
        temps, logs = specific_rates(series)
        slope, intercept = np.polyfit(temps, logs, 1)
        if color is None:
            ax.plot(temps, logs, label=label, **{k: val for k, val in MEASURED.items() if k != "capsize"})
            ax.plot(temps, slope * temps + intercept, color="black", linewidth=0.8)
        else:
            ax.plot(temps, logs, linestyle="none", marker="^", fillstyle="none", color=color,
                    label=f"{label} (slope {slope:.3f}/K)")
    ax.set(xlabel="temperature (°C)", ylabel="ln(nitrification rate / MLSS)")
    for ax, test in zip(axes[1:], sorted(v.FIG_4B), strict=True):
        T, mlss, points = v.FIG_4B[test]
        pts = np.array(points)
        for label, run_model, style in (("shipped defaults", model, SHIPPED),
                                        ("Makinia et al.'s set", v.makinia_model(), PAPER_SET)):
            curves = np.array([v.denitrification_run(run_model, {}, test, dose, vss)
                               for dose in v.NUR_DOSES for vss in (v.VSS_PER_COD, v.VSS_PER_COD_ALT)])
            ax.fill_between(pts[:, 0], curves.min(axis=0), curves.max(axis=0), color=style["color"], alpha=0.25,
                            linewidth=0)
            ax.plot(pts[:, 0], curves.mean(axis=0), label=f"aquakin, {label} (band: dose and VSS/COD)", **style)
        ax.plot(pts[:, 0], pts[:, 2], color=PUBLISHED_MODEL["color"], linewidth=1.2, label="authors' simulation")
        ax.plot(pts[:, 0], pts[:, 1], label="measured", **{k: val for k, val in MEASURED.items() if k != "capsize"})
        ax.set(xlabel="time (h)", ylabel="NO₃⁻ (g N/m³)")
        ax.set_title(f"{test.replace('_', ' ')}, {T:g} °C", loc="left", fontsize=8)
    legend_below(fig, ncol=2)
    return fig


@figure(
    "wats_sewer_carbon_spikes",
    "test_wats_sewer_carbon",
    "Vollertsen & Hvitved-Jacobsen (1999), in Hvitved-Jacobsen et al. (2013), Fig. 10.9 and Table 10.2",
)
def wats_sewer_carbon_spikes():
    v = validation_module("test_wats_sewer_carbon")
    model = aquakin.load_model("wats_sewer")
    fig, axes = plt.subplots(2, 3, figsize=(9.0, 5.0), sharex=True)
    for ax, (dose, spike) in zip(axes.ravel(), v.SPIKES.items(), strict=True):
        for params, style, label in ((model.parameter_values(v.TABLE_10_2[dose]), CALIBRATED,
                                      "calibration check: the run's own Table 10.2 constants"),
                                     (model.parameter_values(), SHIPPED, "aquakin, shipped defaults")):
            hours, rate, _, _ = v.spike_run(model, params, dose, spike)
            ax.plot(hours, rate, label=f"{label} (biomass fitted to the rise)", **style)
        t = [0.0] + [p[0] for p in spike.rise] + [spike.peak[0]]
        our = [spike.jump] + [p[1] for p in spike.rise] + [spike.peak[1]]
        ax.plot(t, our, label="measured (to the peak)", **{k: val for k, val in MEASURED.items() if k != "capsize"})
        ax.axhline(spike.base, color="#999999", linewidth=0.6)
        ax.set_title(f"{dose} g COD/m³ acetate", loc="left", fontsize=8)
        ax.set_ylim(bottom=0.0)
    for ax in axes[:, 0]:
        ax.set_ylabel("OUR (g O₂/m³/h)")
    for ax in axes[-1]:
        ax.set_xlabel("hours after the dose")
    legend_below(fig, ncol=2)
    return fig


@figure(
    "wats_sewer_carbon_respirometry",
    "test_wats_sewer_carbon",
    "Nielsen & Vollertsen (2021), Water 13(7), 981 (top); Hvitved-Jacobsen et al. (2013), Fig. 3.11 (bottom)",
)
def wats_sewer_carbon_respirometry():
    v = validation_module("test_wats_sewer_carbon")
    model = aquakin.load_model("wats_sewer")
    shipped = model.parameter_values()
    fig, axes = plt.subplots(2, 3, figsize=(9.0, 5.2))
    reactor, our = v.respirometer(model, shipped)
    for i, (ax, curve) in enumerate(zip(axes[0], v.NIELSEN_2021, strict=True)):
        t, measured = np.array(curve).T
        pools, _ = v.fit_initial_pools(model, curve)
        hours = np.linspace(0.0, t[-1], 200)
        ax.plot(hours, v.our_series(reactor, our, v.wastewater(model, **pools), shipped, hours),
                label="aquakin, shipped kinetics, initial COD pools fitted per curve", **SHIPPED)
        ax.plot(t, measured, label="measured", **{k: val for k, val in MEASURED.items() if k != "capsize"})
        ax.set_title(f"raw wastewater {i + 1}", loc="left", fontsize=8)
    fitted = {name: value for name, (value, _) in v.FIG_3_11_RECORDED["calibrated"].items()}
    sets = ((shipped, SHIPPED, "aquakin, shipped kinetics, the printed COD fractions"),
            (model.parameter_values(fitted), CALIBRATED, "calibration check: mu_h, k_h1, k_h2 fitted in range"))
    for ax, name in zip(axes[1][:2], v.FIG_3_11, strict=True):
        t, measured = np.array(v.FIG_3_11[name]).T
        hours = np.linspace(0.0, t[-1], 200)
        for params, style, label in sets:
            r, o = v.respirometer(model, params)
            ax.plot(hours, v.our_series(r, o, v.wastewater(model, **v.FIG_3_11_FRACTIONS[name]), params, hours),
                    label=label, **style)
        ax.plot(t, measured, label="measured", **{k: val for k, val in MEASURED.items() if k != "capsize"})
        ax.set_title(f"book Fig. 3.11 ({name})", loc="left", fontsize=8)
    axes[1, 2].remove()  # five curves in a 2 x 3 grid
    for ax in axes.ravel()[:5]:
        ax.set(xlabel="time (h)", ylabel="OUR (g O₂/m³/h)")
        ax.set_ylim(bottom=0.0)
    legend_below(fig, ncol=2)
    return fig


# --- command line ------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=OUT, help="the folder to write into")
    parser.add_argument("--only", nargs="+", choices=sorted(FIGURES), help="draw only these figures")
    parser.add_argument("--list", action="store_true", help="list the figures and exit")
    args = parser.parse_args(argv)
    if args.list:
        for name, fig in sorted(FIGURES.items()):
            print(f"{name}  ({', '.join(fig.modules)})")
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.only or sorted(FIGURES):
        print(save(FIGURES[name].draw(), name, args.out), flush=True)
        release_compiled_programs()
    return 0


def release_compiled_programs() -> None:
    """Drop the models and compiled programs one figure built, so a run of
    them all stays within memory (each figure compiles its own solves)."""
    import gc

    import jax

    aquakin.clear_model_cache()
    jax.clear_caches()
    gc.collect()


if __name__ == "__main__":
    sys.exit(main())
