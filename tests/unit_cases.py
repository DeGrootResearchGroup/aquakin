"""What each public calculation answers on the small problem of
:mod:`tests.unit_systems`, whatever unit system it is written in (#1985).

A **case** is a function of a :class:`~tests.unit_systems.UnitSystem` that writes
the problem in it, calls the library, and returns the answers in fixed units
(days, g/m3, K), by name. The invariance tests run each case on two systems and
compare. A case names the public calculations it covers; :data:`ELSEWHERE`
and :data:`REASONS` say of the other public names which test covers them, or why
none is needed. A name in none of these fails ``test_every_public_calculation_has_a_case_or_a_reason``.
"""

from __future__ import annotations

import copy
import inspect
import tempfile
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
import yaml

import aquakin
import aquakin.study
from aquakin.core.phases import particulate_species
from aquakin.plant import (
    CSTRUnit,
    IdealClarifier,
    InfluentExpression,
    InterfaceSettling,
    Plant,
    PlantObservable,
    PlantSensitivitySettings,
    SBRPhase,
    SBRUnit,
    SensorSet,
    StreamSeries,
    plant_fisher_information,
    plant_profile_likelihood,
    plant_rank_sensor_sets,
    storage_report,
    stream_chart,
)
from aquakin.study import read_results, run_study
from aquakin.utils.unit_convert import conversion_factor
from tests.helpers import held_solution
from tests.jit_maps import release_compiled_programs
from tests.model_variants import compiled
from tests.unit_systems import DAY, DAYS, FREE, START, T_RUN, TRUE, UnitSystem


@dataclass(frozen=True)
class Case:
    """One case.

    Attributes
    ----------
    run : callable
        ``run(system) -> {name: number or array}`` in fixed units.
    covers : tuple of str
        The public names it exercises.
    native : bool
        Whether the calls take no ``time_unit``, so that a system which differs
        from another only in it writes the same call.
    plant : bool
        Whether the case solves a plant, which has a clock of its own.
    day_plant : str or None
        Why the case holds only for a plant on a day clock.
    fast : tuple of str
        The systems it runs on in the fast tier, by name; the slow tier runs the
        others. Each family of calculations keeps one cheap one.
    amounts : tuple of str
        The systems in other amount units it runs on; none for a case whose
        answer has no amount in it, or depends on their unit by its definition.
    celsius : bool
        Whether the case reads a temperature, so that its scale can matter.
    group : str
        The cases of one group read the same solves or fits, so one test runs
        them all and pays for those once. By default a case's own name.
    rtol : float or None
        A wider tolerance than the tests' for an answer that is only as exact as
        the optimizer the calculation uses; the case says why.
    """

    run: Callable
    covers: tuple[str, ...]
    native: bool
    plant: bool
    day_plant: str | None
    fast: tuple[str, ...]
    amounts: tuple[str, ...]
    celsius: bool
    group: str
    rtol: float | None = None


CASES: dict[str, Case] = {}


def case(*covers: str, native: bool = False, plant: bool = False, day_plant: str | None = None,
         fast: tuple[str, ...] = (), amounts: tuple[str, ...] = ("smaller", "smaller_cod"),
         celsius: bool = True, group: str | None = None, rtol: float | None = None):
    """Register a case under its function's name."""

    def register(f):
        CASES[f.__name__] = Case(f, covers, native, plant, day_plant, fast, amounts, celsius,
                                 group or f.__name__, rtol)
        return f

    return register


@cache
def answer(name: str, system: UnitSystem) -> dict:
    """What case ``name`` answers on ``system``, computed once."""
    return CASES[name].run(system)


def grouped(systems_of: Callable) -> list:
    """The cases as test parameters, one a group and a tier, each a list of
    ``(case, system)``. ``systems_of(case)`` gives the systems a case runs on."""
    params = []
    for slow in (False, True):
        found: dict[str, list] = {}
        for name, c in CASES.items():
            pairs = [(name, s) for s in systems_of(c) if slow == (s.name not in c.fast)]
            if pairs:
                found.setdefault(c.group, []).extend(pairs)
        marks = [pytest.mark.slow] if slow else []
        params += [pytest.param(pairs, id=g + "-slow" * slow, marks=marks) for g, pairs in found.items()]
    return params


def disagreements(pairs, rtol: float) -> list[str]:
    """Where the answers of ``(case, system)`` pairs differ from the problem's as
    written, in words (:func:`differences`).

    The programs the group compiled are dropped after it: other groups use few of
    them, and kept to the end of the module they fill a worker's memory."""
    try:
        return [f"{name} on {system.name}: {difference}" for name, system in pairs
                for difference in differences(answer(name, DAY), answer(name, system), CASES[name].rtol or rtol)]
    finally:
        release_compiled_programs()


def registries() -> dict[str, tuple[list, dict, list]]:
    """For another clock, for other amount units and for the other temperature
    scale: the cases, the tests elsewhere by name, and the names listed with a reason."""
    def names(*reasons):
        return [n for why in reasons for listed in why.values() for n in listed.split()]

    cases = list(CASES.values())
    return {
        "clock": (cases, ELSEWHERE, names(REASONS, NO_TIME)),
        "amounts": ([c for c in cases if c.amounts], AMOUNTS_ELSEWHERE,
                    names(REASONS, AMOUNTS_REASONS)),
        "temperature": ([c for c in cases if c.celsius], TEMPERATURE_ELSEWHERE,
                        names(REASONS, TEMPERATURE_REASONS)),
    }


def _labelled(figure: str) -> list[str]:
    """The names of the numbers a unit's name is given for: ``load_unit`` for
    ``load``; ``.../unit`` for the figures beside it."""
    if figure.endswith("_unit"):
        return [figure.removesuffix("_unit")]
    if figure.endswith("/unit"):
        return [figure.removesuffix("unit") + n for n in ("mean", "max", "value", "margin")]
    return []


def differences(expected: dict, got: dict, rtol: float) -> list[str]:
    """What two answers to a case disagree on, in words: a number by more than
    ``rtol`` of the figure's largest value.

    A number with a unit's name beside it is compared after converting it by that
    name with the library's reader, so a right number with a wrong name differs,
    as a wrong number does."""
    if expected.keys() != got.keys():
        return [f"figures {sorted(set(expected) ^ set(got))} are in one answer only"]
    got, found = dict(got), []
    for figure, unit in expected.items():
        numbers = [n for n in _labelled(figure) if n in got]
        if not numbers or got[figure] == unit:
            continue
        factor = conversion_factor(got[figure], unit)
        if factor is None:
            found.append(f"{figure}: {unit} and {got[figure]}")
            continue
        got[figure] = unit
        for n in numbers:
            got[n] = np.asarray(got[n], dtype=float) * factor
    for figure, a in expected.items():
        b = got[figure]
        if isinstance(a, (str, bool, type(None))):
            same = a == b
        else:
            a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
            size = np.max(np.abs(np.nan_to_num(a)), initial=0.0)
            same = a.shape == b.shape and np.allclose(b, a, rtol=0, atol=rtol * size, equal_nan=True)
        if not same:
            found.append(f"{figure}: {a} and {b}")
    return found


#: The absolute tolerance is left to the library, which scales it to the model's
#: concentrations: a number given here would be tighter in smaller units.
TIGHT = aquakin.SolverSettings(rtol=1e-9)


def _start_state(s: UnitSystem):
    return jnp.asarray(s.state(START))


def _span(s: UnitSystem):
    return (0.0, float(s.times(DAYS[-1])))


def _batch(s: UnitSystem):
    return _built_batch(s.written)


@cache
def _built_batch(s: UnitSystem):
    return aquakin.BatchReactor(s.model, s.conditions, settings=TIGHT)


# --- the reactors --------------------------------------------------------------


@case("BatchReactor.solve", "BatchSolution.final", group="batch", fast=("hour_call", "hour_model", "celsius_cod"))
def batch(s):
    sol = _batch(s).solve(_start_state(s), _span(s), t_eval=jnp.asarray(s.times(DAYS)), params=s.params(),
                          **s.in_unit)
    return {"C": s.read(sol.C), "t": np.asarray(sol.t) / s.per_day,
            "final": s.read([sol.final["S"]])}


@case("PlugFlowReactor.solve", native=True)
def plug_flow(s):
    r = aquakin.PlugFlowReactor(s.model, s.conditions, 6, length=12.0, velocity=s.rate(15.0),
                                settings=TIGHT)
    sol = r.solve(_start_state(s), params=s.params())
    return {"C": s.read(sol.C), "x": sol.x}


def _pulse(s):
    """An inlet written in the time of the call: S steps up at 0.3 d."""
    k = s.write({"S": 1.0, "NH": 4.0, "X": 3.0})
    return {**k, "S": f"{k['S']!r}*(20 + 15*step(t - {0.3 * s.per_day!r}))"}


@case("DispersedFlowReactor.solve")
def dispersed_flow(s):
    r = aquakin.DispersedFlowReactor(
        s.model, s.conditions, aquakin.AxialGeometry(12.0, 8), velocity=s.rate(15.0),
        dispersion=s.rate(9.0), settings=TIGHT)
    sol = r.solve(_start_state(s), _span(s), t_eval=jnp.asarray(s.times(DAYS)), inlet=_pulse(s),
                  params=s.params(), **s.in_unit)
    return {"C": s.read(sol.C)}


def _own_inlet(s, reactor):
    """``reactor``, whose own inlet is :func:`_pulse`, solved at native times: its
    inlet is on the clock :meth:`with_inlet_clock` names."""
    sol = reactor.with_inlet_clock(s.call_unit or s.model_unit).solve(
        _start_state(s), (0.0, float(s.native(DAYS[-1]))), t_eval=jnp.asarray(s.native(DAYS)), params=s.params())
    return {"C": s.read(sol.C)}


@case("DispersedFlowReactor.with_inlet_clock")
def dispersed_flow_with_its_own_inlet(s):
    return _own_inlet(s, aquakin.DispersedFlowReactor(
        s.model, s.conditions, aquakin.AxialGeometry(12.0, 8), velocity=s.rate(15.0),
        dispersion=s.rate(9.0), inlet=_pulse(s), settings=TIGHT))


@case("TanksInSeries.with_inlet_clock", fast=("hour_call",))
def tanks_in_series_with_their_own_inlet(s):
    return _own_inlet(s, _tanks(s, _pulse(s)))


def _tanks(s, inlet=None):
    return aquakin.TanksInSeries(s.model, s.conditions, n_tanks=2, residence_time=float(s.native(0.6)),
                                 inlet=inlet, settings=TIGHT)


@case("TanksInSeries.solve", fast=("hour_call", "hour_model"))
def tanks_in_series(s):
    sol = _tanks(s).solve(_start_state(s), _span(s), t_eval=jnp.asarray(s.times(DAYS)), inlet=_pulse(s),
                          params=s.params(), **s.in_unit)
    return {"C": s.read(sol.C)}


@case("TanksInSeries.steady_state", "DispersedFlowReactor.steady_state", native=True)
def tanks_steady_state(s):
    inlet = s.write({"S": 25.0, "NH": 4.0, "X": 3.0})
    return {"C": s.read(_tanks(s).steady_state(inlet, params=s.params()).C)}


@cache
def _biofilm(s: UnitSystem):
    """A film fed to its bulk liquid, its solids attaching, detaching and held under
    a density. Its transport settings are per day whatever the model's clock is."""
    return aquakin.BiofilmReactor(
        s.model, s.conditions, n_layers=3, thickness=2e-4, area_per_volume=300.0,
        diffusivity=1e-4, boundary_layer=1e-4, boundary_diffusivity=1.5e-4,
        fixed_mask=np.zeros(3, bool), max_density=s.state([1e12, 1e12, 5e3]), k_att=0.5, k_det=0.3,
        feed=s.state([60.0, 8.0, 2.0]), dilution_rate=4.0, settings=TIGHT)


@case("BiofilmReactor.solve", "BiofilmReactor.solve_sensitivity", "BiofilmReactor.steady_state")
def biofilm(s):
    r, params = _biofilm(s), s.params()
    span, at = (0.0, float(s.native(1.5))), jnp.asarray(s.native(DAYS))
    sol, S = r.solve_sensitivity(_start_state(s), span, at, params=params, sens_params=FREE)
    steady = r.steady_state(_start_state(s), params=params, warmup=float(s.native(5.0)), rtol=1e-10)
    assert bool(steady.converged)
    solved = r.solve(_start_state(s), _span(s), jnp.asarray(s.times(DAYS)), params=params, **s.in_unit)
    return {"profile": s.read(solved.profile), "t": np.asarray(solved.t) / s.per_day,
            "with sensitivity": s.read(sol.C), "steady": s.read(steady.profile),
            # Per unit of a rate per day.
            "S": s.read(np.moveaxis(np.asarray(S), 1, -1)) / s.native_per_day}


@case("ParticleTrackReactor.solve", "integrate_ensemble", native=True)
def particle_track(s):
    track = aquakin.Track(t=jnp.asarray(s.native([0.0, 0.5, 1.2])),
                          fields={"T": jnp.asarray(s.temperature(np.array([285.15, 290.15, 287.15])))})
    one = aquakin.ParticleTrackReactor(s.model, track, n_save=4, settings=TIGHT)
    many = aquakin.integrate_ensemble(s.model, {0: track}, lambda _i: _start_state(s), s.params(), n_save=4,
                                      settings=TIGHT)
    return {"C": s.read(one.solve(_start_state(s), params=s.params()).C),
            "ensemble": s.read(many[0].C)}


@case("CFDReactor.step", native=True)
def cfd_step(s):
    r = aquakin.CFDReactor(s.model, settings=TIGHT)
    C = s.state([START, (5.0, 1.0, 40.0)])
    out = r.step(C, {"T": s.temperature(np.array([285.15, 291.15]))}, float(s.native(0.4)), params=s.params())
    return {"C": s.read(out)}


# --- sensitivities -------------------------------------------------------------


@case("BatchReactor.solve_sensitivity", "forward_sensitivity", native=True, group="batch")
def forward_sensitivities(s):
    kw = dict(params=s.params(), sens_params=FREE, t_span=(0.0, float(s.native(1.5))),
              t_eval=jnp.asarray(s.native(DAYS)))
    _sol, S = _batch(s).solve_sensitivity(_start_state(s), **kw)
    result = aquakin.forward_sensitivity(_batch(s), _start_state(s), **kw)
    # Per unit of a rate per day.
    return {name: s.read(np.moveaxis(np.asarray(x), 1, -1)) / s.native_per_day
            for name, x in (("S", S), ("result", result.S))}


@case("sensitivity")
def scalar_sensitivity(s):
    result = aquakin.sensitivity(
        _batch(s), _start_state(s), s.params(), lambda sol: sol.C_named("S")[-1], t_span=_span(s),
        t_eval=jnp.asarray(s.times(DAYS)), solve_kwargs=dict(s.in_unit))
    grad = np.asarray(result.doutput_dparams)
    names = list(result.parameter_names)
    S = float(s.state([1.0])[0])  # both S and K_S are COD, so their ratio has no unit
    return {"output": result.output / S,
            "grad": [grad[names.index(n)] / s.native_per_day / S for n in FREE],
            "K_S": grad[names.index("growth.K_S")], "T": result.doutput_dconditions["T"] / S}


# --- a fit and what is read from it ---------------------------------------------

#: Measurement errors of S and NH, and the fixed noise of the data (g/m3). A study
#: that reads a data table takes them in the units of its headings, which are these;
#: any other call, in the model's (:func:`_sigma`).
SIGMA = (0.4, 0.08)
OBSERVED = ["S", "NH"]


def _data(s: UnitSystem):
    """The data of every fit, in the model's units."""
    return s.state(_measured())


def _sigma(s: UnitSystem):
    return s.state(SIGMA)


@cache
def _measured():
    """S and NH of the run at the true rates, with a fixed error, computed once
    on the problem as written."""
    clean = np.asarray(batch(DAY)["C"])[:, :2]
    return clean + np.random.default_rng(3).normal(size=clean.shape) * SIGMA


def _nll_data(s: UnitSystem) -> dict:
    return dict(observed_species=OBSERVED, loss="nll", sigma=_sigma(s))


def _nll_shift(s: UnitSystem) -> float:
    """What a change of the data's units adds to a negative log-likelihood: the
    log of each datum's factor, from its noise."""
    return len(DAYS) * float(np.sum(np.log(s.state([1.0, 1.0]))))


@cache
def _fit(s: UnitSystem):
    # Gauss-Newton: it finds the optimum whatever constant the data's units add to
    # the loss, where L-BFGS-B's test of the loss stops a few 1e-8 apart.
    return aquakin.calibrate(
        _batch(s), _start_state(s), _data(s), s.times(DAYS), FREE, initial_params=s.params(1.5, 0.3),
        laplace=True, optimizer=aquakin.OptimizerConfig(method="gauss_newton", tol=1e-13), **_nll_data(s), **s.in_unit)


def _fitted(s, fit):
    return {
        "rates": [s.per_day_of(fit.params_named[n]) for n in FREE],
        "std": [s.per_day_of(fit.params_named_std[n]) for n in FREE],
        "loss": fit.loss - _nll_shift(s),
        "log_likelihood": fit.log_likelihood + _nll_shift(s),
    }


@case("calibrate", "aic", "aicc", "bic", "CalibrationResult.intervals", group="fits", fast=("hour_call", "celsius_cod"))
def fit(s):
    f = _fit(s)
    intervals = f.intervals(0.9)
    criteria = {"aic": aquakin.aic(f), "aicc": aquakin.aicc(f), "bic": aquakin.bic(f)}
    return {**_fitted(s, f), "intervals": [s.per_day_of(intervals[n]) for n in FREE],
            **{k: v - 2.0 * _nll_shift(s) for k, v in criteria.items()}}


@case("CalibrationResult.posterior_draws", "CalibrationResult.save", "load_calibration", group="fits", fast=("hour_call", "celsius_cod"))
def posterior_draws_of_a_saved_fit(s, folder=None):
    with tempfile.TemporaryDirectory() as tmp:
        _fit(s).save(Path(tmp) / "fit")
        loaded = aquakin.load_calibration(Path(tmp) / "fit")
    idx = [s.model.param_index[n] for n in FREE]
    draws = np.asarray(loaded.posterior_draws(s.model, 20, seed=1))[:, idx]
    return {**_fitted(s, loaded), "draws": s.per_day_of(draws)}


@case("CalibrationResult.predictive_band", group="fits", fast=("hour_call", "celsius_cod"))
def band_of_a_fit(s):
    """The band of the fit's draws, from another start, at the times the fit was given."""
    band = _fit(s).predictive_band(
        _batch(s), jnp.asarray(s.state([20.0, 6.0, 8.0])), s.times(DAYS), n_draw=20, seed=1)
    return {"t": band.t / s.per_day, "n_valid": band.n_valid,
            **{k: s.read(getattr(band, k)) for k in ("median", "lo", "hi")}}


@case("identifiability", "design_criterion", group="fits", fast=("hour_call", "celsius_cod"))
def identifiability_of_a_fit(s):
    r = aquakin.identifiability(_fit(s))
    return {"eigenvalues": r.eigenvalues, "correlation": r.correlation,
            "relative_std": [r.relative_std[n] for n in FREE],
            "std": [s.per_day_of(r.std[n]) for n in FREE],
            # log det F for rates per day.
            "D": aquakin.design_criterion(r.matrix / s.native_per_day**2, "D")}


@case("profile_likelihood", native=True, fast=("hour_model",))
def profile(s):
    p = aquakin.profile_likelihood(
        _batch(s), _start_state(s), _data(s), s.native(DAYS), FREE, profile_param=FREE[0],
        grid=np.asarray([s.rate(v) for v in (1.6, 2.0, 2.4)]),
        initial_params=s.params(*TRUE), **_nll_data(s))
    return {"loss": np.asarray(p.loss) - _nll_shift(s), "mle": s.per_day_of(p.mle),
            "ci": [np.nan if c is None else s.per_day_of(c) for c in p.ci]}


# --- information and design -----------------------------------------------------


def _experiment(s, days=DAYS, start=START):
    return aquakin.Experiment(C0=jnp.asarray(s.state(start)), t_obs=s.times(days), sigma=_sigma(s),
                              observed_species=OBSERVED, **s.in_unit)


@case("fisher_information", "FisherInformation.std", "FisherInformation.covariance",
      "FisherInformation.physical", "FisherInformation.relative_std", group="information", fast=("hour_call", "celsius_cod"))
def fisher(s):
    fim = aquakin.fisher_information(_batch(s), _experiment(s), FREE, params=s.params())
    return {"matrix": fim.matrix / s.native_per_day**2, "std": [s.per_day_of(fim.std()[n]) for n in FREE],
            "relative": [fim.relative_std()[n] for n in FREE],
            "covariance": np.asarray(fim.covariance()) * s.native_per_day**2,
            "physical": np.asarray(fim.physical()) / s.native_per_day**2}


@case("rank_experiments", group="information")
def ranked_experiments(s):
    candidates = [_experiment(s, DAYS * f) for f in (0.2, 0.6, 1.0)]
    ranked = aquakin.rank_experiments(_batch(s), candidates, FREE, params=s.params())
    # log det F for rates per day.
    unit = 2.0 * len(FREE) * np.log(s.native_per_day)
    return {"order": [c.index for c in ranked], "value": [c.value - unit for c in ranked]}


@case("optimize_experiment")
def optimized_experiment(s):
    """The best sampling times by the D criterion, compared by the value they reach,
    log det F for rates per day: at an optimum it fixes the times only loosely. This
    problem has one optimum; that a unit does not choose between two is tested in
    ``integration/test_experiment_design.py``."""
    found = aquakin.optimize_experiment(
        _batch(s), _experiment(s, DAYS), FREE, params=s.params(),
        time_bounds=(float(s.times(0.05)), float(s.times(3.0))), min_spacing=float(s.times(0.05)))
    return {"value": found.value - 2.0 * len(FREE) * np.log(s.native_per_day)}


@case("BatchReactor.solve (events)", "solve_with_events", group="batch", fast=("hour_call",))
def batch_events(s):
    """A dose at a time, and one each time S falls through a level."""
    S, NH, _X = s.state([1.0, 1.0, 1.0])
    dose = aquakin.Event(at_times=[float(s.times(0.2))], apply=lambda t, C, p: C.at[1].add(3.0 * NH))
    refill = aquakin.Event(cond_fn=lambda t, C, p: C[0] - 15.0 * S, direction=-1, name="refill",
                           apply=lambda t, C, p: C.at[0].add(12.0 * S))
    sol = _batch(s).solve(_start_state(s), _span(s), t_eval=jnp.asarray(s.times(DAYS)), params=s.params(),
                          events=[dose, refill], **s.in_unit)
    return {"C": s.read(sol.C), "log": [float(t) / s.per_day for t, _name in sol.events_log]}


@case("CompiledModel.dCdt", "CompiledModel.rates", native=True, group="batch", fast=("hour_model",))
def reaction_term(s):
    fields = s.conditions.fields
    return {"dCdt": s.read(s.per_day_of(s.model.dCdt(_start_state(s), s.params(), fields, 0))),
            # Each rate is in the unit of its species: X, X and NH.
            "rates": s.per_day_of(s.model.rates(_start_state(s), s.params(), fields, 0))
            / s.state([1.0, 1.0, 1.0])[[2, 2, 1]]}


@case("time_average", "t10_from_rtd", "fit_dispersion", "fit_tanks_in_series", group="batch", fast=("hour_call",), amounts=(), celsius=False)
def residence_times(s):
    """Read from a tracer curve whose times are in the call's unit."""
    days = np.linspace(0.0, 4.0, 400)
    tau = 1.0 / 3.0
    curve = days**2 * np.exp(-days / tau) / (2.0 * tau**3)  # three tanks in series, 1 d
    t = jnp.asarray(s.times(days))
    return {"t10": aquakin.t10_from_rtd(t, curve) / s.per_day,
            "average": aquakin.time_average(jnp.asarray(curve), t),
            "dispersion": aquakin.fit_dispersion(t, curve),
            "tanks": aquakin.fit_tanks_in_series(t, curve)}


@case("fit", amounts=())
def deprecated_fit(s):
    """Its loss is not weighted, so it is in the data's units squared, and in mixed
    units each species weighs by its unit: no amount system applies."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # what the case is about
        f = aquakin.fit(_batch(s), _start_state(s), _data(s), s.times(DAYS), FREE,
                        initial_params=s.params(1.8, 0.35), observed_species=OBSERVED, **s.in_unit)
    return {"loss": f.loss}


@case("sample_posterior")
def posterior(s):
    draws = aquakin.sample_posterior(
        _fit(s), _batch(s), config=aquakin.SamplerConfig(n_chains=2, n_warmup=100, n_draws=100, seed=2))
    return {"mean": [s.per_day_of(np.mean(draws.params_named[n])) for n in FREE],
            "std": [s.per_day_of(np.std(draws.params_named[n])) for n in FREE]}


@cache
def _rival(s: UnitSystem):
    """The same experiment on a model with another saturation constant, fitted."""
    data = copy.deepcopy(s.model_data)
    data["model"]["name"] = "rival"
    data["reactions"][0]["parameters"]["K_S"]["value"] *= 5.0
    model = compiled(data)
    reactor = aquakin.BatchReactor(model, s.conditions, settings=TIGHT)
    fitted = aquakin.calibrate(
        reactor, _start_state(s), _data(s), s.times(DAYS), FREE, laplace=True,
        initial_params=model.parameter_values(dict(zip(FREE, (s.rate(4.0), s.rate(0.4)), strict=True))),
        optimizer=aquakin.OptimizerConfig(method="gauss_newton", tol=1e-13), **_nll_data(s), **s.in_unit)
    return reactor, fitted


@case("rank_discrimination", "optimize_discrimination")
def discrimination(s):
    mine, rival = (_batch(s), _fit(s)), _rival(s)
    candidates = [_experiment(s, DAYS * f) for f in (0.3, 1.0)]
    ranked = aquakin.rank_discrimination(mine, rival, candidates)
    best = aquakin.optimize_discrimination(
        mine, rival, _experiment(s, (0.3, 0.9)),
        design=aquakin.DesignConfig(time_bounds=(float(s.times(0.05)), float(s.times(2.0))),
                                    min_spacing=float(s.times(0.1))))
    return {"order": [c.index for c in ranked], "value": [c.value for c in ranked],
            "times": np.asarray(best.experiments[0].t_obs) / s.per_day, "best": best.value}


@case("compare_models")
def compared_models(s):
    one = aquakin.calibrate(_batch(s), _start_state(s), _data(s), s.times(DAYS), FREE[:1],
                            initial_params=s.params(1.5, TRUE[1]), laplace=True, **_nll_data(s), **s.in_unit)
    table = aquakin.compare_models({"two": _fit(s), "one": one})
    return {"delta": [table.delta[n] for n in ("two", "one")]}


# --- a plant of one tank --------------------------------------------------------

TANK = [PlantObservable("tank.out", tuple(OBSERVED))]


def _feed_to(s, plant, model, port, Q, feed):
    """``feed`` (g/m3) at ``Q`` m3/d, its flow in the model's unit."""
    plant.add_influent("feed", model.influent(s.write(feed, model), Q=s.rate(Q), **s.feed_temperature), to=port)


def _tank(s: UnitSystem):
    return _built_tank(s.written)


@cache
def _built_tank(s: UnitSystem):
    p = Plant("one_tank", time_unit=s.clock)
    p.add_unit(CSTRUnit("tank", s.model, volume=40.0, input_port_names=["inlet"],
                        conditions={"T": s.temperature(T_RUN)}))
    _feed_to(s, p, s.model, "tank.inlet", 100.0, {"S": 60.0, "NH": 8.0, "X": 2.0})
    return p


_SOLVE = dict(rtol=1e-9)


def _plant_params(s, mu=TRUE[0], b=TRUE[1]):
    prefix = s.model.name
    return _tank(s).parameter_values({f"{prefix}.{n}": s.rate(v) for n, v in zip(FREE, (mu, b), strict=True)})


def _names(s):
    return [f"{s.model.name}.{n}" for n in FREE]


def _window(s):
    return dict(t_span=(0.0, float(s.plant_times(DAYS[-1]))), t_eval=jnp.asarray(s.plant_times(DAYS)))


@cache
def _measured_in_the_tank(started: bool) -> np.ndarray:
    """S and NH in the tank at the true rates, with a fixed error, in g/m3: from
    :data:`START`, or from the state a study starts in."""
    y0 = _start_state(DAY) if started else None
    sol = _tank(DAY).solve(**_window(DAY), params=_plant_params(DAY), y0=y0, **_SOLVE)
    clean = np.stack([np.asarray(sol.C_named("tank", n)) for n in OBSERVED], axis=1)
    return clean + np.random.default_rng(3).normal(size=clean.shape) * SIGMA


def _finite(std) -> list:
    """Standard deviations, which are NaN for a rate a fit left on its bound: two
    systems would agree on it whatever they made of the units."""
    assert np.all(np.isfinite(std)), std
    return std


def _outlet(sol):
    return sol.C_named("tank", "S")


@case("Plant.solve", "Plant.stream", "PlantSolution.final_named", plant=True, group="one_tank", fast=("hour_call", "hour_plant", "celsius_cod"))
def plant_solve(s):
    sol = _tank(s).solve(**_window(s), params=_plant_params(s), **_SOLVE, **s.in_unit)
    out = _tank(s).stream(sol, "tank.out")
    return {"C": s.read(out.C), "Q": np.asarray(out.Q) * s.plant_per_day, "T": out.T,
            "t": np.asarray(sol.t) / float(s.plant_times(1.0))}


@case("Plant.compile", plant=True, group="one_tank", fast=("hour_plant",))
def plant_compiled(s):
    compiled = _tank(s).compile()
    sol = compiled.solve(**_window(s), params=_plant_params(s), **_SOLVE, **s.in_unit)
    out = compiled.stream(sol, "tank.out")
    return {"C": s.read(out.C), "Q": np.asarray(out.Q) * s.plant_per_day,
            "t": np.asarray(sol.t) / float(s.plant_times(1.0)),
            "steady": s.read(compiled.steady_state(_plant_params(s), tol=1e-10).state)}


@case("Plant.steady_state", "Plant.run_to_steady_state", "solve_steady_state", native=True, plant=True, group="one_tank", fast=("hour_plant",))
def plant_steady_state(s):
    p = _tank(s)
    return {"ptc": s.read(p.steady_state(_plant_params(s), tol=1e-10).state),
            "forward": s.read(p.run_to_steady_state(_plant_params(s), tol=1e-9).state)}


@case("Plant.solve_sensitivity", plant=True, group="one_tank")
def plant_sensitivity(s):
    _t, _y, S = _tank(s).solve_sensitivity(
        _plant_params(s), _names(s), settings=PlantSensitivitySettings(**_SOLVE),
        **_window(s), **s.in_unit)
    return {"S": s.read(np.moveaxis(np.asarray(S), 1, -1)) / s.native_per_day}


@case("Plant.dynamic_sensitivity", plant=True)
def plant_output_sensitivity(s):
    D = _tank(s).dynamic_sensitivity(_plant_params(s), output_fn=_outlet, wrt=_names(s),
                                     mode="reverse", **_SOLVE, **_window(s), **s.in_unit)
    return {"D": np.asarray(D) / s.native_per_day / s.state([1.0])[0]}


@case("Plant.steady_state_sensitivity", native=True, plant=True, group="one_tank")
def plant_steady_sensitivity(s):
    S = _tank(s).steady_state_sensitivity(_plant_params(s), wrt=_names(s), tol=1e-10)
    return {"S": s.read(np.asarray(S).T) / s.native_per_day}


@case("Plant.adjoint_trajectory", plant=True)
def plant_adjoint_trajectory(s):
    a = _tank(s).adjoint_trajectory(("tank", "S"), params=_plant_params(s), **_window(s), **_SOLVE,
                                    **s.in_unit)
    idx = [_tank(s).parameter_index(n) for n in _names(s)]
    S = s.state([1.0])[0]
    return {"states": s.read(a.states),
            "lam": np.asarray(a.lam) * s.state([1.0, 1.0, 1.0]) / S,
            "grad": np.asarray(a.params_grad)[..., idx] / s.native_per_day / S}


@case("Plant.calibrate", "calibrate_plant", plant=True)
def plant_fit(s):
    f = _tank(s).calibrate(
        s.state(_measured_in_the_tank(True)), s.plant_times(DAYS), _names(s), observables=TANK, loss="nll", sigma=_sigma(s),
        laplace=True, t_span=_window(s)["t_span"], params=_plant_params(s, 1.5, 0.3),
        y0=_start_state(s), optimizer=aquakin.OptimizerConfig(method="gauss_newton", tol=1e-13),
        integrator=aquakin.IntegratorConfig(**_SOLVE), **s.in_unit)
    return {"rates": [s.per_day_of(f.params_named[n]) for n in _names(s)],
            "std": _finite([s.per_day_of(f.params_named_std[n]) for n in _names(s)]),
            "loss": f.loss - _nll_shift(s)}


@case("plant_profile_likelihood", plant=True)
def plant_profile(s):
    p = plant_profile_likelihood(
        _tank(s), s.state(_measured_in_the_tank(True)), s.plant_times(DAYS), _names(s),
        profile_param=_names(s)[0], grid=np.asarray([s.rate(v) for v in (1.0, 2.0, 3.0)]),
        observables=TANK, sigma=_sigma(s),
        t_span=_window(s)["t_span"], params=_plant_params(s), y0=_start_state(s),
        optimizer=aquakin.OptimizerConfig(method="gauss_newton", tol=1e-13),
        integrator=aquakin.IntegratorConfig(**_SOLVE), **s.in_unit)
    return {"loss": np.asarray(p.loss) - _nll_shift(s), "mle": s.per_day_of(p.mle),
            "ci": [s.per_day_of(c) for c in p.ci]}


@case("plant_fisher_information", "plant_rank_sensor_sets", plant=True, group="one_tank")
def plant_information(s):
    kw = dict(params=_plant_params(s), sensitivity_options=dict(_SOLVE), **s.in_unit)
    fim = plant_fisher_information(_tank(s), TANK, s.plant_times(DAYS), _names(s),
                                   sigma=_sigma(s), **kw)
    sets = [SensorSet([PlantObservable("tank.out", (sp,))], sigma=v, name=sp)
            for sp, v in zip(OBSERVED, _sigma(s), strict=True)]
    ranked = plant_rank_sensor_sets(_tank(s), sets, s.plant_times(DAYS), _names(s), **kw)
    unit = 2.0 * len(FREE) * np.log(s.native_per_day)
    return {"matrix": fim.matrix / s.native_per_day**2, "order": [c.index for c in ranked],
            "value": [c.value - unit for c in ranked]}


@case("Plant.solve (events)", plant=True, group="one_tank")
def plant_events(s):
    dose = aquakin.Event(at_times=[float(s.plant_times(0.2))], name="dose",
                         apply=lambda t, y, p: y.at[1].add(3.0 * s.state([1.0, 1.0])[1]))
    sol = _tank(s).solve(**_window(s), params=_plant_params(s), events=[dose], **_SOLVE, **s.in_unit)
    return {"C": s.read(sol.state)}


def _ranges(s):
    return jnp.asarray([[s.rate(0.8 * v), s.rate(1.2 * v)] for v in TRUE])


@case("Plant.dynamic_dgsm", "Plant.steady_state_dgsm", native=True, plant=True)
def plant_screens(s):
    window = dict(t_span=(0.0, float(s.plant_native(1.5))), t_eval=jnp.asarray(s.plant_native(DAYS)))
    kw = dict(wrt=_names(s), n_samples=8, seed=1)
    moving = _tank(s).dynamic_dgsm(_ranges(s), output_fn=lambda sol: _outlet(sol)[-1:], **window, **_SOLVE, **kw)
    steady = _tank(s).steady_state_dgsm(_ranges(s), output_fn=lambda y: y[:1], tol=1e-12, **kw)
    return {"moving": moving.sobol_total_bound, "steady": steady.sobol_total_bound}


@case("storage_report", plant=True, amounts=(), celsius=False)
def storage_volume(s):
    """A batch reactor fed from a holding volume that overflows at first."""
    clock = s.written
    p = Plant("batch_fed", time_unit=clock.clock)
    phases = [SBRPhase(name, float(clock.plant_native(d)), **kw) for name, d, kw in (
        ("fill", 0.1, {"feed": True}), ("react", 0.2, {}), ("settle", 0.05, {"settle": True}),
        ("decant", 0.05, {"decant": True}))]
    settling = InterfaceSettling(clock.plant_rate(40.0), area=10.0, remix_rate=clock.plant_rate(600.0))
    p.add_unit(SBRUnit("sbr", clock.model, phases, full_volume=30.0, feed_flow=clock.plant_rate(150.0),
                       decant_flow=clock.plant_rate(300.0), settling=settling, conditions={"T": clock.temperature(T_RUN)},
                       feed="storage", storage_volume=12.0))
    _feed_to(clock, p, clock.model, "sbr.feed", 60.0, {"S": 60.0, "NH": 8.0, "X": 2.0})
    days = np.linspace(0.0, 1.2, 25)
    sol = p.solve((0.0, float(s.plant_times(1.2))), t_eval=jnp.asarray(s.plant_times(days)),
                  rtol=1e-10, **s.in_unit)
    r = storage_report(p, sol, "sbr")
    flows = {k: getattr(r, k) * s.plant_per_day for k in ("inflow", "draw", "overflow", "shortfall")}
    return {"level": r.level, "t": np.asarray(r.t) / s.plant_per_day, **flows,
            "overflow_volume": r.overflow_volume, "shortfall_volume": r.shortfall_volume}


# --- a plant of activated sludge, and what is read from its solve ------------------


def _sludge(s: UnitSystem):
    return _built_sludge(s.written)


@cache
def _built_sludge(s: UnitSystem):
    """An aerated ASM1 tank with a clarifier returning and wasting sludge, its
    influent stepping up at half a day. The feed carries no temperature, so the
    tank reads its own (the one-tank plant reads its feed's)."""
    m, settled = s.asm1, s.asm1_of_streams
    p = Plant("sludge", time_unit=s.clock)
    p.add_unit(CSTRUnit("r1", m, volume=300.0, input_port_names=["inlet", "ras"],
                        conditions={"T": s.temperature(T_RUN)},
                        aeration=aquakin.Aeration(kla=s.plant_rate(180.0), temperature_correction=True,
                                                  do_sat=s.write({"SO": 9.0}, m)["SO"])))
    p.add_unit(IdealClarifier("clar", model=settled,
                              particulate_species=list(particulate_species(settled)),
                              underflow_Q=s.plant_rate(220.0), capture_efficiency=0.98))
    p.add_unit(aquakin.RatioSplitter("ras", settled, output_port_ratios={"back": 0.93, "waste": 0.07}))
    p.connect("r1", "clar.inlet")
    p.connect("clar.underflow", "ras")
    p.connect("ras.back", "r1.ras")
    q = f"500 + 150*step(t - {0.5 * s.native_per_day!r})"
    p.add_influent("feed", InfluentExpression(
        settled, Q=f"({q})/{s.native_per_day!r}",
        composition=s.write({"SI": 30.0, "SS": 70.0, "XS": 180.0, "XI": 50.0, "XB_H": 28.0,
                             "SNH": 32.0, "SND": 7.0, "XND": 10.0, "SALK": 7.0}, settled)), to="r1.inlet")
    p.register_stream("effluent", "clar.overflow")
    p.register_stream("wastage", "ras.waste")
    return p


#: Times of the sludge plant's runs, in days.
SLUDGE_DAYS = np.linspace(0.0, 1.5, 13)


@cache
def _sludge_run(s: UnitSystem):
    days = s.plant_times(SLUDGE_DAYS)
    return _sludge(s).solve(t_span=(0.0, float(days[-1])), t_eval=jnp.asarray(days), rtol=1e-8,
                            balance=True, **s.in_unit)


def _numbers(value, prefix=""):
    """Every number of nested plain data by its path, and every string beside
    one, so that a figure and its unit's name are compared together."""
    if isinstance(value, dict):
        return {k: v for key, item in value.items() for k, v in _numbers(item, f"{prefix}{key}/").items()}
    if isinstance(value, (list, tuple)):
        return {k: v for i, item in enumerate(value) for k, v in _numbers(item, f"{prefix}{i}/").items()}
    return {prefix.rstrip("/"): value}


@cache
def _evaluated(s: UnitSystem):
    settings = aquakin.EvaluationSettings(
        limits=[aquakin.Limit("effluent", "TKN", 20.0, basis="mean"),
                aquakin.Limit("effluent", "TKN", 12.0, basis="max", period=float(s.plant_times(0.5))),
                aquakin.Limit("effluent", "COD", 40.0, basis="load")],
        indices=True, cost_factors=aquakin.CostFactors(), grid_factor=0.3, do_saturation=9.0,
        window=(float(s.plant_times(0.25)), float(s.plant_times(1.5))))
    return _numbers(_sludge(s).evaluate(_sludge_run(s), settings=settings).as_dict())


#: What an evaluation gives only on a day clock, as its notes say.
_ENERGY = ("energy", "cost", "carbon", "indices/OCI")


@case("Plant.evaluate", "evaluate_plant", "PlantEvaluation.as_dict", "PlantEvaluation.compliant",
      plant=True, group="sludge_plant", fast=("hour_plant",), amounts=("smaller", "mixed_plant"))
def evaluation(s):
    return {k: v for k, v in _evaluated(s).items()
             if not k.startswith(("window", "time_unit", "notes", "compliance", *_ENERGY,
                                  *(f"units/{part}" for part in _ENERGY)))}


@case("check_limit", plant=True, group="sludge_plant", fast=("hour_plant",), amounts=("smaller", "mixed_plant"))
def limits(s):
    found = {k: v for k, v in _evaluated(s).items() if k.startswith("compliance")}
    for k, v in found.items():
        if k.endswith(("period", "worst_start")) and v is not None:
            found[k] = v / float(s.plant_times(1.0))
    return found


@case("evaluate_plant (energy, cost and carbon)", "blower_energy", "pumping_energy", "mixing_energy",
      "operating_cost", "carbon_footprint", plant=True,
      day_plant="an evaluation leaves the energy out on another clock, and says so in its notes", group="sludge_plant", fast=("hour_call",), amounts=("smaller", "mixed_plant"))
def evaluation_energy(s):
    return {k: v for k, v in _evaluated(s).items() if k.startswith(_ENERGY)}


@case("sludge_metrics", "Plant.sludge_age", plant=True, group="sludge_plant", fast=("hour_plant",), amounts=("smaller", "mixed_plant"))
def sludge(s):
    ports = dict(effluent_port="clar.overflow", waste_port="ras.waste")
    m = aquakin.sludge_metrics(_sludge(s), _sludge_run(s), substrate="COD", **ports)
    return {**{k: v for k, v in vars(m).items() if isinstance(v, float)},
            "age": _sludge(s).sludge_age(_sludge_run(s), **ports).SRT}


@case("Plant.mass_balance", "mass_balance", "PlantSolution.boundary_flux", plant=True, group="sludge_plant", fast=("hour_plant",), amounts=("smaller", "mixed_plant"))
def balance(s):
    mb = _sludge(s).mass_balance(_sludge_run(s), components=("COD", "N"))
    return {f"{c}/{k}": getattr(mb[c], k) for c in ("COD", "N")
            for k in ("inflow", "outflow", "gas", "accumulation")}


@case("evaluate_bsm1", "effluent_averages", "effluent_quality_index", "aeration_energy", "StreamSeries.reading",
      "StreamSeries.load", plant=True, group="sludge_plant", fast=("hour_plant",), amounts=("smaller", "mixed_plant"))
def metric_functions(s):
    out = _sludge(s).stream(_sludge_run(s), "effluent")
    kla = np.linspace(100.0, 200.0, 13)[:, None]
    clock = {"time_unit": s.call_unit or s.clock}
    return {**aquakin.effluent_averages(out),
            **{f"reading/{n}": out.reading(n) for n in ("TSS", "COD", "BOD", "TKN", "NOx", "TN")},
            **{f"load/{n}": out.load(n) for n in ("TSS", "TKN")}, "EQI": aquakin.effluent_quality_index(out, time_unit=s.clock),
            "aeration": aquakin.aeration_energy(out.t, kla / _per(clock["time_unit"]),
                                                np.array([300.0]), 9.0, **clock)}


def _per(unit):
    return {"d": 1.0, "h": 24.0}[unit]


@case("PlantSolution.to_csv", "PlantSolution.save", "load_results", "StreamSeries.to_csv",
      "read_influent_csv", plant=True, group="sludge_plant", fast=("hour_plant",), amounts=("smaller", "mixed_plant"))
def result_files(s):
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        out = _sludge(s).stream(_sludge_run(s), "effluent")
        out.to_csv(folder / "effluent.csv")
        heads = (folder / "effluent.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
        rows = np.loadtxt(folder / "effluent.csv", delimiter=",", skiprows=1)
        found = {}
        for head, column in zip(heads, rows.T, strict=True):
            name, _, unit = head.rstrip("]").partition(" [")
            found[name], found[f"{name}_unit"] = column, unit
        feed = aquakin.read_influent_csv(folder / "effluent.csv", s.asm1_of_streams)
        found["Q read back"] = np.asarray(feed.Q) * s.native_per_day
        t, saved = _saved_and_read(s, folder)
        return {**found, "saved t": t, "saved SNH": saved}


def _saved_and_read(s, folder):
    """The saved run's times and its tank's ammonia, read back from its folder."""
    _sludge_run(s).save(folder / "saved")
    table = aquakin.load_results(folder / "saved").read("states/r1")
    return np.asarray(table["t"]) / float(s.plant_times(1.0)), (
        np.asarray(table["columns"]["r1.SNH"])
        * conversion_factor(table["units"]["r1.SNH"], "g_N/m3"))


@case("stream_chart", plant=True, group="sludge_plant", fast=("hour_plant",), amounts=("smaller", "mixed_plant"))
def chart(s):
    """The numbers a chart draws, converted by the units it labels them with."""
    spec = stream_chart(_sludge_run(s), "effluent", "Q")
    line = spec.series[0]
    ammonia = stream_chart(_sludge_run(s), "effluent", "SNH").series[0]
    return {"t": np.asarray(line.x) * conversion_factor(spec.x.unit, "d"),
            "Q": np.asarray(line.y) * conversion_factor(line.unit, "m3/d"),
            "SNH": ammonia.y, "SNH_unit": ammonia.unit,
            "axis and hover text agree": spec.y.unit == line.unit}


@case("Plant.to_spec", "Plant.from_spec", "Plant.derivative", plant=True, native=True, group="sludge_plant", fast=("hour_plant",), amounts=(), celsius=False)
def flowsheet(s):
    p = _sludge(UnitSystem("spec", plant_unit=s.clock))  # a spec names a shipped model
    with tempfile.TemporaryDirectory() as tmp:
        p.to_spec(Path(tmp) / "f.yaml")
        q = Plant.from_spec(Path(tmp) / "f.yaml")
        t = float(s.plant_native(0.7))
        # Read back, and as built: the file states every number's clock.
        return {name: np.asarray(x.derivative(x.initial_state(), t=t))
                * s.plant_per_day for name, x in (("read", q), ("built", p))}


@case("Plant.evaluate (held)", "sludge_metrics (held)", plant=True,
      day_plant="as evaluation_energy; the other figures are on an hour clock in evaluation", amounts=("smaller_cod",), fast=("celsius_cod",))
def held_state(s):
    """The figures of the activated-sludge plant held at its default state: they
    read a state and do not integrate one, so they hold in a model whose
    oxygen demands, numbers relating COD to O2, no longer fit its COD unit."""
    p = _sludge(s)
    sol = held_solution(p, 3)
    figures = _numbers(p.evaluate(sol).as_dict())
    m = aquakin.sludge_metrics(p, sol, substrate="COD", effluent_port="clar.overflow",
                               waste_port="ras.waste")
    held = p.mass_balance(sol, components=("COD", "N"))
    return {**{k: v for k, v in figures.items() if not k.startswith(("window", "notes", "indices"))},
            **{f"sludge {k}": v for k, v in vars(m).items() if isinstance(v, float)},
            **{f"{c} {k}": getattr(held[c], k) for c in ("COD", "N")
               for k in ("inflow", "outflow", "accumulation")}}


# --- studies of a project -------------------------------------------------------

_PROJECTS = tempfile.TemporaryDirectory(prefix="unit_cases_")


@cache
def _project(s: UnitSystem) -> Path:
    """A project of the one-tank plant, its model a file of the project."""
    folder = Path(_PROJECTS.name) / s.name
    (folder / "studies").mkdir(parents=True)
    file = folder / "model.yaml"
    file.write_text(yaml.safe_dump(s.model_data, sort_keys=False), encoding="utf-8")
    model = aquakin.load_model_from_file(file)
    p = Plant("one_tank", time_unit=s.clock)
    p.add_unit(CSTRUnit("tank", model, volume=40.0, input_port_names=["inlet"],
                        conditions={"T": s.temperature(T_RUN)}))
    _feed_to(s, p, model, "tank.inlet", 100.0, {"S": 60.0, "NH": 8.0, "X": 2.0})
    p.register_stream("effluent", "tank.out")
    p.to_spec(folder / "flowsheet.yaml")
    return folder


def _study(s, name, /, **settings) -> Path:
    """Run a study of the project; its results folder."""
    folder = _project(s) / "studies" / name
    folder.mkdir()
    data = settings.pop("table", None)
    if data is not None:
        head, t, measured = data
        rows = np.column_stack([t, measured])
        np.savetxt(folder / "data.csv", rows, delimiter=",", header=head, comments="")
    if s.call_unit is not None and settings["kind"] != "simulate":
        settings["time_unit"] = s.call_unit
    settings["integrator"] = dict(_SOLVE)
    (folder / "study.yaml").write_text(yaml.safe_dump({"study": settings}), encoding="utf-8")
    assert run_study(folder).state == "fresh"
    return folder / "results"


#: The data's columns state their units, whatever units the model is written in.
_HEADS = "t,{0}S [g_COD/m3],{0}NH [g_N/m3]"
_CHANNELS = [{"stream": "effluent", "channels": OBSERVED}]


def _start(s) -> dict:
    return {n: float(s.rate(v)) for n, v in zip(_names(s), (1.5, 0.3), strict=True)}


def _read_yaml(file: Path) -> dict:
    return yaml.safe_load(file.read_text(encoding="utf-8"))


@case("run_study (calibrate)", "study_results", plant=True, group="studies", fast=("hour_plant", "celsius_cod"),
      rtol=1e-4)
def study_calibrate(s):
    """A study fits by L-BFGS-B, which stops on the loss. Its constant changes with the
    data's units, so the fits stop about 1e-5 apart; Gauss-Newton (:func:`plant_fit`)
    finds the same optimum to 1e-7."""
    out = _study(s, "fit", kind="calibrate", free=_names(s), observables=_CHANNELS, data="data.csv",
                 sigma=list(SIGMA), laplace=True, use_priors=False, parameters=_start(s),
                 table=(_HEADS.format("effluent."), s.plant_times(DAYS), _measured_in_the_tank(False)))
    f = _read_yaml(out / "fit.yaml")
    return {"rates": [s.per_day_of(f["fitted"][n]) for n in _names(s)],
            "std": _finite([s.per_day_of(f["std"][n]) for n in _names(s)]), "loss": f["loss"] - _nll_shift(s)}


@case("run_study (fisher)", plant=True, group="studies")
def study_fisher(s):
    out = _study(s, "fisher", kind="fisher", free=_names(s), observables=_CHANNELS,
                 t_obs=s.plant_times(DAYS).tolist(), sigma=_sigma(s).tolist(), parameters=_start(s))
    std = _read_yaml(out / "summary.yaml")["std"]
    return {"std": [s.per_day_of(std[n]) for n in _names(s)]}


@case("run_study (simulate)", "read_results", "study_mass_balance", native=True, plant=True, group="studies")
def study_simulate(s):
    t = s.plant_native(DAYS)
    out = _study(s, "run", kind="simulate", streams=["effluent"], parameters=_start(s),
                 time={"t_span": [0.0, float(t[-1])], "t_eval": t.tolist()})
    table = read_results(out.parent, "streams")
    cols = {k.removeprefix("effluent."): np.asarray(v) for k, v in table["columns"].items()
            if k.startswith("effluent.")}  # the table holds the feed's too
    cols["Q"] = cols["Q"] * s.plant_per_day
    for n, f in zip(s.model.species, s.state([1.0, 1.0, 1.0]), strict=True):
        cols[n] = cols[n] / f
    return {"t": np.asarray(table["t"]) / s.plant_per_day, **cols}


@case("run_study (rank)", plant=True)
def study_rank(s):
    out = _study(s, "rank", kind="rank", free=_names(s), t_obs=s.plant_times(DAYS).tolist(),
                 parameters=_start(s),
                 candidates=[{"name": sp, "sigma": v, "observables": [{"stream": "effluent", "channels": [sp]}]}
                             for sp, v in zip(OBSERVED, _sigma(s).tolist(), strict=True)])
    rows = [line.split(",") for line in (out / "ranking.csv").read_text(encoding="utf-8").splitlines()]
    at = rows[0].index("D")
    # log det F for rates per day.
    unit = 2.0 * len(FREE) * np.log(s.native_per_day)
    return {"order": ",".join(r[rows[0].index("candidate")] for r in rows[1:]),
            "value": [float(r[at]) - unit for r in rows[1:]]}


@case("run_study (reactor)")
def study_reactor(s):
    folder = _project(s) / "studies" / "bench"
    folder.mkdir()
    np.savetxt(folder / "run.csv", np.column_stack([s.times(DAYS), _measured()]), delimiter=",",
               header=_HEADS.format(""), comments="")
    settings = dict(kind="calibrate", reactor={"model": "../../model.yaml", "conditions": {"T": s.temperature(T_RUN)},
                                                     "integrator": dict(_SOLVE)},
                    experiments=[{"data": "run.csv", "initial": dict(zip(s.model.species, s.state(START).tolist(), strict=True))}],
                    observed=OBSERVED, free=FREE, sigma=list(SIGMA), laplace=True, use_priors=False,
                    parameters=dict(zip(FREE, (float(s.rate(1.5)), float(s.rate(0.3))), strict=True)),
                    **s.in_unit)
    (folder / "study.yaml").write_text(yaml.safe_dump({"study": settings}), encoding="utf-8")
    assert run_study(folder).state == "fresh"
    f = _read_yaml(folder / "results" / "fit.yaml")
    return {"rates": [s.per_day_of(f["fitted"][n]) for n in FREE],
            "std": [s.per_day_of(f["std"][n]) for n in FREE]}


@case("run_study (profile)", plant=True)
def study_profile(s):
    out = _study(s, "profile", kind="profile", free=_names(s), observables=_CHANNELS, data="data.csv",
                 sigma=list(SIGMA), use_priors=False, parameters=_start(s), profile=_names(s)[0],
                 grid=[float(s.rate(v)) for v in (1.5, 1.8, 2.1)],
                 table=(_HEADS.format("effluent."), s.plant_times(DAYS), _measured_in_the_tank(False)))
    curve = np.loadtxt(out / "profile.csv", delimiter=",", skiprows=1)
    return {"mle": s.per_day_of(_read_yaml(out / "profile.yaml")["mle"]), "loss": curve[:, 1] - _nll_shift(s)}


# --- the public names -------------------------------------------------------------

#: The classes whose public methods are calculations of their own.
CLASSES = (
    aquakin.BatchReactor, aquakin.PlugFlowReactor, aquakin.DispersedFlowReactor,
    aquakin.TanksInSeries, aquakin.BiofilmReactor, aquakin.ParticleTrackReactor,
    aquakin.CFDReactor, aquakin.BatchSolution, aquakin.CalibrationResult,
    aquakin.FisherInformation, aquakin.InfluentSeries, InfluentExpression, aquakin.PlantEvaluation,
    aquakin.CompiledModel, Plant, aquakin.PlantSolution, StreamSeries, aquakin.SavedResults,
)


def public_calculations() -> list[str]:
    """Every public function by name, and every public method of :data:`CLASSES`
    as ``Class.method``, read from the package."""
    names = {n for package in (aquakin, aquakin.plant, aquakin.study) for n in package.__all__
             if callable(f := getattr(package, n)) and not inspect.isclass(f)}
    for cls in CLASSES:
        names |= {f"{cls.__name__}.{n}" for n, f in inspect.getmembers(cls, callable)
                  if not n.startswith("_")}
    return sorted(names)


#: Tests of a public name's units that are written elsewhere, by name.
ELSEWHERE = {
    "Plant.digester_gas": "integration/test_headspace_digester.py::"
                          "test_digester_gas_is_per_day_on_a_plant_in_hours",
    "direct_n2o_emission": "unit/test_aeration_stripping.py::"
                           "test_direct_n2o_emission_is_per_day_whatever_the_plant_clock",
    "design_summary": "unit/test_rate_helpers_time_unit.py::test_design_summary_reports_the_kla_per_day",
    "size_activated_sludge": "integration/test_design.py::test_hrt_days_equivalent_to_hours",
    "evaluate_bsm2": "integration/test_bsm2_evaluation.py::"
                     "test_time_unit_override_leaves_bsm2_metrics_unchanged",
    "uv_dose": "unit/test_plant_time_unit.py::test_uv_exposure_is_in_seconds_on_any_clock",
    "Plant.add_influent": "unit/test_plant_time_unit.py::test_influents_are_put_on_the_plant_clock",
    "InfluentSeries.in_time_unit": "unit/test_plant_units_audit.py::"
                                   "test_influent_converts_amounts_and_times",
    "InfluentExpression.repeating_switches": "integration/test_influent_expressions.py::"
                                             "test_a_feeds_switches_are_on_the_plants_clock",
    "read_influent_table": "integration/test_spec_influent_clock.py::"
                           "test_a_table_feed_keeps_its_file_and_says_its_clock",
    "write_influent_table": "integration/test_spec_influent_clock.py::"
                            "test_a_table_feed_keeps_its_file_and_says_its_clock",
    "read_signal_record": "integration/test_recorded_signal.py::"
                          "test_a_records_time_unit_is_read_written_and_checked",
    "write_signal_record": "integration/test_recorded_signal.py::"
                           "test_a_records_time_unit_is_read_written_and_checked",
    **dict.fromkeys(
        ["blower_airflow_total", "heating_energy", "pumping_energy_bsm2",
         "required_airflow", "carbon_mass"],
        "unit/test_rate_helpers_time_unit.py::test_a_rate_per_hour_gives_the_per_day_result"),
}


#: Public names no unit system can change the answer of, or none of its own, by why.
REASONS = {
    "lists, looks up or describes; no number of its own": """
        BatchSolution.units_named CompiledModel.description_of CompiledModel.summary
        CompiledModel.to_latex CompiledModel.units_of DispersedFlowReactor.at TanksInSeries.at
        Plant.activated_sludge_reactors Plant.check Plant.colored_jacobian_decision
        Plant.effluent_stream Plant.list_ports Plant.list_species Plant.list_streams
        Plant.list_units Plant.parameter_index Plant.parameter_names Plant.state_names
        PlantEvaluation.units PlantSolution.available_streams StreamSeries.units_named
        channel_name parameter_sets parse_measure parse_rate_expression parse_units plant_roles
        registered_rate_functions units_coverage units_match InfluentExpression.flow_varies
        InfluentSeries.flow_varies InfluentExpression.check_temperature_scale
        InfluentExpression.recheck InfluentSeries.recheck conversion_factor
        InfluentExpression.unlocated_switches""",
    "builds, wires or changes an object; what it makes is solved by the cases": """
        CompiledModel.composition CompiledModel.condition_defaults CompiledModel.default_concentrations
        CompiledModel.default_conditions CompiledModel.default_parameters CompiledModel.concentrations
        CompiledModel.influent CompiledModel.parameter_values InfluentSeries.constant Plant.add_unit
        Plant.connect Plant.default_parameters Plant.initial_state Plant.parameter_values
        Plant.register_stream Plant.remove_influent Plant.set_temperature Plant.set_temperature_model
        Plant.state_from_named Plant.named_state Plant.states_by_unit a2o_influent a2o_warm_start
        build_a2o clear_model_cache compile_model compile_time_expression composition_expression
        forward_adjoint load_model load_model_from_file register_rate_function""",
    "reads a solution or stream a case compares": """
        BatchSolution.C_named BatchSolution.C_named_many BatchSolution.final_named
        InfluentExpression.at InfluentSeries.at InfluentExpression.in_time_unit
        InfluentExpression.switch_times InfluentExpression.switch_constants Plant.outputs_at Plant.signals_at PlantSolution.C_named
        PlantSolution.C_named_many PlantSolution.stream PlantSolution.unit_state StreamSeries.C_named
        StreamSeries.C_named_many StreamSeries.final_named StreamSeries.to_dataframe
        PlantSolution.to_dataframe BatchSolution.to_csv BatchSolution.to_dataframe SavedResults.read""",
    "one evaluation of what a case solves, or the same code as a case": """
        CompiledModel.atol CompiledModel.compute_stoich CompiledModel.petersen_matrix
        CompiledModel.precipitation_equilibrium check_finite_gradient
        BatchReactor.check_gradient_finite BiofilmReactor.check_gradient_finite
        DispersedFlowReactor.check_gradient_finite ParticleTrackReactor.check_gradient_finite
        PlugFlowReactor.check_gradient_finite TanksInSeries.check_gradient_finite
        PlugFlowReactor.solve_sensitivity DispersedFlowReactor.solve_sensitivity
        TanksInSeries.solve_sensitivity Plant.sample_posterior""",
    "works on the caller's own function or arrays, whose units it never learns": """
        dgsm sobol_indices sobol_indices_cost monte_carlo compare_scenarios design_from_candidates
        optimize_design esdirk_adjoint_solve esdirk_adjoint_trajectory implicit_euler_adjoint_solve
        fisher_information_from_fn ptc_forward kpi_comparison""",
    "takes and gives fixed units, which its documentation states": """
        blower_power_kw co2e_from_energy methane_to_co2e n2o_n_to_co2e operational_cost_index
        operational_cost_index_bsm2 stripped_n2o ct_value""",
    "draws; tests/unit/test_plant_charts.py checks its labels": """
        BatchSolution.plot PlantSolution.plot StreamSeries.plot comparison_chart compliance_chart
        study_charts""",
    "manages files of a project, or writes what it is given": """
        cancel_study check_spec check_study copy_study create_study delete_study estimate_results
        freeze_study list_studies load_spec_file load_study new_project plant_choices preview_table
        project_settings project_templates read_matrix read_named_values read_study read_table
        read_trajectory read_noise_record write_noise_record rename_study set_csv_style
        simulation_study spec_changes spec_fingerprint spec_inputs study_form study_comparison
        unfreeze_study update_study write_matrix write_named_values write_spec write_table
        write_trajectory""",
}

#: The same for the clock alone.
NO_TIME = {
    "contents and concentrations only: no time in it": """
        canonical_content composition_table derived_BOD derived_COD derived_TKN derived_TSS
        fractionate characterize_influent CompiledModel.check_conservation CompiledModel.check_nitrogen
        CompiledModel.check_units Plant.check_units check_conservation check_nitrogen
        check_model_units oxygen_saturation t10_from_baffling ct_log_removal uv_log_inactivation""",
}

# --- the public names, for the amount units ----------------------------------------

_SCALE = "integration/test_unit_scale_invariance.py::"
_CONTENTS = _SCALE + "test_contents_and_channels_do_not_depend_on_the_amount_units"
_BALANCES = _SCALE + "test_rescaling_cod_alone_keeps_the_element_balances_and_breaks_the_cod_one"

AMOUNTS_ELSEWHERE = {
    "canonical_content": _CONTENTS,
    "composition_table": _CONTENTS,
    "check_conservation": _BALANCES,
    "CompiledModel.check_conservation": _BALANCES,
    "characterize_influent": "integration/test_characterize.py::"
                             "test_characterize_lab_gives_states_in_the_models_units",
    "fractionate": "integration/test_characterize.py::"
                   "test_characterize_lab_gives_states_in_the_models_units",
    "direct_n2o_emission": "unit/test_solids_basis_and_unit_translator.py::"
                           "test_n2o_emission_reads_kg_per_m3_alike",
    "InfluentSeries.in_time_unit": "unit/test_plant_units_audit.py::"
                                   "test_influent_converts_amounts_and_times",
    "derived_TKN": "integration/test_stream_readings.py::"
                   "test_derived_tkn_reads_a_content_in_the_unit_it_declares",
    "Plant.add_influent": "unit/test_solids_basis_and_unit_translator.py::"
                          "test_add_influent_converts_into_a_unit_on_another_basis",
}

AMOUNTS_REASONS = {
    "no amount in it, or takes and gives fixed units, which its documentation states": """
        blower_airflow_total carbon_mass ct_log_removal design_summary fit_dispersion
        fit_tanks_in_series heating_energy oxygen_saturation pumping_energy_bsm2 read_signal_record
        required_airflow size_activated_sludge storage_report t10_from_baffling t10_from_rtd time_average uv_dose
        uv_log_inactivation write_signal_record
        InfluentExpression.repeating_switches""",
    "its loss is not weighted, so it depends on the data's units by definition": """fit""",
    "answers in the model's own unit; the same in g/m3, StreamSeries.reading, is in a case": """
        derived_BOD derived_COD derived_TSS""",
    "reads adm1, which declares amounts without a unit, so no variant can be written": """
        Plant.digester_gas evaluate_bsm2""",
    "judges the units a model declares, so other units are other input": """
        CompiledModel.check_units Plant.check_units check_model_units CompiledModel.check_nitrogen
        check_nitrogen""",
    "writes and reads a file a case makes: the studies' flowsheet, the plant's streams": """
        Plant.to_spec Plant.from_spec Plant.derivative read_influent_table
        write_influent_table""",
}

# --- the public names, for the temperature scale -----------------------------------

_TEMPERATURE = "integration/test_temperature_scale_invariance.py::"

TEMPERATURE_ELSEWHERE = {
    **dict.fromkeys(["Plant.digester_gas", "heating_energy"],
                    _TEMPERATURE + "test_a_digester_gives_the_same_gas_and_heating_on_either_scale"),
    "direct_n2o_emission": _TEMPERATURE + "test_stripped_n2o_is_the_same_on_either_scale",
    **dict.fromkeys(["Plant.add_influent", "Plant.derivative"],
                    _TEMPERATURE + "test_every_route_of_a_plant_temperature_gives_the_same_derivative"),
}

TEMPERATURE_REASONS = {
    "no temperature in it": """
        CompiledModel.check_conservation CompiledModel.check_nitrogen CompiledModel.check_units
        Plant.check_units blower_airflow_total canonical_content carbon_mass check_conservation
        check_model_units check_nitrogen composition_table ct_log_removal derived_BOD derived_COD
        derived_TKN derived_TSS design_summary fit_dispersion fit_tanks_in_series fractionate
        pumping_energy_bsm2 read_signal_record required_airflow size_activated_sludge storage_report
        t10_from_baffling t10_from_rtd time_average uv_dose uv_log_inactivation write_signal_record
        InfluentExpression.repeating_switches""",
    "writes and reads a file the study cases make, of a model in degrees Celsius": """
        Plant.to_spec Plant.from_spec""",
    "takes a temperature in a unit its documentation states, or keeps the one it is given": """
        characterize_influent oxygen_saturation InfluentSeries.in_time_unit read_influent_table
        write_influent_table""",
    "its two readings of temperature, the kLa delivered and the digester's heating, are "
    "in the cases": """evaluate_bsm2""",
}

#: The ``(case, system)`` pairs that fail on an open bug, left out until it is fixed.
AMOUNTS_AWAITING: dict[tuple[str, str], int] = {}
