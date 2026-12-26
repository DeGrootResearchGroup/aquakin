"""What each public calculation answers on the small problem of
:mod:`tests.unit_systems`, whatever unit system it is written in (#1985).

A **case** is a function of a :class:`~tests.unit_systems.UnitSystem` that writes
the problem in it, calls the library, and returns the answers in fixed units
(days, g/m3, K), by name. The invariance tests run each case on two systems and
compare. A case names the public calculations it covers, so
:func:`uncovered` can say which public name has neither a case nor a reason.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

import jax.numpy as jnp
import numpy as np

import aquakin
from tests.unit_systems import DAYS, FREE, START, TRUE, UnitSystem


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
    """

    run: Callable
    covers: tuple[str, ...]
    native: bool


CASES: dict[str, Case] = {}


def case(*covers: str, native: bool = False):
    """Register a case under its function's name."""

    def register(f):
        CASES[f.__name__] = Case(f, covers, native)
        return f

    return register


TIGHT = aquakin.SolverSettings(rtol=1e-9, atol=1e-10)
C0 = jnp.asarray(START)


def _span(s: UnitSystem):
    return (0.0, float(s.times(DAYS[-1])))


@cache
def _batch(s: UnitSystem):
    return aquakin.BatchReactor(s.model, s.conditions, settings=TIGHT)


# --- the reactors --------------------------------------------------------------


@case("BatchReactor.solve", "BatchSolution.final")
def batch(s):
    sol = _batch(s).solve(C0, _span(s), t_eval=jnp.asarray(s.times(DAYS)), params=s.params(),
                          **s.in_unit)
    return {"C": sol.C, "t": np.asarray(sol.t) / s.per_day, "final": sol.final["S"]}


@case("PlugFlowReactor.solve", native=True)
def plug_flow(s):
    r = aquakin.PlugFlowReactor(s.model, s.conditions, 6, length=12.0, velocity=s.rate(15.0),
                                settings=TIGHT)
    sol = r.solve(C0, params=s.params())
    return {"C": sol.C, "x": sol.x}


def _pulse(s):
    """An inlet written in the time of the call: S steps up at 0.3 d."""
    return {"S": f"20 + 15*step(t - {0.3 * s.per_day!r})", "NH": 4.0, "X": 3.0}


@case("DispersedFlowReactor.solve")
def dispersed_flow(s):
    r = aquakin.DispersedFlowReactor(
        s.model, s.conditions, aquakin.AxialGeometry(12.0, 8), velocity=s.rate(15.0),
        dispersion=s.rate(9.0), settings=TIGHT)
    sol = r.solve(C0, _span(s), t_eval=jnp.asarray(s.times(DAYS)), inlet=_pulse(s),
                  params=s.params(), **s.in_unit)
    return {"C": sol.C}


def _tanks(s, inlet=None):
    return aquakin.TanksInSeries(s.model, s.conditions, n_tanks=2, residence_time=float(s.native(0.6)),
                                 inlet=inlet, settings=TIGHT)


@case("TanksInSeries.solve")
def tanks_in_series(s):
    sol = _tanks(s).solve(C0, _span(s), t_eval=jnp.asarray(s.times(DAYS)), inlet=_pulse(s),
                          params=s.params(), **s.in_unit)
    return {"C": sol.C}


@case("TanksInSeries.steady_state", "DispersedFlowReactor.steady_state", native=True)
def tanks_steady_state(s):
    return {"C": _tanks(s).steady_state({"S": 25.0, "NH": 4.0, "X": 3.0}, params=s.params()).C}


@case("ParticleTrackReactor.solve", "integrate_ensemble", native=True)
def particle_track(s):
    track = aquakin.Track(t=jnp.asarray(s.native([0.0, 0.5, 1.2])),
                          fields={"T": jnp.asarray([285.15, 290.15, 287.15])})
    one = aquakin.ParticleTrackReactor(s.model, track, n_save=4, settings=TIGHT)
    many = aquakin.integrate_ensemble(s.model, {0: track}, lambda _i: C0, s.params(), n_save=4,
                                      settings=TIGHT)
    return {"C": one.solve(C0, params=s.params()).C, "ensemble": many[0].C}


@case("CFDReactor.step", native=True)
def cfd_step(s):
    r = aquakin.CFDReactor(s.model, settings=TIGHT)
    C = np.array([START, (5.0, 1.0, 40.0)])
    out = r.step(C, {"T": np.array([285.15, 291.15])}, float(s.native(0.4)), params=s.params())
    return {"C": out}


# --- sensitivities -------------------------------------------------------------


@case("BatchReactor.solve_sensitivity", "forward_sensitivity", native=True)
def forward_sensitivities(s):
    kw = dict(params=s.params(), sens_params=FREE, t_span=(0.0, float(s.native(1.5))),
              t_eval=jnp.asarray(s.native(DAYS)))
    _sol, S = _batch(s).solve_sensitivity(C0, **kw)
    result = aquakin.forward_sensitivity(_batch(s), C0, **kw)
    # Per unit of a rate per day.
    return {"S": S / s.native_per_day, "result": result.S / s.native_per_day}


@case("sensitivity")
def scalar_sensitivity(s):
    result = aquakin.sensitivity(
        _batch(s), C0, s.params(), lambda sol: sol.C_named("S")[-1], t_span=_span(s),
        t_eval=jnp.asarray(s.times(DAYS)), solve_kwargs=dict(s.in_unit))
    grad = np.asarray(result.doutput_dparams)
    names = list(result.parameter_names)
    return {"output": result.output, "grad": [grad[names.index(n)] / s.native_per_day for n in FREE],
            "K_S": grad[names.index("growth.K_S")], "T": result.doutput_dconditions["T"]}


# --- a fit and what is read from it ---------------------------------------------

#: Measurement errors of S and NH, and the fixed noise of the data (g/m3).
SIGMA = (0.4, 0.08)
OBSERVED = ["S", "NH"]


@cache
def _data():
    """S and NH of the run at the true rates, with a fixed error: the data of
    every fit, computed once on the problem as written."""
    from tests.unit_systems import DAY

    clean = np.asarray(batch(DAY)["C"])[:, :2]
    return clean + np.random.default_rng(3).normal(size=clean.shape) * SIGMA


_FIT = dict(observed_species=OBSERVED, loss="nll", sigma=np.array(SIGMA))


@cache
def _fit(s: UnitSystem):
    return aquakin.calibrate(
        _batch(s), C0, _data(), s.times(DAYS), FREE, initial_params=s.params(1.5, 0.3),
        laplace=True, optimizer=aquakin.OptimizerConfig(tol=1e-10), **_FIT, **s.in_unit)


def _fitted(s, fit):
    return {
        "rates": [s.per_day_of(fit.params_named[n]) for n in FREE],
        "std": [s.per_day_of(fit.params_named_std[n]) for n in FREE],
        "loss": fit.loss,
        "log_likelihood": fit.log_likelihood,
    }


@case("calibrate", "aic", "aicc", "bic")
def fit(s):
    f = _fit(s)
    return {**_fitted(s, f), "aic": aquakin.aic(f), "aicc": aquakin.aicc(f), "bic": aquakin.bic(f)}


@case("CalibrationResult.posterior_draws", "CalibrationResult.save", "load_calibration")
def posterior_draws_of_a_saved_fit(s, folder=None):
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        _fit(s).save(Path(tmp) / "fit")
        loaded = aquakin.load_calibration(Path(tmp) / "fit")
    idx = [s.model.param_index[n] for n in FREE]
    draws = np.asarray(loaded.posterior_draws(s.model, 20, seed=1))[:, idx]
    return {**_fitted(s, loaded), "draws": s.per_day_of(draws)}


@case("identifiability", "design_criterion")
def identifiability_of_a_fit(s):
    r = aquakin.identifiability(_fit(s))
    return {"eigenvalues": r.eigenvalues, "correlation": r.correlation,
            "relative_std": [r.relative_std[n] for n in FREE],
            "std": [s.per_day_of(r.std[n]) for n in FREE],
            "D": aquakin.design_criterion(r.matrix, "D")}


@case("profile_likelihood", native=True)
def profile(s):
    p = aquakin.profile_likelihood(
        _batch(s), C0, _data(), s.native(DAYS), FREE, profile_param=FREE[0],
        grid=np.asarray([s.rate(v) for v in (1.6, 1.8, 2.0, 2.2, 2.4)]),
        initial_params=s.params(*TRUE), **_FIT)
    return {"loss": p.loss, "mle": s.per_day_of(p.mle),
            "ci": [np.nan if c is None else s.per_day_of(c) for c in p.ci]}


# --- information and design -----------------------------------------------------


def _experiment(s, days=DAYS, start=START):
    return aquakin.Experiment(C0=jnp.asarray(start), t_obs=s.times(days), sigma=np.array(SIGMA),
                              observed_species=OBSERVED, **s.in_unit)


@case("fisher_information", "FisherInformation.std")
def fisher(s):
    fim = aquakin.fisher_information(_batch(s), _experiment(s), FREE, params=s.params())
    return {"matrix": fim.matrix, "std": [s.per_day_of(fim.std()[n]) for n in FREE]}


@case("rank_experiments")
def ranked_experiments(s):
    candidates = [_experiment(s, DAYS * f) for f in (0.2, 0.6, 1.0)]
    ranked = aquakin.rank_experiments(_batch(s), candidates, FREE, params=s.params())
    return {"order": [c.index for c in ranked], "value": [c.value for c in ranked]}


@case("optimize_experiment")
def optimal_times(s):
    best = aquakin.optimize_experiment(
        _batch(s), _experiment(s, (0.3, 0.9)), FREE, params=s.params(),
        time_bounds=(float(s.times(0.05)), float(s.times(2.0))), min_spacing=float(s.times(0.1)))
    return {"times": np.asarray(best.experiments[0].t_obs) / s.per_day, "value": best.value}
