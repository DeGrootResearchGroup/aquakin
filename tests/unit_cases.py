"""What each public calculation answers on the small problem of
:mod:`tests.unit_systems`, whatever unit system it is written in (#1985).

A **case** is a function of a :class:`~tests.unit_systems.UnitSystem` that writes
the problem in it, calls the library, and returns the answers in fixed units
(days, g/m3, K), by name. The invariance tests run each case on two systems and
compare. A case names the public calculations it covers, so
:func:`uncovered` can say which public name has neither a case nor a reason.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import yaml

import aquakin
from aquakin.core.phases import particulate_species
from aquakin.plant import (
    CSTRUnit,
    IdealClarifier,
    InfluentExpression,
    Plant,
    PlantObservable,
    PlantSensitivitySettings,
    SensorSet,
    plant_fisher_information,
    plant_rank_sensor_sets,
)
from aquakin.study import read_results, run_study
from aquakin.utils.unit_convert import conversion_factor
from tests.unit_systems import DAYS, FREE, START, T_RUN, TRUE, UnitSystem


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
    """

    run: Callable
    covers: tuple[str, ...]
    native: bool
    plant: bool
    day_plant: str | None


CASES: dict[str, Case] = {}


def case(*covers: str, native: bool = False, plant: bool = False, day_plant: str | None = None):
    """Register a case under its function's name."""

    def register(f):
        CASES[f.__name__] = Case(f, covers, native, plant, day_plant)
        return f

    return register


TIGHT = aquakin.SolverSettings(rtol=1e-9, atol=1e-10)
C0 = jnp.asarray(START)


def _span(s: UnitSystem):
    return (0.0, float(s.times(DAYS[-1])))


def _batch(s: UnitSystem):
    return _built_batch(s.written)


@cache
def _built_batch(s: UnitSystem):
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
            # log det F for rates per day.
            "D": aquakin.design_criterion(r.matrix / s.native_per_day**2, "D")}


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
    return {"matrix": fim.matrix / s.native_per_day**2, "std": [s.per_day_of(fim.std()[n]) for n in FREE]}


@case("rank_experiments")
def ranked_experiments(s):
    candidates = [_experiment(s, DAYS * f) for f in (0.2, 0.6, 1.0)]
    ranked = aquakin.rank_experiments(_batch(s), candidates, FREE, params=s.params())
    # log det F for rates per day.
    unit = 2.0 * len(FREE) * np.log(s.native_per_day)
    return {"order": [c.index for c in ranked], "value": [c.value - unit for c in ranked]}


@case("optimize_experiment")
def optimal_times(s):
    best = aquakin.optimize_experiment(
        _batch(s), _experiment(s, (0.3, 0.9)), FREE, params=s.params(),
        time_bounds=(float(s.times(0.05)), float(s.times(2.0))), min_spacing=float(s.times(0.1)))
    return {"times": np.asarray(best.experiments[0].t_obs) / s.per_day, "value": best.value}


# --- a plant of one tank --------------------------------------------------------

TANK = [PlantObservable("tank.out", tuple(OBSERVED))]


def _feed_to(s, plant, model, port, Q, feed):
    """``feed`` (g/m3) at ``Q`` m3/d, its flow in the model's unit."""
    plant.add_influent("feed", model.influent(feed, Q=s.rate(Q), T=T_RUN), to=port)


def _tank(s: UnitSystem):
    return _built_tank(s.written)


@cache
def _built_tank(s: UnitSystem):
    p = Plant("one_tank", time_unit=s.clock)
    p.add_unit(CSTRUnit("tank", s.model, volume=40.0, input_port_names=["inlet"],
                        conditions={"T": T_RUN}))
    _feed_to(s, p, s.model, "tank.inlet", 100.0, {"S": 60.0, "NH": 8.0, "X": 2.0})
    return p


_SOLVE = dict(rtol=1e-9, atol=1e-10)


def _plant_params(s, mu=TRUE[0], b=TRUE[1]):
    prefix = s.model.name
    return _tank(s).parameter_values({f"{prefix}.{n}": s.rate(v) for n, v in zip(FREE, (mu, b), strict=True)})


def _names(s):
    return [f"{s.model.name}.{n}" for n in FREE]


def _window(s):
    return dict(t_span=(0.0, float(s.plant_times(DAYS[-1]))), t_eval=jnp.asarray(s.plant_times(DAYS)))


def _outlet(sol):
    return sol.C_named("tank", "S")


@case("Plant.solve", "Plant.stream", "PlantSolution.final_named", plant=True)
def plant_solve(s):
    sol = _tank(s).solve(**_window(s), params=_plant_params(s), **_SOLVE, **s.in_unit)
    out = _tank(s).stream(sol, "tank.out")
    return {"C": out.C, "Q": np.asarray(out.Q) * s.plant_per_day, "T": out.T,
            "t": np.asarray(sol.t) / float(s.plant_times(1.0))}


@case("Plant.steady_state", "Plant.run_to_steady_state", "solve_steady_state", native=True, plant=True)
def plant_steady_state(s):
    p = _tank(s)
    return {"ptc": p.steady_state(_plant_params(s), tol=1e-10).state,
            "forward": p.run_to_steady_state(_plant_params(s), tol=1e-9).state}


@case("Plant.solve_sensitivity", plant=True)
def plant_sensitivity(s):
    _t, _y, S = _tank(s).solve_sensitivity(
        _plant_params(s), _names(s), settings=PlantSensitivitySettings(rtol=1e-9, atol=1e-10),
        **_window(s), **s.in_unit)
    return {"S": np.asarray(S) / s.native_per_day}


@case("Plant.dynamic_sensitivity", plant=True)
def plant_output_sensitivity(s):
    D = _tank(s).dynamic_sensitivity(_plant_params(s), output_fn=_outlet, wrt=_names(s),
                                     mode="reverse", **_SOLVE, **_window(s), **s.in_unit)
    return {"D": np.asarray(D) / s.native_per_day}


@case("Plant.steady_state_sensitivity", native=True, plant=True)
def plant_steady_sensitivity(s):
    S = _tank(s).steady_state_sensitivity(_plant_params(s), wrt=_names(s), tol=1e-10)
    return {"S": np.asarray(S) / s.native_per_day}


@case("Plant.adjoint_trajectory", plant=True)
def plant_adjoint_trajectory(s):
    a = _tank(s).adjoint_trajectory(("tank", "S"), params=_plant_params(s), **_window(s), **_SOLVE,
                                    **s.in_unit)
    idx = [_tank(s).parameter_index(n) for n in _names(s)]
    return {"states": a.states, "lam": a.lam,
            "grad": np.asarray(a.params_grad)[..., idx] / s.native_per_day}


@case("Plant.calibrate", "calibrate_plant", plant=True)
def plant_fit(s):
    f = _tank(s).calibrate(
        _data(), s.plant_times(DAYS), _names(s), observables=TANK, loss="nll", sigma=np.array(SIGMA),
        laplace=True, t_span=_window(s)["t_span"], params=_plant_params(s, 1.5, 0.3),
        y0=jnp.asarray(START), optimizer=aquakin.OptimizerConfig(tol=1e-10), **s.in_unit)
    return {"rates": [s.per_day_of(f.params_named[n]) for n in _names(s)],
            "std": [s.per_day_of(f.params_named_std[n]) for n in _names(s)], "loss": f.loss}


@case("plant_fisher_information", "plant_rank_sensor_sets", plant=True)
def plant_information(s):
    kw = dict(params=_plant_params(s), **s.in_unit)
    fim = plant_fisher_information(_tank(s), TANK, s.plant_times(DAYS), _names(s),
                                   sigma=np.array(SIGMA), **kw)
    sets = [SensorSet([PlantObservable("tank.out", (sp,))], sigma=v, name=sp)
            for sp, v in zip(OBSERVED, SIGMA, strict=True)]
    ranked = plant_rank_sensor_sets(_tank(s), sets, s.plant_times(DAYS), _names(s), **kw)
    unit = 2.0 * len(FREE) * np.log(s.native_per_day)
    return {"matrix": fim.matrix / s.native_per_day**2, "order": [c.index for c in ranked],
            "value": [c.value - unit for c in ranked]}


# --- a plant of activated sludge, and what is read from its solve ------------------


def _sludge(s: UnitSystem):
    return _built_sludge(s.written)


@cache
def _built_sludge(s: UnitSystem):
    """An aerated ASM1 tank with a clarifier returning and wasting sludge, its
    influent stepping up at half a day."""
    m = s.asm1
    p = Plant("sludge", time_unit=s.clock)
    p.add_unit(CSTRUnit("r1", m, volume=300.0, input_port_names=["inlet", "ras"],
                        conditions={"T": T_RUN},
                        aeration=aquakin.Aeration(kla=s.plant_rate(180.0), do_sat=9.0)))
    p.add_unit(IdealClarifier("clar", model=m, particulate_species=list(particulate_species(m)),
                              underflow_Q=s.plant_rate(220.0), capture_efficiency=0.98))
    p.add_unit(aquakin.RatioSplitter("ras", m, output_port_ratios={"back": 0.93, "waste": 0.07}))
    p.connect("r1", "clar.inlet")
    p.connect("clar.underflow", "ras")
    p.connect("ras.back", "r1.ras")
    q = f"500 + 150*step(t - {0.5 * s.native_per_day!r})"
    p.add_influent("feed", InfluentExpression(
        m, Q=f"({q})/{s.native_per_day!r}", T=T_RUN,
        composition={"SI": 30.0, "SS": 70.0, "XS": 180.0, "XI": 50.0, "XB_H": 28.0, "SNH": 32.0,
                     "SND": 7.0, "XND": 10.0, "SALK": 7.0}), to="r1.inlet")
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
                aquakin.Limit("effluent", "COD", float(s.plant_rate(40.0)), basis="load")],
        indices=True, cost_factors=aquakin.CostFactors(), grid_factor=0.3, do_saturation=9.0,
        window=(float(s.plant_times(0.25)), float(s.plant_times(1.5))))
    return _numbers(_sludge(s).evaluate(_sludge_run(s), settings=settings).as_dict())


#: What an evaluation gives only on a day clock, as its notes say.
_ENERGY = ("energy", "cost", "carbon", "indices/OCI")


def _in_fixed_units(figures: dict) -> dict:
    """Figures with a unit named beside them (``load``, ``load_unit``) converted to
    it per day by the library's reader, so a right number with a wrong label
    fails as a wrong number does."""
    out = dict(figures)
    for key, unit in figures.items():
        if key.endswith("_unit") and isinstance(unit, str) and "/h" in unit:
            fixed = unit.replace("/h", "/d")
            out[key] = fixed
            out[key.removesuffix("_unit")] *= conversion_factor(unit, fixed)
    return out


@case("Plant.evaluate", "evaluate_plant", "PlantEvaluation.as_dict", "PlantEvaluation.compliant",
      plant=True)
def evaluation(s):
    found = {k: v for k, v in _evaluated(s).items()
             if not k.startswith(("window", "time_unit", "notes", "compliance", *_ENERGY,
                                  *(f"units/{part}" for part in _ENERGY)))}
    return _in_fixed_units(found)


@case("check_limit", plant=True)
def limits(s):
    found = {k: v for k, v in _evaluated(s).items() if k.startswith("compliance")}
    for k, v in found.items():
        if k.endswith(("period", "worst_start")) and v is not None:
            found[k] = v / float(s.plant_times(1.0))
        if k.endswith("/unit") and "/h" in v:  # a load, in the unit it is labelled with
            found[k] = v.replace("/h", "/d")
            for figure in ("max", "value", "margin"):
                found[f"{k.removesuffix('unit')}{figure}"] *= conversion_factor(v, found[k])
    return found


@case("evaluate_plant (energy, cost and carbon)", "blower_energy", "pumping_energy", "mixing_energy",
      "operating_cost", "carbon_footprint", plant=True,
      day_plant="an evaluation leaves the energy out on another clock, and says so in its notes")
def evaluation_energy(s):
    return {k: v for k, v in _evaluated(s).items() if k.startswith(_ENERGY)}


@case("sludge_metrics", "Plant.sludge_age", plant=True)
def sludge(s):
    ports = dict(effluent_port="clar.overflow", waste_port="ras.waste")
    m = aquakin.sludge_metrics(_sludge(s), _sludge_run(s), substrate="COD", **ports)
    return {**{k: v for k, v in vars(m).items() if isinstance(v, float)},
            "age": _sludge(s).sludge_age(_sludge_run(s), **ports).SRT}


@case("Plant.mass_balance", "mass_balance", "PlantSolution.boundary_flux", plant=True)
def balance(s):
    mb = _sludge(s).mass_balance(_sludge_run(s), components=("COD", "N"))
    return {f"{c}/{k}": getattr(mb[c], k) for c in ("COD", "N")
            for k in ("inflow", "outflow", "gas", "accumulation")}


@case("evaluate_bsm1", "effluent_averages", "effluent_quality_index", "aeration_energy", plant=True)
def metric_functions(s):
    out = _sludge(s).stream(_sludge_run(s), "effluent")
    kla = np.linspace(100.0, 200.0, 13)[:, None]
    clock = {"time_unit": s.call_unit or s.clock}
    return {**aquakin.effluent_averages(out), "EQI": aquakin.effluent_quality_index(out, time_unit=s.clock),
            "aeration": aquakin.aeration_energy(out.t, kla / _per(clock["time_unit"]),
                                                np.array([300.0]), 9.0, **clock)}


def _per(unit):
    return {"d": 1.0, "h": 24.0}[unit]


@case("PlantSolution.to_csv", "PlantSolution.save", "load_results", "StreamSeries.to_csv",
      plant=True)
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
            fixed = {"h": "d", "d": "d"}.get(unit, unit.replace("/h", "/d"))
            found[name] = column * (conversion_factor(unit, fixed) or 1.0)
            found[f"{name} unit"] = fixed
        t, saved = _saved_and_read(s, folder)
        return {**found, "saved t": t, "saved S": saved}


def _saved_and_read(s, folder):
    """The saved run's times and its tank's ammonia, read back from its folder."""
    _sludge_run(s).save(folder / "saved")
    table = aquakin.load_results(folder / "saved").read("states/r1")
    return np.asarray(table["t"]) / float(s.plant_times(1.0)), np.asarray(table["columns"]["r1.SNH"])


@case("Plant.to_spec", "Plant.from_spec", plant=True, native=True)
def flowsheet(s):
    p = _sludge(UnitSystem("spec", plant_unit=s.clock))  # a spec names a shipped model
    with tempfile.TemporaryDirectory() as tmp:
        p.to_spec(Path(tmp) / "f.yaml")
        q = Plant.from_spec(Path(tmp) / "f.yaml")
        t = float(s.plant_native(0.7))
        # Read back, and as built: the file states every number's clock.
        return {name: np.asarray(x.derivative(x.initial_state(), t=t))
                * s.plant_per_day for name, x in (("read", q), ("built", p))}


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
                        conditions={"T": T_RUN}))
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
        head, t = data
        rows = np.column_stack([t, _data()])
        np.savetxt(folder / "data.csv", rows, delimiter=",", header=head, comments="")
    if s.call_unit is not None and settings["kind"] != "simulate":
        settings["time_unit"] = s.call_unit
    (folder / "study.yaml").write_text(yaml.safe_dump({"study": settings}), encoding="utf-8")
    assert run_study(folder).state == "fresh"
    return folder / "results"


_CHANNELS = [{"stream": "effluent", "channels": OBSERVED}]


def _start(s) -> dict:
    return {n: float(s.rate(v)) for n, v in zip(_names(s), (1.5, 0.3), strict=True)}


def _read_yaml(file: Path) -> dict:
    return yaml.safe_load(file.read_text(encoding="utf-8"))


@case("run_study (calibrate)", "study_results", plant=True)
def study_calibrate(s):
    out = _study(s, "fit", kind="calibrate", free=_names(s), observables=_CHANNELS, data="data.csv",
                 sigma=list(SIGMA), laplace=True, use_priors=False, parameters=_start(s),
                 table=("t,effluent.S,effluent.NH", s.plant_times(DAYS)))
    f = _read_yaml(out / "fit.yaml")
    return {"rates": [s.per_day_of(f["fitted"][n]) for n in _names(s)],
            "std": [s.per_day_of(f["std"][n]) for n in _names(s)], "loss": f["loss"]}


@case("run_study (fisher)", plant=True)
def study_fisher(s):
    out = _study(s, "fisher", kind="fisher", free=_names(s), observables=_CHANNELS,
                 t_obs=s.plant_times(DAYS).tolist(), sigma=list(SIGMA), parameters=_start(s))
    std = _read_yaml(out / "summary.yaml")["std"]
    return {"std": [s.per_day_of(std[n]) for n in _names(s)]}


@case("run_study (simulate)", "read_results", "study_mass_balance", native=True, plant=True)
def study_simulate(s):
    t = s.plant_native(DAYS)
    out = _study(s, "run", kind="simulate", streams=["effluent"], parameters=_start(s),
                 time={"t_span": [0.0, float(t[-1])], "t_eval": t.tolist()})
    table = read_results(out.parent, "streams")
    cols = {k.rpartition(".")[2]: np.asarray(v) for k, v in table["columns"].items()}
    cols["Q"] = cols["Q"] * s.plant_per_day
    return {"t": np.asarray(table["t"]) / s.plant_per_day, **cols}
