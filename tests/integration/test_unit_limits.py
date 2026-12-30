"""Every plant unit refuses a negative physical quantity (#2046).

A unit's constructor is the one place its limits are stated: an edited unit, a
parameter given to a solve and a fit's bound are all held to it. So a quantity it
does not limit is limited nowhere, and a negative area or viscosity gave a result.
"""

import dataclasses
import re
import warnings

import jax.numpy as jnp
import numpy as np
import pytest

from aquakin import OptimizerConfig
from aquakin.plant import (
    Aeration,
    CSTRUnit,
    Plant,
    RatioSplitter,
    SBRPhase,
    SetpointSplitter,
    plant_profile_likelihood,
)
from aquakin.plant.calibrate import _hold_to_unit_limits, _PlantParamNamespace
from aquakin.plant.derived import settings
from aquakin.plant.flow_setpoint import setting_limits
from aquakin.plant.sbr import SBRUnit
from aquakin.plant.settling import InterfaceSettling, LayeredSettling
from aquakin.plant.shared_limits import within_shared_limits
from tests.integration.test_operating_parameters import (  # noqa: F401  (build: the fixture)
    CASES,
    build,
)

#: The numbers that may be negative, or whose sign another object checks: a gain, an
#: offset, a clock's origin, a reference temperature, a control signal's own range, a
#: model's conditions.
SIGNED = {
    "Kp", "Ti", "Tt", "gain", "kla_offset", "flow_offset", "offset", "out_min", "out_max",
    "level_gain", "output_flow_bias", "cycle_origin", "ref_T", "constants", "conditions",
}


def _accepted_negatives(owner):
    """The settings of ``owner``, and of the setting objects it holds, whose
    constructor takes -1."""
    found = []
    for f in dataclasses.fields(owner):
        if not f.init or f.name in SIGNED:
            continue
        value = getattr(owner, f.name)
        if isinstance(value, Aeration):
            found += _accepted_negatives(value)
        if isinstance(value, dict) and value and all(isinstance(v, float) for v in value.values()):
            changes = {f"{f.name}[{k}]": {**value, k: -1.0} for k in value}
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            changes = {f.name: type(value)(-1)}
        elif value is None and "float" in str(f.type):
            changes = {f.name: -1.0}
        else:
            continue
        for name, change in changes.items():
            try:
                dataclasses.replace(owner, **{f.name: change})
            except (ValueError, TypeError):
                continue
            found.append(f"{type(owner).__name__}.{name}")
    return found


@pytest.mark.parametrize("case_id", CASES)
def test_no_unit_takes_a_negative_quantity(case_id, build):  # noqa: F811  (the fixture)
    for name, unit in build(CASES[case_id]).units.items():
        # A controller's setpoint is in the unit of whatever signal it reads.
        signal = {"PIController.setpoint"}
        assert set(_accepted_negatives(unit)) <= signal, name


@pytest.mark.parametrize("settling", [
    InterfaceSettling(400.0, 200.0), LayeredSettling(400.0, 200.0),
    Aeration(kla=10.0), Aeration(do_setpoint=2.0)], ids=lambda s: type(s).__name__)
def test_no_setting_object_takes_a_negative_quantity(settling):
    assert _accepted_negatives(settling) == []


def test_an_sbr_phase_with_a_negative_kla_is_refused(asm1):
    """A phase of negative kLa was read as an unaerated one, without a word."""
    phases = [SBRPhase("fill", 0.1, feed=True), SBRPhase("react", 0.3, kla=-240.0),
              SBRPhase("decant", 0.1, decant=True)]
    with pytest.raises(ValueError, match=r"react.kla must be >= 0; got -240.0"):
        SBRUnit("sbr", asm1, phases, 1000.0, 5000.0, 5000.0, InterfaceSettling(400.0, 200.0),
                feed="batch", conditions={"T": 293.15})


def test_zero_is_a_quantity(simple_model):
    """A lamp switched off is a plant to compare with, not an error."""
    unit = CASES["uv"].build(simple_model).units["uv"]
    assert settings(dataclasses.replace(unit, intensity=0.0))["intensity"] == 0.0


def test_a_fit_stays_where_the_unit_can_run_and_says_it_stopped_there(asm1):
    """A probe that drifted to -0.05 g/m3 asks for a negative kLa: the fit gave
    -0.14 and called it converged. The tank's own limit is its bound, reported as a
    model's is; ``use_model_bounds=False`` still leaves the search open."""
    plant = Plant("p", time_unit="d")
    plant.add_unit(CSTRUnit("tank", asm1, 1000.0, ["in"], conditions={"T": 288.15},
                            aeration=Aeration(kla=5.0)))
    plant.add_influent("feed", asm1.influent({"SS": 60.0, "XB_H": 280.0, "SO": 1.0, "SNH": 30.0,
                                              "SALK": 7.0}, Q=1000.0), to="tank.in")
    t = np.linspace(0.2, 1.0, 5)

    def fit(**options):
        return plant.calibrate(
            np.full((5, 1), -0.05), t, ["tank.kla"], target="tank.out", observed_channels=["SO"],
            t_span=(0.0, 1.0), y0=plant.initial_state(), optimizer=OptimizerConfig(**options))

    with pytest.warns(RuntimeWarning, match=r"'tank.kla': 'lower'.*ended on an optimi.er bound"):
        held = fit()
    i = plant.parameter_index("tank.kla")
    assert float(held.params[i]) == 0.0 and held.at_bound == {"tank.kla": "lower"}
    assert float(fit(use_model_bounds=False).params[i]) < 0.0
    # An end left open, by None or by infinity, is the unit's limit too.
    for one_sided in ((None, 300.0), (-np.inf, np.inf)):
        with pytest.warns(RuntimeWarning, match="ended on an optimi.er bound"):
            held = fit(bounds={"tank.kla": one_sided})
        assert float(held.params[i]) == 0.0 and held.at_bound == {"tank.kla": "lower"}
    with pytest.raises(ValueError, match=r"bounds for 'tank.kla' must be a \(lo, hi\) pair"):
        fit(bounds={"tank.kla": (0.0,)})


def test_the_limits_found_are_the_constructors(simple_model):
    """A limit at a round number is exact, one that is itself refused is the
    nearest value accepted."""
    plant = CASES["mbr_size"].build(simple_model)
    assert setting_limits(plant, "mbr.rejection", 0.999) == (0.0, 1.0)
    low, high = setting_limits(plant, "mbr.volume", 100.0)
    assert 0.0 < low < 1e-3 and high is None


def test_a_refusal_no_unit_makes_itself_is_the_controllers(asm1):
    """A tank takes an aeration with an integral time of zero, which only the
    controller made from it can refuse."""
    plant = Plant("p", time_unit="d")
    plant.add_unit(CSTRUnit("tank", asm1, 1000.0, ["in"], conditions={"T": 288.15},
                            aeration=Aeration(do_setpoint=2.0)))
    plant.add_influent("feed", asm1.influent({"SS": 60.0}, Q=1000.0), to="tank.in")
    plant.initial_state()
    plant.units["tank"].aeration = Aeration(do_setpoint=2.0, Ti=0.0)
    with pytest.raises(ValueError, match="PIController 'tank_aeration': Ti must be > 0"):
        plant.initial_state()


def test_a_compiled_plant_has_the_limits_of_the_plant(simple_model):
    """Compiling an edited plant refuses what its solve refuses, and the compiled
    plant refuses a parameter vector its units cannot run at."""
    plant = CASES["ideal_clarifier"].build(simple_model)
    compiled = plant.compile()
    i = plant.parameter_index("clar.capture_efficiency")
    for either in (plant, compiled):
        with pytest.raises(ValueError, match=r"capture_efficiency.*\[0, 1\]"):
            either.solve((0.0, 0.1), params=plant.default_parameters().at[i].set(1.25))
        with pytest.raises(ValueError, match=r"capture_efficiency.*\[0, 1\]"):
            either.parameter_values({"clar.capture_efficiency": 1.25})
    plant.units["clar"].capture_efficiency = 1.25
    for use in (plant.compile, plant.to_spec, plant.initial_state):
        with pytest.raises(ValueError, match=r"capture_efficiency.*\[0, 1\]"):
            use()


OBSERVED = [("tank_a.out", "A"), ("tank_b.out", "A")]


def _split_data(model, truth, noise=0.0):
    """A feed split three ways, and what two of its outlets hold: ``(plant, data, t, y0)``."""
    plant = Plant("p", time_unit="s")
    plant.add_unit(RatioSplitter("split", model, {"a": 0.3, "b": 0.3, "c": 0.4}))
    for port in ("a", "b", "c"):
        plant.add_unit(CSTRUnit(f"tank_{port}", model, 100.0, ["in"], conditions={"T": 293.15}))
        plant.connect(f"split.{port}", f"tank_{port}.in")
    plant.add_influent("feed", model.influent({"A": 1.0}, Q=50.0), to="split.in")
    t = np.linspace(1.0, 10.0, 6)
    y0 = jnp.zeros(plant.initial_state().shape)
    params = plant.parameter_values(dict(zip(["split.a", "split.b"], truth, strict=True)))
    sol = plant.solve((0.0, 10.0), t_eval=t, params=params, y0=y0)
    data = np.stack([np.asarray(sol.C_named(u, "A")) for u in ("tank_a", "tank_b")], axis=1)
    return plant, data + np.random.default_rng(0).normal(0.0, noise, data.shape), t, y0


def _split_fit(model, free, truth, **options):
    """The fractions fitted to the flows of two outlets."""
    plant, data, t, y0 = _split_data(model, truth)
    fit = plant.calibrate(data, t, free, t_span=(0.0, 10.0), y0=y0, observables=OBSERVED,
                          optimizer=OptimizerConfig(**options))
    return [float(fit.params[plant.parameter_index(n)]) for n in ["split.a", "split.b"]]


@pytest.mark.parametrize("bounds", [None, {"split.a": (0.0, 1.0), "split.b": (0.0, 1.0)}])
def test_fractions_that_share_a_whole_are_fitted_together(simple_model, bounds):
    """Each may take what the other gives up: 0.72, from 0.3 and 0.3, is past the 0.7
    the others leave at the start. A pair past 1 is refused where it is used."""
    free = ["split.a", "split.b"]
    options = {} if bounds is None else {"bounds": bounds}
    assert _split_fit(simple_model, free, (0.5, 0.2), **options) == pytest.approx([0.5, 0.2], abs=1e-4)
    assert _split_fit(simple_model, free, (0.72, 0.2), **options) == pytest.approx([0.72, 0.2], abs=1e-4)
    plant = Plant("p", time_unit="s")
    plant.add_unit(RatioSplitter("split", simple_model, {"a": 0.3, "b": 0.3, "c": 0.4}))
    with pytest.raises(ValueError, match="past 1"):
        plant.parameter_values({"split.a": 0.7, "split.b": 0.6})


@pytest.mark.parametrize("method", ["lbfgsb", "gauss_newton"])
@pytest.mark.parametrize("truth", [(0.75, 0.1), (0.1, 0.8), (0.6, 0.3), (0.9, 0.1)])
def test_a_split_is_fitted_from_one_start_though_the_search_steps_past_1(simple_model, truth, method):
    """The optimizer bounds each fraction, not their sum, and past 1 the splitter scales
    them down: a flat valley, where L-BFGS-B stopped (#2197). It goes on from the
    fractions the splitter ran at."""
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*cannot run at")
        fitted = _split_fit(simple_model, ["split.a", "split.b"], truth, method=method)
    assert fitted == pytest.approx(truth, abs=1e-4)


@pytest.mark.parametrize("a", [0.75, 0.8])
def test_a_split_the_data_cannot_tell_apart_ends_on_one_the_plant_can_run_at(simple_model, a):
    """Only the tank fed by ``a`` is measured, so any ``b`` that leaves ``a`` its
    fraction fits, those past 1 too. From 0.8 the search that goes on steps past 1 again,
    by a hair, and the point it went on from is as good."""
    plant = Plant("p", time_unit="s")
    plant.add_unit(RatioSplitter("split", simple_model, {"a": 0.3, "b": 0.3, "c": 0.4}))
    plant.add_unit(CSTRUnit("tank", simple_model, 100.0, ["in"], conditions={"T": 293.15}))
    plant.connect("split.a", "tank.in")
    plant.add_influent("feed", simple_model.influent({"A": 1.0}, Q=50.0), to="split.in")
    t, y0 = np.linspace(1.0, 10.0, 6), jnp.zeros(plant.initial_state().shape)
    truth = plant.parameter_values({"split.a": a, "split.b": 0.1})
    data = plant.solve((0.0, 10.0), t_eval=t, y0=y0, params=truth).C_named("tank", "A")
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*cannot run at")
        fit = plant.calibrate(np.asarray(data)[:, None], t, ["split.a", "split.b"], t_span=(0.0, 10.0),
                              y0=y0, observables=[("tank.out", "A")])
    assert fit.params_named["split.a"] == pytest.approx(a, abs=1e-4)
    plant.parameter_values(fit.params_named)  # taken by the plant


def test_fractions_past_1_are_brought_within_what_those_held_leave(simple_model):
    """With both fitted, to the fractions the splitter runs at past 1; with one held, that
    one keeps its value. Fractions within 1, and a model's parameters, stay as they are."""
    plant = Plant("p", time_unit="s")
    plant.add_unit(RatioSplitter("split", simple_model, {"a": 0.3, "b": 0.3, "c": 0.4}))
    plant.add_unit(CSTRUnit("tank", simple_model, 100.0, ["in"], conditions={"T": 293.15}))
    plant.connect("split.a", "tank.in")

    def within(fitted, **held):
        params = plant.parameter_values({})
        for name, value in {**fitted, **held}.items():
            params = params.at[plant.parameter_index(name.replace("__", "."))].set(value)
        return within_shared_limits(plant, fitted, params)

    past = {"split.a": 0.9, "split.b": 0.6}
    ran = plant.units["split"]._ratios(jnp.asarray([*simple_model.default_parameters(), 0.9, 0.6]))
    back = within(past)
    assert back == pytest.approx({f"split.{p}": float(ran[p]) for p in "ab"}, rel=1e-11)
    assert sum(back.values()) < 1.0
    assert within({"split.a": 0.9}, split__b=0.4) == pytest.approx({"split.a": 0.6})
    for fitted in ({"split.a": 0.5, "split.b": 0.5}, {plant.parameter_names()[0]: 50.0}):
        assert within(fitted) is fitted


def test_a_fit_that_estimates_the_noise_ends_past_1_as_one_that_is_given_it(simple_model):
    """It warns and gives its result, with the noise it found (#2246)."""
    plant, data, t, y0 = _split_data(simple_model, (0.75, 0.1), noise=0.01)
    bounds = OptimizerConfig(bounds={"split.a": (0.0, 1.0), "split.b": (0.3, 1.0)})

    def fit(sigma):
        with pytest.warns(RuntimeWarning, match="cannot run at: RatioSplitter 'split'.*past 1"):
            return plant.calibrate(data, t, ["split.a", "split.b"], t_span=(0.0, 10.0), y0=y0,
                                   observables=OBSERVED, loss="nll", sigma=sigma, optimizer=bounds)

    assert sum(fit(0.01).params_named.values()) > 1.0
    estimated = fit("estimate")
    ended = estimated.params_named
    assert sum(ended.values()) > 1.0
    # The scatter of the data about what the splitter runs at there, by hand.
    params = plant.parameter_values({name: v / sum(ended.values()) for name, v in ended.items()})
    sol = plant.solve((0.0, 10.0), t_eval=t, params=params, y0=y0)
    fitted = np.stack([np.asarray(sol.C_named(u, "A")) for u in ("tank_a", "tank_b")], axis=1)
    np.testing.assert_allclose(estimated.sigma_estimate, np.sqrt(np.mean((data - fitted) ** 2, axis=0)), rtol=1e-4)


def test_a_profile_over_one_fraction_starts_the_other_within_what_it_leaves(simple_model):
    """0.76 is past 1 beside a ``b`` that starts at 0.3, which each fit finds anew (#2245).
    Beside a ``b`` that is held there, it is refused."""
    plant, data, t, y0 = _split_data(simple_model, (0.75, 0.1))
    options = {"profile_param": "split.a", "grid": np.array([0.74, 0.75, 0.76]), "sigma": 0.01,
               "t_span": (0.0, 10.0), "y0": y0, "observables": OBSERVED}
    profile = plant_profile_likelihood(plant, data, t, ["split.a", "split.b"], **options)
    assert profile.mle == pytest.approx(0.75, abs=1e-3)
    assert [f.params_named["split.b"] for f in profile.fits] == pytest.approx([0.1] * 3, abs=1e-3)
    with pytest.raises(ValueError, match=r"sum to 1\.0.*past 1"):
        plant_profile_likelihood(plant, data, t, ["split.a", plant.parameter_names()[0]], **options)


@pytest.mark.parametrize("transform", ["none", "positive_log", "logit"])
def test_a_profile_near_the_limit_keeps_the_fraction_it_pins(simple_model, transform):
    """Past 1 the splitter scales every fraction, the pinned one too, and the curve went
    flat at 0.13: no upper bound. Held within what is left, each point fits as well as a
    split with that ``a`` can, which from 0.85 on is with all the rest to ``b``."""
    plant, data, t, y0 = _split_data(simple_model, (0.75, 0.2), noise=0.05)
    grid = np.array([0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0])
    profile = plant_profile_likelihood(
        plant, data, t, ["split.a", "split.b"], profile_param="split.a", grid=grid, sigma=0.05,
        t_span=(0.0, 10.0), y0=y0, observables=OBSERVED, transforms={"split.b": transform})

    def loss(a, b):
        params = plant.parameter_values({"split.a": a, "split.b": b})
        sol = plant.solve((0.0, 10.0), t_eval=t, params=params, y0=y0)
        fitted = np.stack([np.asarray(sol.C_named(u, "A")) for u in ("tank_a", "tank_b")], axis=1)
        return 0.5 * np.sum(((data - fitted) / 0.05) ** 2) + data.size * np.log(0.05)

    np.testing.assert_allclose(profile.loss[4:], [loss(a, 1.0 - a) for a in grid[4:]], rtol=1e-6)
    assert 0.65 < profile.ci[0] < 0.7 and 0.8 < profile.ci[1] < 0.85
    for a, fit in zip(grid, profile.fits, strict=True):
        assert fit.params_named["split.b"] <= 1.0 - a + 1e-11


def test_a_profile_leaves_a_gap_where_a_fit_ends_on_a_split_the_plant_cannot_run(simple_model):
    """Beside a ``b`` of at least 0.3 no ``a`` above 0.7 is allowed; the point at 0.76 ran
    at 0.72, fitted best, and was the estimate."""
    plant, data, t, y0 = _split_data(simple_model, (0.75, 0.1))
    with pytest.warns(RuntimeWarning, match=r"split\.a=0\.76 ended on settings.*recorded as a gap"):
        profile = plant_profile_likelihood(
            plant, data, t, ["split.a", "split.b"], profile_param="split.a",
            grid=np.array([0.6, 0.7, 0.76]), sigma=0.01, t_span=(0.0, 10.0), y0=y0,
            observables=OBSERVED, optimizer=OptimizerConfig(bounds={"split.b": (0.3, 1.0)}))
    assert profile.mle == 0.7
    assert profile.fits[2] is None and np.isnan(profile.loss[2])


@pytest.mark.parametrize("least_a", [0.8, 0.0])
def test_a_fit_that_ends_on_fractions_summing_past_1_says_so(simple_model, least_a):
    """Bounds that leave no pair within 1, or none that fits as well as one past it: the
    fit cannot be brought back."""
    with pytest.warns(RuntimeWarning, match=r"cannot run at: RatioSplitter 'split'.*past 1"):
        a, b = _split_fit(simple_model, ["split.a", "split.b"], (0.75, 0.1),
                          bounds={"split.a": (least_a, 1.0), "split.b": (0.3, 1.0)})
    assert a + b > 1.0


@pytest.mark.parametrize("held, truth, refused, least", [
    (0.1, 0.8, False, 0.0), (0.5, 6 / 11, True, 6 / 11), (0.5, 6 / 11, True, 0.0)])
def test_a_fits_settings_are_judged_with_the_values_it_held(simple_model, held, truth, refused, least):
    """``split.b`` is given in ``params=``, not fitted: its value there counts, not the
    0.3 the splitter was built with. In the others the search ends on 0.6, which
    with 0.5 is past 1 and with 0.3 would not be. The 0.5 that is allowed fits worse, so
    the fit warns and does not give it."""
    plant = Plant("p", time_unit="s")
    plant.add_unit(RatioSplitter("split", simple_model, {"a": 0.3, "b": 0.3, "c": 0.4}))
    plant.add_unit(CSTRUnit("tank", simple_model, 100.0, ["in"], conditions={"T": 293.15}))
    plant.connect("split.a", "tank.in")
    plant.add_influent("feed", simple_model.influent({"A": 1.0}, Q=50.0), to="split.in")
    t, y0 = np.linspace(1.0, 10.0, 4), jnp.zeros(plant.initial_state().shape)
    data = plant.solve((0.0, 10.0), t_eval=t, y0=y0, params=plant.parameter_values(
        {"split.a": truth, "split.b": 0.0})).C_named("tank", "A")
    bounds = {"split.a": (least, 1.0)}
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        fit = plant.calibrate(
            np.asarray(data)[:, None], t, ["split.a"], t_span=(0.0, 10.0), y0=y0,
            params=plant.parameter_values({"split.a": 0.45, "split.b": held}),
            observables=[("tank.out", "A")], optimizer=OptimizerConfig(bounds=bounds))
    assert any("cannot run at" in str(w.message) for w in said) is refused
    assert fit.params_named["split.a"] == pytest.approx(0.6 if refused else truth, abs=1e-4)


@pytest.mark.parametrize("high", [1000.0, np.inf])
def test_a_bound_wider_than_the_unit_can_run_at_is_narrowed_to_it(simple_model, high):
    """(0, 1000) is how a positive volume is written: its 0 is neither refused nor
    warned of. A range with a part the unit cannot run at is narrowed with a warning."""
    plant = CASES["cstr_size"].build(simple_model)

    def held(low):
        return _hold_to_unit_limits(
            plant, _PlantParamNamespace(plant), ["tank.volume"], ({"tank.volume": (low, high)}, True),
            np.asarray(plant.default_parameters()))["tank.volume"]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        low, most = held(0.0)
    assert 0.0 < low < 1e-3 and most == (1000.0 if high == 1000.0 else None)
    with pytest.warns(RuntimeWarning, match=r"bounds \(-5\.0, .*'tank\.volume' are wider than its unit"):
        assert held(-5.0) == (low, most)
    with pytest.raises(ValueError, match=r"bounds \(-5\.0, -1\.0\) of 'tank\.volume' hold no value"):
        _hold_to_unit_limits(
            plant, _PlantParamNamespace(plant), ["tank.volume"], ({"tank.volume": (-5.0, -1.0)}, True),
            np.asarray(plant.default_parameters()))


@pytest.mark.parametrize("name", ["split.a", "tank_aeration.setpoint", "dose_dosing.setpoint"])
def test_a_negative_flow_or_setpoint_given_by_name_is_refused(simple_model, name):
    """As it is on the unit it belongs to: a pump, an aeration, a dosing unit."""
    if name == "split.a":
        plant = Plant("p", time_unit="s")
        plant.add_unit(SetpointSplitter("split", simple_model, {"a": 3.0}, remainder_port="b"))
    else:
        plant = CASES["do_setpoint" if "aeration" in name else "feedback_dose"].build(simple_model)
    with pytest.raises(ValueError, match="setpoint"):
        plant.parameter_values({name: -1.0})
    with pytest.raises(ValueError, match="setpoint"):
        plant.solve((0.0, 0.1), params=plant.default_parameters().at[plant.parameter_index(name)].set(-1.0))


@pytest.mark.parametrize("case_id", CASES)
def test_a_limit_found_alone_holds_with_the_other_settings_at_theirs(case_id, build):  # noqa: F811  (the fixture)
    """A fit bounds each free setting by itself, so a unit whose settings constrain
    each other must say what one can be whatever the others are
    (``check_setting_alone``), as the ratio splitter does."""
    plant = build(CASES[case_id])
    base = plant.default_parameters()
    for name, unit in plant.units.items():
        settings_of = getattr(unit, "flow_param_local_names", list)()
        limits = {s: setting_limits(plant, f"{name}.{s}", float(base[plant.parameter_index(f"{name}.{s}")]))
                  for s in settings_of}
        for side in (0, 1):
            unit.check_setting_values({s: pair[side] for s, pair in limits.items() if pair[side] is not None})


@pytest.mark.parametrize(("case_id", "name", "at", "round_off"), [
    ("aerated_tank", "tank.kla", 0.0, -1e-17),
    ("ideal_clarifier", "clar.capture_efficiency", 1.0, 1e-12),
    ("ideal_clarifier", "clar.capture_efficiency", 0.0, 0.3 - 0.1 - 0.2),
    ("ratio_splitter", "split.a", 1.0, 1e-12),
])
def test_round_off_at_a_limit_is_the_limit(simple_model, case_id, name, at, round_off):
    """An optimizer or a sum of fractions ends there. By name and in a vector it is
    taken, and solved as at the limit; a millionth past it is refused."""
    plant = CASES[case_id].build(simple_model)
    i = plant.parameter_index(name)
    ends = []
    for value in (at, at + round_off):
        params = plant.parameter_values({name: value})
        assert float(params[i]) == value
        ends.append(np.asarray(plant.solve((0.0, 0.1), params=params).state[-1]))
    np.testing.assert_allclose(ends[1], ends[0], rtol=1e-9, atol=1e-12)
    past = at + (1e-6 if round_off > 0 else -1e-6)
    refused = f"(?s)(must be|fractions).*{re.escape(f'{past:g}'[:6])}"
    with pytest.raises(ValueError, match=refused):
        plant.parameter_values({name: past})
    with pytest.raises(ValueError, match=refused):
        plant.solve((0.0, 0.1), params=plant.default_parameters().at[i].set(past))


@dataclasses.dataclass
class _HoursTank(CSTRUnit):
    """A user's unit whose constructor needs what it does not keep."""

    hours: dataclasses.InitVar[float] = dataclasses.field(kw_only=True)

    def __post_init__(self, hours):
        self.volume = self.volume * hours / 24.0
        super().__post_init__()


class _FixedTank(CSTRUnit):
    """A user's unit with a constructor of its own."""

    def __init__(self, name, model):
        super().__init__(name, model, 100.0, ["in"], conditions={"T": 293.15})


@pytest.mark.parametrize("make", [
    lambda m: _HoursTank("tank", m, 100.0, ["in"], conditions={"T": 293.15}, hours=48.0),
    lambda m: _FixedTank("tank", m),
])
def test_a_unit_that_its_settings_cannot_build_again_is_solved_unchecked(simple_model, make):
    plant = Plant("p", time_unit="s")
    plant.add_unit(make(simple_model))
    plant.add_influent("feed", simple_model.influent({"A": 1.0}, Q=1.0), to="tank.in")
    assert np.isfinite(np.asarray(plant.solve((0.0, 1.0)).state)).all()
