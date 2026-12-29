"""BSM1 at the temperature its rate constants hold at.

The benchmark's ASM1 constants hold at 15 degC (Alex et al. 2008). A model may
read them there (``parameter_set="bsm"``, ``bsm2_asm1_model()``) or, as plain
``asm1`` does, as values at 20 degC. With no temperature given every route is
the published BSM1. With an influent temperature only a model that reads them
at 15 degC gives the right rates, and plain ``asm1`` warns.
"""

import math
import warnings

import jax
import numpy as np
import pytest

import aquakin
from aquakin.plant import (
    InfluentExpression,
    Plant,
    plant_fisher_information,
    plant_profile_likelihood,
)
from aquakin.plant.bsm import bsm2_asm1_model, build_bsm1, build_bsm1_closed_loop
from aquakin.plant.misread_constants import misread_constants, warn_misread_constants
from aquakin.plant.spec import check_spec

FEED = {"SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17,
        "SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0}  # fmt: skip
Q = 18446.0

ROUTES = {
    "asm1": lambda: aquakin.load_model("asm1"),
    "bsm2_asm1_model": bsm2_asm1_model,
    "parameter_set": lambda: aquakin.load_model("asm1", parameter_set="bsm"),
}
AT_15 = ["bsm2_asm1_model", "parameter_set"]


def _plant(route, build=build_bsm1, T=None, **options):
    model = ROUTES[route]()
    plant = build(model, use_takacs=False, **options)
    plant.add_influent("feed", model.influent(FEED, Q=Q, T=T))
    return plant


def _derivative(plant):
    """The right-hand side at a developed sludge, where every rate acts."""
    sludge = {"XB_H": 2500.0, "XB_A": 150.0, "XS": 50.0, "SS": 1.0, "SNH": 2.0, "SNO": 8.0,
              "SO": 1.0, "SND": 0.7, "XND": 3.5, "SALK": 4.0}  # fmt: skip
    tanks = {f"tank{i}": sludge for i in range(1, 6)}
    return np.asarray(plant.derivative(plant.state_from_named(tanks, base=plant.initial_state())))


def _ammonia(plant):
    result = plant.steady_state()
    assert bool(result.converged)
    return plant.named_state(result.state)["tank5"]["SNH"]


@pytest.mark.parametrize("build", [build_bsm1, build_bsm1_closed_loop])
@pytest.mark.parametrize("route", AT_15)
def test_bsm1_is_the_same_by_every_route_without_an_influent_temperature(route, build):
    np.testing.assert_array_equal(_derivative(_plant(route, build)), _derivative(_plant("asm1", build)))


@pytest.mark.parametrize("celsius", [10.0, 15.0, 20.0])
def test_the_two_models_that_read_the_constants_at_15_degrees_agree_at_any_temperature(celsius):
    first, second = (_derivative(_plant(route, T=273.15 + celsius)) for route in AT_15)
    np.testing.assert_allclose(first, second, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("route", AT_15)
def test_the_nitrifiers_grow_at_the_published_rate_at_15_degrees_and_slower_below(route):
    """At the plant's own parameters and tank temperature, the maximum growth
    rate the model uses is the published 0.5 1/d; at 10 degC it is that times
    exp(-5 ln(theta))."""
    plant = _plant(route)
    model, tank = plant.units["tank5"].model, plant.units["tank5"]
    muA = float(plant.default_parameters()[plant.parameter_index("asm1.muA")])
    index = model.param_index["muA"]
    ((ln_theta, ref_T),) = [(s, r) for i, s, r, _ in model.temperature_corrections if i == index]

    def growth(kelvin):
        return muA * math.exp(ln_theta * (kelvin - ref_T))

    assert growth(tank.conditions["T"]) == pytest.approx(0.5, rel=1e-12)
    reaction = model.reaction_names.index("aerobic_growth_autotrophs")
    C, params = model.default_concentrations(), model.default_parameters()
    cold, warm = (
        float(model.rates(C, params, {"T": np.asarray([T])}, 0)[reaction]) for T in (283.15, 288.15)
    )
    assert cold / warm == pytest.approx(growth(283.15) / growth(288.15), rel=1e-12)


@pytest.fixture(scope="module")
def plain_ammonia():
    """Plain ``asm1`` without a temperature: the published BSM1
    (``test_bsm1_parameters.py`` checks it against the report)."""
    return _ammonia(_plant("asm1"))


@pytest.mark.parametrize("route", AT_15)
def test_the_steady_state_is_the_published_one_with_and_without_a_feed_at_15_degrees(
    route, plain_ammonia
):
    assert _ammonia(_plant(route, T=288.15)) == pytest.approx(plain_ammonia, rel=1e-8)
    assert _ammonia(_plant(route)) == pytest.approx(plain_ammonia, rel=1e-8)


# --- plain asm1 with an influent temperature ----------------------------------


def _temperature_warnings(run):
    """The messages ``run()`` gives about the temperature the constants hold at."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run()
    return [w for w in caught if w.category is aquakin.ParameterSetWarning]


def _short(plant, **kwargs):
    return plant.solve(t_span=(0.0, 1e-3), t_eval=np.asarray([1e-3]), **kwargs)


SOLVES = {
    "solve": _short,
    "steady_state": lambda plant, **kw: plant.steady_state(**kw),
    "run_to_steady_state": lambda plant, **kw: plant.run_to_steady_state(tol=1.0, **kw),
}


@pytest.mark.parametrize("how", list(SOLVES))
def test_plain_asm1_warns_once_when_the_influent_carries_a_temperature(how):
    """Each way of solving gives the warning, from the caller's own line."""
    plant = _plant("asm1", T=288.15)
    (warning,) = _temperature_warnings(lambda: SOLVES[how](plant))
    assert "influent 'feed' carries a temperature" in str(warning.message)
    assert warning.filename == __file__
    # Warned about, not corrected: the plant is as it was asked for.
    assert plant.units["tank5"].conditions == {"T": 293.15}
    # A compiled plant holds the same constants, so it says the same.
    (compiled,) = _temperature_warnings(lambda: SOLVES[how](plant.compile()))
    assert str(compiled.message) == str(warning.message)
    assert compiled.filename == __file__


_TIMES, _MUA = np.asarray([5e-4, 1e-3]), ["asm1.muA"]
_SPAN = {"t_span": (0.0, 1e-3)}
_FIT = {"target": "tank5", "observed_channels": ["SNH"], **_SPAN,
        "optimizer": aquakin.OptimizerConfig(max_iter=1)}


def _last_ammonia(solution):
    return solution.C_named("tank5", "SNH")[-1:]


#: Calls that trace the parameters themselves, so the solves inside cannot read them.
TRACED = {
    "calibrate": lambda plant: plant.calibrate(np.asarray([10.0, 10.0]), _TIMES, _MUA, **_FIT),
    "fisher": lambda plant: plant_fisher_information(
        plant, [("tank5", ["SNH"])], _TIMES, _MUA, sigma=1.0, **_SPAN),
    "fisher, reverse": lambda plant: plant_fisher_information(
        plant, [("tank5", ["SNH"])], _TIMES, _MUA, sigma=1.0, mode="reverse", **_SPAN),
    "profile": lambda plant: plant_profile_likelihood(
        plant, np.asarray([10.0, 10.0]), _TIMES, ["asm1.muA", "asm1.bA"], grid=[0.5, 0.6],
        profile_param="asm1.muA", sigma=1.0, **_FIT),
    "solve_sensitivity": lambda plant: plant.solve_sensitivity(
        None, _MUA, t_eval=_TIMES, **_SPAN),
    "dynamic_sensitivity": lambda plant: plant.dynamic_sensitivity(
        None, wrt=_MUA, output_fn=_last_ammonia, t_eval=_TIMES, **_SPAN),
}


@pytest.mark.parametrize("how", list(TRACED))
def test_a_fit_and_a_sensitivity_warn_as_a_solve_does(how):
    """They start from known parameters, though they solve with traced ones. The
    warning, an error here, comes before anything is compiled."""
    plant = _plant("asm1", T=288.15)
    with warnings.catch_warnings():
        warnings.simplefilter("error", aquakin.ParameterSetWarning)
        with pytest.raises(aquakin.ParameterSetWarning, match="influent 'feed' carries"):
            TRACED[how](plant)


@pytest.mark.slow
@pytest.mark.parametrize("how", list(TRACED))
def test_a_fit_and_a_sensitivity_warn_once_from_the_callers_line(how):
    (warning,) = _temperature_warnings(lambda: TRACED[how](_plant("asm1", T=288.15)))
    assert "influent 'feed' carries a temperature" in str(warning.message)
    assert warning.filename == __file__


@pytest.mark.slow
def test_a_fit_of_a_plant_that_reads_its_constants_right_says_nothing():
    plant = _plant("asm1", T=None)
    assert _temperature_warnings(lambda: TRACED["solve_sensitivity"](plant)) == []


@pytest.mark.parametrize("build", [build_bsm1, build_bsm1_closed_loop])
def test_the_warning_names_the_constants_their_temperature_and_the_set(build):
    plant = _plant("asm1", build, T=288.15)
    message = misread_constants(plant, plant.default_parameters())
    assert "muA" in message and "hold at 15 °C" in message and "values at 20 °C" in message
    assert 'aquakin.load_model("asm1", parameter_set="bsm")' in message


def test_the_set_a_model_was_loaded_with_runs_as_the_warning_says():
    """BSM1 runs the benchmark's values in the place of a loaded set's, read at
    that set's temperature. The message says how to run the set itself."""
    model = aquakin.load_model("asm1", parameter_set="petersen_2002_zele")
    plant = build_bsm1(model, use_takacs=False)
    plant.add_influent("feed", model.influent(FEED, Q=Q, T=288.15))
    (warning,) = _temperature_warnings(lambda: _short(plant))
    assert "pass params=model.default_parameters() to the solve" in str(warning.message)
    own = model.default_parameters()
    assert _temperature_warnings(lambda: _short(plant, params=own)) == []


def test_an_influent_of_expressions_counts_too():
    model = aquakin.load_model("asm1")
    plant = build_bsm1(model, use_takacs=False)
    plant.add_influent(
        "feed", InfluentExpression(model, Q=Q, T="288.15 + 2*sin(2*pi*t)", composition=FEED)
    )
    assert misread_constants(plant, plant.default_parameters()) is not None


def _message(plant, **params):
    values = plant.parameter_values(params) if params else plant.default_parameters()
    return misread_constants(plant, values)


@pytest.mark.parametrize("build", [build_bsm1, build_bsm1_closed_loop])
def test_a_tank_temperature_given_to_the_builder_counts(build):
    message = _message(_plant("asm1", build, conditions={"T": 288.15}))
    assert message.startswith("tank1, tank2, tank3, tank4, tank5 are set to run at 15 °C.")
    assert "hold at 15 °C" in message and "values at 20 °C" in message
    # Where the model reads the constants, they apply as given.
    assert _message(_plant("asm1", build, conditions={"T": 293.15})) is None


def test_a_temperature_set_on_the_plant_counts():
    plant = _plant("asm1")
    assert _message(plant.set_temperature(10.0)).startswith("tank1, ")
    assert "set to run at 10 °C" in _message(plant)
    assert _message(plant.set_temperature(20.0)) is None
    assert _message(plant.set_temperature(12.0, units=["tank5"])).startswith(
        "tank5 is set to run at 12 °C."
    )


def test_a_temperature_given_as_a_parameter_of_the_run_counts():
    plant = _plant("asm1")
    assert _message(plant) is None
    assert _message(plant, **{"tank3.T": 283.15}).startswith("tank3 is set to run at 10 °C.")


@pytest.mark.parametrize("route", AT_15)
def test_a_model_that_reads_the_constants_at_15_degrees_runs_at_any_temperature(route):
    assert _message(_plant(route).set_temperature(10.0)) is None


@pytest.mark.parametrize(
    "settings", [{"T": 288.15}, {"conditions": {"T": 288.15}}], ids=["influent", "tanks"]
)
def test_a_flowsheet_file_saved_from_plain_asm1_counts(settings, tmp_path):
    _plant("asm1", **settings).to_spec(tmp_path / "flowsheet.yaml")
    read = Plant.from_spec(tmp_path / "flowsheet.yaml")
    assert _message(read) == _message(_plant("asm1", **settings)) is not None


def test_a_saved_flowsheet_is_read_by_the_values_it_lists():
    """One without a temperature is right as it is; a constant changed in the
    file is left out; a file that lists other values is not the benchmark's."""
    assert _message(Plant.from_spec(_plant("asm1").to_spec())) is None
    spec = _plant("asm1", T=288.15).to_spec()
    own = spec["models"]["asm1"]["parameters"]
    own["muA"] = 0.42
    message = _message(Plant.from_spec(spec))
    assert "muH" in message and "muA" not in message
    spec["models"]["asm1"]["parameters"] = {"muH": 4.0, "KS": 10.0}
    assert _message(Plant.from_spec(spec)) is None


def test_a_set_tank_temperature_warns_where_a_solve_starts():
    plant = _plant("asm1", conditions={"T": 288.15})
    (warning,) = _temperature_warnings(lambda: _short(plant))
    assert "tank5 are set to run at 15 °C" in str(warning.message)
    assert warning.filename == __file__


@pytest.mark.parametrize("settings", [{"T": 288.15}, {"conditions": {"T": 288.15}}], ids=["influent", "tanks"])
def test_the_check_says_before_a_run_what_the_run_would_warn_of(settings):
    """``Plant.check`` and, of the flowsheet as saved, ``check_spec`` give the solve's
    message. It is a warning: the plant is still sound."""
    plant = _plant("asm1", **settings)
    (warning,) = _temperature_warnings(lambda: _short(plant))
    checked = plant.check()
    assert checked.ok and checked.warnings == [str(warning.message)]
    assert str(warning.message) in check_spec(plant.to_spec())["warnings"]


@pytest.mark.parametrize("route, T", [("asm1", None), *((r, 288.15) for r in AT_15)])
def test_the_check_says_nothing_where_the_constants_are_read_right(route, T):
    assert _plant(route, T=T).check().warnings == []


def test_a_run_given_constants_of_its_own_is_judged_by_those():
    """The textbook 20 degC values are read where they hold, so nothing is said
    of them; a run that replaces one benchmark value still has the others."""
    plant = _plant("asm1", T=288.15)
    textbook = plant.units["tank5"].model.default_parameters()
    assert _temperature_warnings(lambda: _short(plant, params=textbook)) == []
    message = misread_constants(plant, plant.parameter_values({"asm1.muA": 0.42}))
    assert "muH" in message and "muA" not in message


@pytest.mark.parametrize("route, T", [("asm1", None), *((r, 288.15) for r in AT_15)])
def test_nothing_is_said_where_the_constants_are_read_right(route, T):
    plant = _plant(route, T=T)
    assert misread_constants(plant, plant.default_parameters()) is None


def test_a_plant_on_the_models_own_constants_is_left_alone():
    asm1 = aquakin.load_model("asm1")
    tank = Plant("works", time_unit="d")
    tank.add_unit(aquakin.CSTRUnit("tank", asm1, volume=1000.0, input_port_names=["in"],
                                   conditions={"T": 293.15}))  # fmt: skip
    tank.add_influent("feed", asm1.influent(FEED, Q=Q, T=288.15), to="tank.in")
    assert misread_constants(tank, tank.default_parameters()) is None


def test_traced_parameters_cannot_be_read_and_are_left_alone():
    plant = _plant("asm1", T=288.15)

    @jax.jit
    def run(params):
        warn_misread_constants(plant, params)
        return params.sum()

    assert _temperature_warnings(lambda: run(plant.default_parameters())) == []


@pytest.mark.parametrize("T, count", [(None, 0), (288.15, 1)])
def test_known_parameters_are_read_inside_a_trace_over_something_else(T, count):
    """Jitted over the start, a steady state closes over its parameters: a slice
    of them is a tracer there, though every value is known. The run must work,
    and the warning is given as outside the trace."""
    plant = _plant("asm1", T=T)
    params, y0 = plant.default_parameters(), plant.initial_state()
    shapes = []
    found = _temperature_warnings(
        lambda: shapes.append(
            jax.eval_shape(lambda y: plant.steady_state(params=params, y0=y).state, y0)
        )
    )
    assert shapes[0].shape == y0.shape
    assert len(found) == count


def test_a_variants_own_constant_is_not_taken_for_the_benchmarks(tmp_path):
    """A model that extends ``asm1`` with a corrected constant the set lacks."""
    path = tmp_path / "variant.yaml"
    path.write_text(
        "model: {name: variant, extends: asm1}\n"
        "parameters:\n"
        "  k_extra: {value: 1.0, units: 1/d, temperature: {theta: 1.05, ref_T: 293.15}}\n"
        "reactions:\n"
        "  - {name: extra, rate: 'k_extra * [SND]', stoichiometry: {SND: -1, SNH: 1}}\n"
    )
    model = aquakin.load_model_from_file(path)
    plant = build_bsm1(model, use_takacs=False)
    plant.add_influent("feed", model.influent(FEED, Q=Q, T=288.15))
    message = _message(plant)
    assert "muA" in message and "k_extra" not in message


def test_a_flowsheet_without_tanks_has_nothing_to_read():
    spec = _plant("asm1", T=288.15).to_spec()
    influent = next(u for u, e in spec["units"].items() if e["kind"] == "influent")
    spec["units"] = {u: spec["units"][u] for u in (influent, "inlet_mix")}
    spec["connections"] = [f"{influent}.out -> inlet_mix.fresh"]
    spec["streams"] = {}
    for end in ("influent_endpoint", "effluent_endpoint"):
        spec.pop(end, None)
    assert _message(Plant.from_spec(spec)) is None


def test_the_check_of_a_solve_does_not_rebuild_the_parameter_layout(monkeypatch):
    """Every solve runs it, and a lookup by name rebuilds the layout: 8 ms of a
    50 ms repeated solve."""
    plant = _plant("asm1", T=288.15)
    params = plant.default_parameters()

    def rebuilt(self):
        raise AssertionError("the check looked a parameter up by name")

    monkeypatch.setattr(Plant, "_build_parameter_layout", rebuilt)
    assert misread_constants(plant, params) is not None


def test_the_set_is_not_written_twice_in_a_flowsheet():
    """A model loaded with the set has the benchmark's values as its own, so the
    flowsheet names the set and lists none of them."""
    spec = _plant("parameter_set").to_spec()
    assert spec["models"]["asm1"]["parameter_set"] == "bsm"
    assert "parameters" not in spec["models"]["asm1"]
    assert Plant.from_spec(spec).units["tank5"].conditions == {"T": 288.15}
