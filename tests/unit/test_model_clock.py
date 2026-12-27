"""A model's time unit is that of its rates, and what hides it is named."""

import dataclasses
import warnings
import weakref

import jax
import numpy as np
import pytest

import aquakin
from aquakin.core.nodes import ASTNode, RateFunction
from aquakin.core.per_model import per_model
from aquakin.core.registry import register_rate_function, unregister_rate_function
from aquakin.plant import CSTRUnit, Plant
from aquakin.plant.catalog import shipped_models
from aquakin.utils.units import rate_clocks

LIGHT = """model: {{name: algae, version: "1.0", description: x}}
species: [{{name: X, units: g/m3, default_concentration: 100.0, description: x}}]
conditions: [{{name: I, units: "umol/m2/s", default: 200.0}}]
parameters:
  mu: {{value: 1.6, units: "{mu}"}}
  KI: {{value: 100.0, units: "{KI}"}}
reactions:
  - {{name: growth, description: x, rate: "mu * monod({{I}}, KI) * [X]", stoichiometry: {{X: 1}}}}
"""


def _light(tmp_path, mu="1/d", KI="umol/m2/s"):
    path = tmp_path / "algae.yaml"
    path.write_text(LIGHT.format(mu=mu, KI=KI))
    return aquakin.load_model_from_file(path)


def _tank(model, clock):
    plant = Plant("p", time_unit=clock)
    plant.add_unit(CSTRUnit("tank", model, volume=100.0, input_port_names=["in"],
                            conditions={"I": 200.0}))
    plant.add_influent("feed", model.influent({"X": 0.0}, Q=50.0, units={"Q": "m3/d"}), to="tank.in")
    return plant


@pytest.mark.parametrize("KI", ["umol/m2/s", "umol/(m2*s)", "1/s", "m2/s"])
def test_a_parameter_per_time_that_is_no_rate_constant_hides_no_clock(tmp_path, KI):
    """The model said it had no time unit, so an hourly plant ran its rates 24
    times too fast."""
    model = _light(tmp_path, KI="umol/m2/s")
    assert _light(tmp_path, KI=KI).time_unit == "d"
    solution = _tank(model, "h").solve(t_span=(0.0, 24.0), t_eval=[24.0], rtol=1e-8, atol=1e-10)
    # Washed out at 0.5/d and growing at 1.6 * 2/3 per day, for a day.
    right = 100.0 * np.exp(1.6 * 200.0 / 300.0 - 0.5)
    assert float(solution.state[-1, 0]) == pytest.approx(right, rel=1e-6)
    assert not [i for i in _tank(model, "h").check_units().issues if "time unit" in i.detail]


def test_a_rate_constant_whose_unit_cannot_be_read_is_named(tmp_path):
    """The advice was to declare a unit, which was declared."""
    model = _light(tmp_path, mu="per fortnight")
    assert model.time_unit is None
    (issue,) = [i for i in _tank(model, "d").check().unit_issues if "mu" in i.detail]
    assert "the unit of mu in 'per fortnight' cannot be read" in issue.detail
    assert "taken to be per the plant's time unit" in issue.detail
    assert "declare" not in issue.detail


FACTOR = """model: {{name: t, version: "1.0", description: x}}
species: [{{name: X, units: "{X}", default_concentration: 1.0, description: x}}]
conditions:
  - {{name: T, units: K, default: 293.15}}
  - {{name: I, units: "umol/m2/s", default: 1.0}}
parameters:
  k: {{value: 2.0, units: "{k}"}}
  f: {{value: 1.0, units: "{f}"}}
  KI: {{value: 1.0, units: "umol/m2/s"}}
reactions:
  - {{name: r, description: x, rate: "{rate}", stoichiometry: {{X: -1}}}}
"""


def _factor(tmp_path, rate, f="gVSS/gCOD", k="1/d", X="g/m3"):
    path = tmp_path / "factor.yaml"
    path.write_text(FACTOR.format(rate=rate, f=f, k=k, X=X))
    return aquakin.load_model_from_file(path)


@pytest.mark.parametrize("rate", [
    "k * f**({T} - 293.15) * [X]",
    "k * f * [X]",
    "(f + k) * [X]",
    "(k + f) * [X]",
    "k * f * monod({I}, KI) * [X]",
    "k * f * [X]**f",
    "k * {I} * [X]",
    "k * f * {I} * [X]",
    "k * {I} / (f + {I}) * [X]",
    "k * {I} / (KI + {I}) * f * [X]",
])
def test_a_factor_whose_unit_cannot_be_read_hides_no_clock(tmp_path, rate):
    """The rate constant says 1/d; the model had no clock, and an hourly plant
    ran its rates 24 times too fast."""
    model = _factor(tmp_path, rate)
    assert model.time_unit == "d"
    plant = Plant("p", time_unit="h")
    plant.add_unit(CSTRUnit("tank", model, volume=120.0, input_port_names=["in"],
                            conditions={"I": 0.0, "T": 293.15}))
    plant.add_influent("feed", model.influent({"X": 1.0}, Q=10.0, units={"Q": "m3/d"}), to="tank.in")
    details = [i.detail for i in plant.check_units().issues if "cannot be read" in i.detail]
    if "(f +" in rate or "+ f)" in rate:  # the other term gives the sum its unit
        assert not details
    elif "f" in rate:
        (detail,) = details
        assert "f in 'gVSS/gCOD'" in detail and "'-' for a pure number" in detail


def test_an_hourly_plant_runs_a_temperature_corrected_rate_per_day(tmp_path):
    model = _factor(tmp_path, "k * f**({T} - 293.15) * [X]")
    plant = Plant("p", time_unit="h")
    plant.add_unit(CSTRUnit("tank", model, volume=120.0, input_port_names=["in"],
                            conditions={"I": 0.0, "T": 293.15}))
    plant.add_influent("feed", model.influent({"X": 1.0}, Q=10.0, units={"Q": "m3/d"}), to="tank.in")
    solution = plant.solve(t_span=(0.0, 12.0), t_eval=[12.0], rtol=1e-9, atol=1e-12)
    out, loss = 10.0 / 120.0, 10.0 / 120.0 + 2.0  # per day
    right = out / loss + (1.0 - out / loss) * np.exp(-loss * 0.5)
    assert float(solution.state[-1, 0]) == pytest.approx(right, rel=1e-6)


def _hourly_findings(model):
    plant = Plant("p", time_unit="h")
    plant.add_unit(CSTRUnit("tank", model, volume=120.0, input_port_names=["in"],
                            conditions={"I": 1.0, "T": 293.15}))
    plant.add_influent("feed", model.influent({"X": 1.0}, Q=10.0, units={"Q": "m3/d"}), to="tank.in")
    return [i.detail for i in plant.check().unit_issues]


def test_an_unreadable_rate_constant_is_named_though_another_parameter_gives_a_clock(tmp_path):
    model = _factor(tmp_path, "k * f * exp(-KI * {I}) * [X]", f="1/s", k="per day")
    assert any("k in 'per day' cannot be read" in d for d in _hourly_findings(model))


def test_a_condition_on_another_clock_than_the_rate_constants_is_named(tmp_path):
    path = tmp_path / "exchange.yaml"
    path.write_text(FACTOR.format(rate="k * [X]", f="m3", k="1/d", X="g/m3")
                    .replace("umol/m2/s", "m3/h")
                    + '  - {name: q, description: x, rate: "{I} / f * [X]", stoichiometry: {X: -1}}\n')
    model = aquakin.load_model_from_file(path)
    assert model.time_unit is None
    assert any("on different time units (d, h)" in d for d in _hourly_findings(model))


def test_a_rate_function_that_declares_no_dimension_hides_no_clock(tmp_path):
    @dataclasses.dataclass(frozen=True)
    class Shape(RateFunction):
        x: ASTNode

        KIND = FUNCTION_NAME = "clock_test_shape"

        @staticmethod
        def op(o):
            return o[0]

    register_rate_function(Shape)
    try:
        assert _factor(tmp_path, "k * clock_test_shape([X])", k="1/d").time_unit == "d"
    finally:
        unregister_rate_function("clock_test_shape")


def _exchange(tmp_path, k="1/d"):
    """A flow through a volume, as conditions give it, beside a decay."""
    path = tmp_path / "exchange.yaml"
    path.write_text("""model: {name: exchange, version: "1.0", description: x}
species: [{name: X, units: g/m3, default_concentration: 1.0, description: x}]
conditions: [{name: I, units: m3/h, default: 1.0}]
parameters: {V: {value: 5.0, units: m3}, k: {value: 0.2, units: "K_UNIT"}}
reactions:
  - {name: q, description: x, rate: "{I} / V * [X]", stoichiometry: {X: -1}}
  - {name: r, description: x, rate: "k * [X]", stoichiometry: {X: -1}}
""".replace("K_UNIT", k))
    return aquakin.load_model_from_file(path)


def _clock_warnings(plant, solves=1):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(solves):
            plant.solve(t_span=(0.0, 1.0), t_eval=[1.0])
    return [str(w.message) for w in caught if "different time units" in str(w.message)]


@pytest.mark.parametrize("clock", ["h", "d"])
def test_solving_a_model_on_two_clocks_warns_once_and_names_both(tmp_path, clock):
    """No conversion is right for both rates, and only plant.check() said so."""
    plant = _tank(_exchange(tmp_path), clock)
    (message,) = _clock_warnings(plant, solves=2)
    assert "model 'exchange'" in message and "(d, h)" in message


def test_solving_a_model_on_one_clock_warns_of_none(tmp_path):
    assert _clock_warnings(_tank(_exchange(tmp_path, k="1/h"), "d")) == []


def test_the_rates_of_every_shipped_model_are_on_one_clock():
    names = [m["name"] for m in shipped_models()]
    clocks = {name: rate_clocks(aquakin.load_model(name))[0] for name in names}
    assert names and {n: c for n, c in clocks.items() if len(c) != 1} == {}


def test_two_clocks_are_named_beside_a_unit_that_cannot_be_read(tmp_path):
    path = tmp_path / "both.yaml"
    path.write_text(LIGHT.format(mu="1/d", KI="umol/m2/s").replace(
        "reactions:", "  k: {value: 0.1, units: 1/h}\n  f: {value: 1.0, units: odd}\nreactions:"
    ) + '  - {name: decay, description: x, rate: "k * f * [X]", stoichiometry: {X: -1}}\n')
    details = [i.detail for i in _tank(aquakin.load_model_from_file(path), "d").check_units().issues]
    assert any("f in 'odd'" in d for d in details)
    assert any("different time units (d, h)" in d for d in details)


def test_a_species_without_a_unit_hides_no_clock(tmp_path):
    assert _factor(tmp_path, "k * monod({I}, KI) * [X]", X="").time_unit == "d"


def test_a_time_constant_beside_an_unreadable_factor_gives_the_clock(tmp_path):
    assert _factor(tmp_path, "f / k * [X]", k="d").time_unit == "d"


@pytest.mark.parametrize("rate", [
    "k * monod({I}, KI) * [X]",
    "k * f * monod({I}, KI) * [X]",
    "k * {I} / (KI + {I}) * [X]",
    "k * {I} * [X]",
])
def test_a_light_term_gives_no_clock_to_an_unreadable_rate_constant(tmp_path, rate):
    assert _factor(tmp_path, rate, k="per fortnight").time_unit is None


@pytest.mark.parametrize("none", ["dimensionless", "unitless", "none"])
def test_a_word_for_no_unit_is_read_as_a_pure_number(tmp_path, none):
    model = _factor(tmp_path, "k * f * [X]", f=none)
    assert aquakin.units_coverage(model).complete and model.check_units() == []


def test_an_unreadable_rate_constant_beside_readable_ones_is_named(tmp_path):
    """It was skipped without a word, and the other rate's clock taken for it."""
    path = tmp_path / "two.yaml"
    path.write_text(LIGHT.format(mu="1/d", KI="umol/m2/s").replace(
        "reactions:", "  k: {value: 0.1, units: per fortnight}\nreactions:"
    ) + '  - {name: decay, description: x, rate: "k * [X]", stoichiometry: {X: -1}}\n')
    model = aquakin.load_model_from_file(path)
    assert model.time_unit == "d"
    (issue,) = [i for i in _tank(model, "h").check().unit_issues if "cannot be read" in i.detail]
    assert "k in 'per fortnight'" in issue.detail
    assert "taken to be per d, which is what the units that can be read say" in issue.detail


def test_rates_on_two_clocks_are_told_so_and_not_to_declare_units(tmp_path):
    path = tmp_path / "mixed.yaml"
    path.write_text(LIGHT.format(mu="1/d", KI="umol/m2/s").replace(
        "reactions:", "  k: {value: 0.1, units: 1/h}\nreactions:"
    ) + '  - {name: decay, description: x, rate: "k * [X]", stoichiometry: {X: -1}}\n')
    details = [i.detail for i in _tank(aquakin.load_model_from_file(path), "d").check_units().issues]
    assert any("its rate constants are on different time units (d, h)" in d for d in details)
    assert not any("declare units" in d for d in details)


def test_a_model_without_units_is_told_to_declare_them(tmp_path):
    issues = _tank(_light(tmp_path, mu="", KI=""), "d").check_units().issues
    assert any("declare units: on its rate constants" in i.detail for i in issues)


@pytest.mark.parametrize("units", ["deg C", "oC", "degF", "g/m3"])
def test_a_temperature_in_an_unknown_unit_is_warned_of_at_load(tmp_path, units):
    """arrhenius() read it in kelvin: at T = 20 the reaction stopped, unnoticed."""
    path = tmp_path / "warm.yaml"
    path.write_text(f"""model: {{name: warm, version: "1.0", description: x}}
species: [{{name: A, units: g/m3, default_concentration: 1.0, description: x}}]
conditions: [{{name: T, units: "{units}", default: 20.0}}]
parameters: {{A0: {{value: 8.0e+8, units: 1/d}}, Ea: {{value: 50000.0, units: J/mol}}}}
reactions:
  - {{name: r, description: x, rate: "arrhenius(A0, Ea) * [A]", stoichiometry: {{A: -1}}}}
""")
    with pytest.warns(UserWarning, match=f"'{units}', which is not a temperature.*Write 'units: K'"):
        aquakin.load_model_from_file(path)


def test_what_is_kept_per_model_is_built_once_and_dropped_with_it(tmp_path):
    store, built = {}, []
    model = _light(tmp_path)
    for _ in range(2):
        assert per_model(store, model, lambda: built.append(1) or len(built)) == 1
    alive = weakref.ref(model)
    del model
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        import gc

        gc.collect()
    assert alive() is None and store == {}


def test_a_rate_constant_per_atmosphere_gives_its_clock(tmp_path):
    """``atm`` could not be read, so the rate was in no check and set no clock."""
    path = tmp_path / "hydrogenation.yaml"
    path.write_text("""model: {name: gas, version: "1.0", description: x}
species: [{name: A, units: mol/L, default_concentration: 1.0, description: x}]
conditions: [{name: p, units: atm, default: 2.0}]
parameters: {k: {value: 0.5, units: L2/mol2/atm/min}}
reactions:
  - {name: r, description: x, rate: "k * {p} * [A] * [A] * [A]", stoichiometry: {A: -1}}
""")
    model = aquakin.load_model_from_file(path)
    assert model.time_unit == "min" and model.check_units() == []
    assert aquakin.units_coverage(model).complete
    assert aquakin.conversion_factor("atm", "kPa") == 101.325


def test_the_clock_is_read_inside_a_traced_function():
    """A solve in a jitted function reads it. ``wats_sewer`` has the power ``2 / 3``
    of literals, which could not be evaluated while tracing."""
    source = aquakin.load_model("wats_sewer")
    model = dataclasses.replace(source)  # whose clock nothing has read yet

    def read(x):
        assert model.time_unit == "d"
        return 2.0 * x

    assert float(jax.jit(read)(3.0)) == 6.0
    assert float(jax.grad(read)(3.0)) == 2.0


def test_a_litre_is_read_in_lower_case_with_any_prefix():
    for upper, lower in (("mg/dL", "mg/dl"), ("g/hL", "g/hl"), ("mg/mL", "mg/ml")):
        assert aquakin.conversion_factor(lower, upper) == 1.0


def test_an_influents_temperature_unit_that_cannot_be_read_is_named(asm1):
    """60 °F was answered with "60.0 reads as Celsius; pass 333.15"."""
    with pytest.raises(ValueError, match="give T in 'degF', which is not a temperature unit"):
        asm1.influent({"SS": 1.0}, Q=1.0, T=60.0, units={"T": "degF"})
    given = asm1.influent({"SS": 1.0}, Q=1.0, T=15.0, units={"T": "degC"})
    assert float(given.T[0]) == pytest.approx(288.15)
