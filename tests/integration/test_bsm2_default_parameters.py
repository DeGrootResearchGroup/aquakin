"""``build_bsm2`` runs the benchmark's own parameters by default: a plain run is
the run with ``params=bsm2_parameters(asm1, adm1)``, and the models' own defaults
are one ``params`` argument away.

The derivative is compared rather than a solve: a solve is a function of the
derivative and the start alone. The published steady state is a ``slow`` test.
"""

import warnings

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant import Plant
from aquakin.plant.bsm import (
    bsm2_warm_start,
    build_bsm1,
    build_bsm1_closed_loop,
    build_bsm2,
)
from aquakin.plant.bsm.bsm2 import (
    BSM2_ASM1_PARAMETERS,
    BSM2_CONSTANT_INFLUENT,
    BSM2_CONSTANT_INFLUENT_T,
    BSM2_Q_REF,
    HydraulicDelay,
    InfluentBypass,
    RejectStorage,
    bsm2_asm1_model,
    bsm2_constant_influent,
    bsm2_parameters,
)
from aquakin.plant.misread_constants import misread_constants
from tests.helpers import write_yaml

# The benchmark's ASM1 values that differ from the model's own (Gernaey et al.
# 2014), typed from the report, not read from the package.
_PUBLISHED = {
    "muH": 4.0, "KS": 10.0, "bH": 0.3, "muA": 0.5,
    "ka": 0.05, "KX": 0.1, "etah": 0.8, "i_XB": 0.08,
}

# BSM2's published open-loop steady state in the last tank (Gernaey et al. 2014).
_TANK5 = {"XB_H": 2242.1, "XB_A": 167.8482, "SNH": 0.1585, "SNO": 9.1948}

_ASM1 = {
    "bsm2_asm1_model": bsm2_asm1_model,
    "asm1": lambda: aquakin.load_model("asm1"),
    "asm1 loaded with the set": lambda: aquakin.load_model("asm1", parameter_set="bsm"),
    "asm1_ammonia_limitation": lambda: aquakin.load_model("asm1_ammonia_limitation"),
}


def _own(asm1, adm1):
    """The models' own defaults, as the docs say to pass them."""
    return jnp.concatenate([asm1.default_parameters(), adm1.default_parameters()])


@pytest.fixture(scope="module")
def bsm2(bsm2_asm1, adm1):
    plant = build_bsm2(bsm2_asm1, adm1)
    plant.add_influent("feed", bsm2_constant_influent(bsm2_asm1, T=BSM2_CONSTANT_INFLUENT_T))
    return plant


def test_the_defaults_are_the_published_kinetics_and_nothing_else(bsm2, bsm2_asm1, adm1):
    defaults = np.asarray(bsm2.default_parameters())
    names = bsm2.parameter_names()
    own = np.asarray(bsm2._coerce_params(_own(bsm2_asm1, adm1)))
    changed = {names[i]: defaults[i] for i in np.flatnonzero(defaults != own)}
    # No digester parameter, flow or kLa moved.
    assert changed == {f"asm1.{name}": value for name, value in _PUBLISHED.items()}


@pytest.mark.parametrize("name", list(_ASM1))
def test_the_defaults_are_bsm2_parameters_whichever_asm1_model_is_given(name, adm1):
    asm1 = _ASM1[name]()
    plant = build_bsm2(asm1, adm1)
    np.testing.assert_array_equal(
        np.asarray(plant.default_parameters()),
        np.asarray(plant._coerce_params(bsm2_parameters(asm1, adm1))),
    )
    assert float(plant.default_parameters()[plant.parameter_index(f"{asm1.name}.muA")]) == 0.5


@pytest.mark.parametrize("options", [
    {"do_control": True},
    {"reject": RejectStorage(control=True), "bypass": InfluentBypass(),
     "hydraulic_delay": HydraulicDelay(), "carbon": None},
    {"temperature_model": aquakin.HeatBalanceTemperature(), "do_temperature_correction": True},
], ids=["do_control", "storage_bypass_delay_no_carbon", "temperature"])
def test_the_defaults_hold_under_every_builder_option(options, bsm2_asm1, adm1):
    plant = build_bsm2(bsm2_asm1, adm1, **options)
    np.testing.assert_array_equal(
        np.asarray(plant.default_parameters()),
        np.asarray(plant._coerce_params(bsm2_parameters(bsm2_asm1, adm1))),
    )


@pytest.fixture(scope="module")
def fast_adm1(tmp_path_factory):
    """ADM1 with faster acetate uptake than BSM2's 8 per day."""
    return aquakin.load_model_from_file(write_yaml(tmp_path_factory.mktemp("adm1"), """\
        model: {name: fast_adm1, extends: adm1}
        parameters: {k_m_ac: {value: 10.0, units: "1/d"}}
        """))


def test_a_digester_model_of_other_values_keeps_them(bsm2_asm1, fast_adm1):
    """The digester runs the ADM1 model's own defaults, as ``bsm2_parameters`` has it."""
    plant = build_bsm2(bsm2_asm1, fast_adm1)
    defaults = np.asarray(plant.default_parameters())
    assert defaults[plant.parameter_index("fast_adm1.k_m_ac")] == 10.0
    np.testing.assert_array_equal(
        defaults, np.asarray(plant._coerce_params(bsm2_parameters(bsm2_asm1, fast_adm1)))
    )


def test_a_plain_run_is_the_run_with_the_benchmark_set(bsm2_asm1, adm1):
    """And the models' own defaults are another run: with the feed and the flows
    the same, a tank's derivative differs by its reactions alone."""
    plant = build_bsm2(bsm2_asm1, adm1)
    plant.add_influent("feed", bsm2_constant_influent(bsm2_asm1))  # the tanks at 15 degC
    y = bsm2_warm_start(plant)
    benchmark = bsm2_parameters(bsm2_asm1, adm1)
    own = _own(bsm2_asm1, adm1)
    plain = plant.derivative(y)
    np.testing.assert_array_equal(np.asarray(plain), np.asarray(plant.derivative(y, benchmark)))

    n = bsm2_asm1.n_params
    C = plant.states_by_unit(y)["tank3"]
    fields = {"T": jnp.asarray([288.15])}
    reactions = [bsm2_asm1.dCdt(C, p[:n], fields, 0) for p in (own, benchmark)]
    moved = plant.states_by_unit(plant.derivative(y, own) - plain)["tank3"]
    # atol: the rounding of terms near 1e5 g/m3/d that cancel in the difference.
    np.testing.assert_allclose(
        np.asarray(moved), np.asarray(reactions[0] - reactions[1]), rtol=1e-8, atol=1e-8
    )
    # The faster nitrifiers of asm1's own muA (0.8, not 0.5 per day) take up more ammonia.
    assert float(moved[bsm2_asm1.species_index["SNH"]]) < -10.0


@pytest.mark.slow
def test_a_plain_run_reaches_the_published_steady_state(bsm2, bsm2_asm1, adm1):
    ss = bsm2.steady_state(y0=bsm2_warm_start(bsm2))
    assert bool(ss.converged)
    tank5 = bsm2.named_state(ss.state)["tank5"]
    for species, published in _TANK5.items():
        # rel 1e-3: the published ammonia has four figures.
        assert tank5[species] == pytest.approx(published, rel=1e-3), species
    # The models' own defaults, for what they are: 0.105 g N/m3 of ammonia.
    own = bsm2.steady_state(params=_own(bsm2_asm1, adm1), y0=bsm2_warm_start(bsm2))
    assert round(bsm2.named_state(own.state)["tank5"]["SNH"], 3) == 0.105


def _with_a_warm_feed(asm1, adm1):
    plant = build_bsm2(asm1, adm1)
    plant.add_influent("feed", asm1.influent(BSM2_CONSTANT_INFLUENT, Q=BSM2_Q_REF, T=288.15))
    return plant


def test_plain_asm1_under_a_feed_with_a_temperature_warns_and_its_advice_works(adm1):
    """Plain ``asm1`` reads the benchmark's 15 degC constants as values at 20 degC. The
    message gives two ways out; each is followed as written."""
    asm1 = aquakin.load_model("asm1")
    plant = _with_a_warm_feed(asm1, adm1)
    (message,) = plant.check().warnings
    assert "hold at 15 °C" in message and "values at 20 °C" in message
    # The set recorded at 15 degC.
    loaded = aquakin.load_model("asm1", parameter_set="bsm")
    assert _with_a_warm_feed(loaded, adm1).check().warnings == []
    # The models' own constants: the expression is evaluated as printed.
    code = message.split("pass params=")[1].split(" (each model")[0]
    params = eval(code, {"jnp": jnp, "asm1": asm1, "adm1": adm1})
    full = plant._coerce_params(params)
    np.testing.assert_array_equal(np.asarray(full), np.asarray(plant._coerce_params(_own(asm1, adm1))))
    assert misread_constants(plant, full) is None


def test_bsm2_as_built_reads_its_constants_right(bsm2):
    assert misread_constants(bsm2, bsm2.default_parameters()) is None


def test_the_set_round_trips_through_a_spec(adm1):
    asm1 = aquakin.load_model("asm1")
    plant = build_bsm2(asm1, adm1)
    plant.add_influent("feed", bsm2_constant_influent(asm1))
    spec = plant.to_spec()
    assert _PUBLISHED.items() <= spec["models"]["asm1"]["parameters"].items()
    assert "parameters" not in spec["models"]["adm1"]
    np.testing.assert_array_equal(
        np.asarray(Plant.from_spec(spec).default_parameters()),
        np.asarray(plant.default_parameters()),
    )


@pytest.fixture(scope="module")
def slow_nitrifiers(tmp_path_factory):
    """ASM1 with the benchmark's set but slower nitrifiers, and the
    heterotrophs' decay left at asm1's own 0.62 per day, not the set's 0.3."""
    values = {**BSM2_ASM1_PARAMETERS, "muA": 0.4}
    del values["bH"]
    lines = "".join(f"  {name}: {{value: {value}}}\n" for name, value in values.items())
    return aquakin.load_model_from_file(write_yaml(
        tmp_path_factory.mktemp("asm1"),
        f"model: {{name: my_asm1, extends: asm1}}\nparameters:\n{lines}"))


def _built(build):
    """The plant ``build()`` makes and the parameter-set warnings it gives."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        plant = build()
    return plant, [w for w in caught if w.category is aquakin.ParameterSetWarning]


@pytest.mark.parametrize("build", [
    lambda m, adm1: build_bsm2(bsm2_asm1_model(m), adm1),
    lambda m, adm1: build_bsm1(m),
    lambda m, adm1: build_bsm1_closed_loop(m),
], ids=["bsm2", "bsm1", "bsm1_closed_loop"])
def test_replacing_a_value_of_the_users_warns_and_the_advice_runs_it(build, slow_nitrifiers, adm1):
    plant, (warning,) = _built(lambda: build(slow_nitrifiers, adm1))
    message = str(warning.message)
    assert warning.filename == __file__
    # Only the chosen value: bH is asm1's own, and the rest are the benchmark's.
    assert "values of model 'my_asm1': muA 0.4 by 0.5. To run" in message
    code = message.split("pass params=")[1].split(" (each model")[0].removesuffix(" to the solve.")
    given = eval(code, {"jnp": jnp, "my_asm1": slow_nitrifiers, "model": slow_nitrifiers, "adm1": adm1})
    at = plant.parameter_index("my_asm1.muA")
    assert float(plant.default_parameters()[at]) == 0.5
    assert float(plant._coerce_params(given)[at]) == 0.4


@pytest.mark.parametrize("name", list(_ASM1))
@pytest.mark.parametrize("build", [build_bsm1, build_bsm1_closed_loop, build_bsm2])
def test_replacing_asm1s_own_defaults_says_nothing(build, name):
    model = _ASM1[name]()
    assert _built(lambda: build(model))[1] == []


def test_a_published_set_that_is_replaced_is_named():
    model = aquakin.load_model("asm1", parameter_set="petersen_2002_zele")
    _, (warning,) = _built(lambda: build_bsm2(model))
    assert "muA 0.31 by 0.5" in str(warning.message)
