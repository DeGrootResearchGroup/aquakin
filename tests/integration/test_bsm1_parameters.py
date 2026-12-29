"""The BSM1 benchmark's ASM1 parameter set: ``build_bsm1``'s default,
``bsm1_parameters`` and its place in a flowsheet spec (``models.<name>.parameters``).

The shipped ``asm1`` defaults are the textbook 20 °C set; the benchmark defines
BSM1 with its own (Alex et al. 2008), and only with it does the plant reach the
published open-loop steady state.
"""

import numpy as np
import pytest

import aquakin
from aquakin.plant import Aeration, Plant
from aquakin.plant.bsm import bsm1_parameters, build_bsm1
from aquakin.plant.bsm.bsm2 import BSM2_ASM1_PARAMETERS
from aquakin.plant.spec import SpecError, spec_fingerprint, spec_inputs, write_spec

# The BSM1 ASM1 parameters that differ from the textbook defaults (Alex et al.
# 2008, Table 2.2), as the report prints them.
_PUBLISHED = {
    "muH": 4.0, "KS": 10.0, "bH": 0.3, "muA": 0.5,
    "ka": 0.05, "KX": 0.1, "etah": 0.8, "i_XB": 0.08,
}

# The open-loop steady state under the constant influent (Alex et al. 2008,
# Table 3.1), to the digits the report prints.
_STEADY = {
    ("tank5", "SO"): 0.49094,
    ("tank5", "SNO"): 10.415,
    ("tank5", "SNH"): 1.7333,
    ("tank1", "XB_H"): 2551.8,
}

_FEED = {"SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17,
         "SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0}


@pytest.fixture(scope="module")
def bsm1(asm1):
    plant = build_bsm1(asm1, settler_interface_flux="takacs")
    plant.add_influent("feed", asm1.influent(_FEED, Q=18446.0))
    return plant


def test_build_bsm1_defaults_to_the_published_kinetics_and_nothing_else(asm1, bsm1):
    defaults = np.asarray(bsm1.default_parameters())
    for name, value in _PUBLISHED.items():
        assert defaults[bsm1.parameter_index(f"asm1.{name}")] == value
    # Against the model's own defaults (padded with the plant's flow setpoints),
    # only ASM1 parameters moved: no flow or kLa.
    own = np.asarray(bsm1._coerce_params(asm1.default_parameters()))
    changed = {bsm1.parameter_names()[i] for i in np.flatnonzero(defaults != own)}
    assert {f"asm1.{n}" for n in _PUBLISHED} <= changed
    assert all(name.startswith("asm1.") for name in changed)
    np.testing.assert_array_equal(np.asarray(bsm1_parameters(bsm1)), defaults)


def test_the_default_bsm1_reaches_the_published_open_loop_steady_state(bsm1):
    ss = bsm1.steady_state()
    assert bool(ss.converged)
    named = bsm1.named_state(ss.state)
    for (tank, species), published in _STEADY.items():
        # rel 1e-4: the report prints five significant figures.
        assert named[tank][species] == pytest.approx(published, rel=1e-4), (tank, species)


def test_the_models_own_defaults_are_one_params_argument_away(asm1, bsm1):
    """``params=model.default_parameters()`` runs the textbook 20 °C set, whose
    tank-5 ammonia is far below the benchmark's 1.73."""
    ss = bsm1.steady_state(params=asm1.default_parameters())
    assert bool(ss.converged)
    assert round(bsm1.named_state(ss.state)["tank5"]["SNH"], 2) == 0.46


def test_the_benchmark_set_round_trips_through_a_spec(bsm1):
    spec = bsm1.to_spec()
    assert spec["models"]["asm1"]["parameters"] == {
        name: float(value) for name, value in BSM2_ASM1_PARAMETERS.items()
    }
    rebuilt = Plant.from_spec(spec)
    np.testing.assert_array_equal(
        np.asarray(rebuilt.default_parameters()), np.asarray(bsm1.default_parameters())
    )


def test_a_spec_refuses_a_parameter_its_model_does_not_have(bsm1):
    spec = bsm1.to_spec()
    spec["models"]["asm1"]["parameters"]["muh"] = 4.0
    with pytest.raises(SpecError, match=r"models.asm1.parameters: 'muh' is not a parameter.*'muH'"):
        Plant.from_spec(spec)


@pytest.mark.parametrize("value", ["4", True, float("inf")])
def test_writing_a_spec_refuses_a_parameter_that_is_no_finite_number(bsm1, tmp_path, value):
    spec = bsm1.to_spec()
    spec["models"]["asm1"]["parameters"]["muH"] = value
    with pytest.raises(SpecError, match=r"models.asm1.parameters.muH: .* is not a finite number"):
        write_spec(spec, tmp_path / "flowsheet.yaml")


def test_a_written_spec_keeps_the_set_and_its_fingerprint_counts_it(bsm1, tmp_path):
    written = write_spec(bsm1.to_spec(), tmp_path / "flowsheet.yaml")
    assert written["models"]["asm1"]["parameters"]["muH"] == 4.0
    assert Plant.from_spec(tmp_path / "flowsheet.yaml").default_parameters()[
        bsm1.parameter_index("asm1.muH")
    ] == 4.0
    without = dict(written, models={"asm1": {
        k: v for k, v in written["models"]["asm1"].items() if k != "parameters"}})
    assert "parameters:asm1" in spec_inputs(written, base_dir=tmp_path)
    assert "parameters:asm1" not in spec_inputs(without, base_dir=tmp_path)
    assert spec_fingerprint(written, base_dir=tmp_path) != spec_fingerprint(without, base_dir=tmp_path)


def test_a_model_without_the_asm1_names_keeps_its_own_defaults():
    asm3 = aquakin.load_model("asm3")  # names its oxygen SO2 and its kinetics its own way
    aeration = {f"tank{i}": Aeration(kla=240.0, species="SO2") for i in (3, 4, 5)}
    plant = build_bsm1(asm3, use_takacs=False, aeration=aeration)
    np.testing.assert_array_equal(
        np.asarray(plant.default_parameters()),
        np.asarray(plant._coerce_params(asm3.default_parameters())),
    )
    assert "parameters" not in plant.to_spec()["models"]["asm3"]


def test_bsm1_parameters_refuse_a_model_without_the_asm1_names():
    asm3 = aquakin.load_model("asm3")  # names its oxygen SO2 and its kinetics its own way
    aeration = {f"tank{i}": Aeration(kla=240.0, species="SO2") for i in (3, 4, 5)}
    plant = build_bsm1(asm3, use_takacs=False, aeration=aeration)
    with pytest.raises(ValueError, match=r"needs an ASM1-named model.*'asm3' lacks 'KOH', 'KNO', 'etag'"):
        bsm1_parameters(plant)


def test_writing_a_spec_refuses_parameters_that_are_not_a_mapping(bsm1, tmp_path):
    spec = bsm1.to_spec()
    spec["models"]["asm1"]["parameters"] = [4.0]
    with pytest.raises(SpecError, match=r"models.asm1.parameters must map parameter names to numbers"):
        write_spec(spec, tmp_path / "flowsheet.yaml")


def test_the_bsm1_template_and_a_frozen_study_of_it_keep_the_benchmark_set(tmp_path):
    from aquakin.study import freeze_study, new_project

    # The template loads asm1 with the benchmark's set, its tanks at the 15 degC it holds at.
    bsm1 = build_bsm1(aquakin.load_model("asm1", parameter_set="bsm"))
    new_project(tmp_path, "bsm1")
    template = Plant.from_spec(tmp_path / "flowsheet.yaml")
    np.testing.assert_array_equal(
        np.asarray(template.default_parameters()), np.asarray(bsm1.default_parameters())
    )
    freeze_study(tmp_path / "studies" / "steady")
    snapshot = Plant.from_spec(tmp_path / "studies" / "steady" / "snapshot" / "flowsheet.yaml")
    np.testing.assert_array_equal(
        np.asarray(snapshot.default_parameters()), np.asarray(bsm1.default_parameters())
    )
    assert float(bsm1.default_parameters()[bsm1.parameter_index("asm1.muH")]) == 4.0
    assert {template.units[f"tank{i}"].conditions["T"] for i in range(1, 6)} == {288.15}


def test_the_bsm1_template_gives_the_derivative_of_the_plain_builders_plant(bsm1, tmp_path):
    from aquakin.study import new_project

    new_project(tmp_path, "bsm1")
    template = Plant.from_spec(tmp_path / "flowsheet.yaml")
    y = np.asarray(template.initial_state())
    y = y + 5.0 * np.abs(np.sin(np.arange(y.size)))  # every state present
    plain = build_bsm1(aquakin.load_model("asm1"))
    plain.add_influent("feed", bsm1.influents["feed"])
    np.testing.assert_array_equal(np.asarray(template.derivative(y)), np.asarray(plain.derivative(y)))
