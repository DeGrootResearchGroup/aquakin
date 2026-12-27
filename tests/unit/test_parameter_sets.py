"""Published parameter sets: their files, and loading a model with one.

``aquakin.load_model(name, parameter_set=...)`` gives a model a set's constants
as its defaults, at the temperature the paper gives them for. The rates are
checked against ``k(T) = k0 exp(b (T - T0))`` worked by hand from the paper's
numbers.
"""

import math
import warnings
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
import yaml

import aquakin
from aquakin.plant import CSTRUnit, Plant
from aquakin.plant._builder_support import reactor_conditions
from aquakin.plant.bsm import bsm2_asm1_model, build_bsm1
from aquakin.plant.bsm.bsm2 import BSM2_ASM1_PARAMETERS, bsm2_asm1_parameter_vector
from aquakin.plant.catalog import unit_settings
from aquakin.schema import loader, parameter_sets
from aquakin.schema.loader import shipped_model_data, shipped_model_names
from aquakin.schema.parameter_sets import (
    _parse_set,
    apply_parameter_set,
    parameter_set_cautions,
)
from tests.helpers import published_set

SHIPPED = [s for m in shipped_model_names() for s in aquakin.parameter_sets(m) if s.model == m]
SETS = [(s.model, s.name) for s in SHIPPED]


def _set(**fields):
    """A set file's text, parsed: a small valid set of ``asm3`` by default."""
    body = {
        "model": "asm3",
        "source": "A paper, Table 1",
        "wastewater": "municipal",
        "temperature": {"value": 20, "units": "degC"},
        "covers": "partial",
        "values": {"KS": 5.0},
        **fields,
    }
    return _parse_set(yaml.safe_dump(body), body["model"], "mine")


def _defaults(model):
    values = np.asarray(model.default_parameters())
    return {name: float(values[model.param_index[name]]) for name in model.parameters}


def _summary_lines(model):
    """The summary's line for each parameter."""
    lines = model.summary().splitlines()
    return {x.split(" = ")[0].strip(): x for x in lines if " = " in x}


def _rates(model, params, kelvin):
    arrays = {"T": jnp.asarray([kelvin])}
    return np.asarray(model.rates(model.default_concentrations(), params, arrays, 0))


@pytest.fixture(scope="module")
def bsm():
    return aquakin.load_model("asm1", parameter_set="bsm")


# --- the shipped sets -------------------------------------------------------


@pytest.mark.parametrize(("model", "name"), SETS)
def test_a_shipped_set_s_values_are_the_loaded_model_s_defaults(model, name):
    """Every value of the set, and no other parameter, is what the set says; the
    shipped model keeps its own."""
    before = _defaults(aquakin.load_model(model))
    with warnings.catch_warnings():
        # What a set warns about is tested by itself; here only its values are.
        warnings.simplefilter("ignore", aquakin.ParameterSetWarning)
        loaded = aquakin.load_model(model, parameter_set=name)
    published = {k: v.value for k, v in loaded.parameter_set.values.items()}
    assert _defaults(loaded) == {**before, **published}
    assert _defaults(aquakin.load_model(model)) == before


def test_the_benchmark_set_is_the_report_s_tables():
    """Alex et al. (2008), Tables 2 and 3, transcribed here apart from the file."""
    bsm_set = published_set("asm1", "bsm")
    assert {k: v.value for k, v in bsm_set.values.items()} == {
        "Y_A": 0.24, "Y_H": 0.67, "f_P": 0.08, "i_XB": 0.08, "i_XP": 0.06,
        "muH": 4.0, "KS": 10.0, "KOH": 0.2, "KNO": 0.5, "bH": 0.3, "etag": 0.8, "etah": 0.8,
        "kh": 3.0, "KX": 0.1, "muA": 0.5, "KNH_A": 1.0, "bA": 0.05, "KOA": 0.4, "ka": 0.05,
    }  # fmt: skip
    assert (bsm_set.temperature, bsm_set.covers) == (15.0, "complete")


@pytest.mark.parametrize("celsius", [10.0, 15.0, 20.0])
def test_koch_s_rates_follow_the_paper_s_temperature_dependence(asm3_koch, celsius):
    """Hydrolysis, storage and nitrifier growth: the ratio to the shipped model
    at 20 degC is the ratio of the constants at the paper's exp(b (T - 20)),
    with the terms of each rate that Koch's affinities change worked by hand."""
    asm3 = aquakin.load_model("asm3")
    shipped = _rates(asm3, asm3.default_parameters(), 293.15)
    rates = _rates(asm3_koch, asm3_koch.default_parameters(), 273.15 + celsius)
    C = dict(zip(asm3.species, np.asarray(asm3.default_concentrations()), strict=True))

    def monod(s, k):
        return s / (s + k)

    expected = {
        "Hydrolysis": 9.0 / 3.0 * math.exp(0.04 * (celsius - 20)),
        "Aerobic_storage_of_XSTO": 12.0 / 5.0 * math.exp(0.07 * (celsius - 20))
        * monod(C["SS"], 10.0) / monod(C["SS"], 2.0),
        "Growth_of_autotrophic_nitrifying_organisms": 1.3 / 1.0 * math.exp(0.105 * (celsius - 20))
        * monod(C["SNH4"], 1.4) / monod(C["SNH4"], 1.0),
    }  # fmt: skip
    for reaction, ratio in expected.items():
        i = asm3.reaction_names.index(reaction)
        assert rates[i] / shipped[i] == pytest.approx(ratio, rel=1e-12), reaction


@pytest.mark.parametrize("kelvin", [283.15, 288.00808, 288.15, 293.15])
def test_the_benchmark_set_gives_the_bsm2_functions_rates(bsm, kelvin):
    """Bit-identical to the 15 degC model and parameter vector BSM2 is built from."""
    bsm2 = bsm2_asm1_model()
    np.testing.assert_array_equal(
        _rates(bsm, bsm.default_parameters(), kelvin),
        _rates(bsm2, bsm2_asm1_parameter_vector(bsm2), kelvin),
    )


def test_the_benchmark_functions_read_the_set(bsm):
    assert _defaults(bsm) == BSM2_ASM1_PARAMETERS


def test_bsm1_runs_the_benchmark_set_at_the_benchmark_temperature(bsm, asm1):
    """``build_bsm1`` on a model loaded with the set is the default BSM1: the
    same derivative, not the 15 degC rates carried to the model's 20 degC."""
    derivatives = []
    for model in (asm1, bsm):
        plant = build_bsm1(model)
        plant.add_influent("feed", model.influent({"SS": 69.5, "SNH": 31.56, "SALK": 7.0}, Q=18446.0))
        y0 = plant.initial_state()
        derivatives.append(np.asarray(plant.derivative(y0)))
    np.testing.assert_array_equal(*derivatives)


def test_a_partial_set_leaves_a_builder_s_temperature_at_the_model_s_default():
    """One constant at 12 degC among others at 20 degC names no one temperature
    to run at."""
    pset = _set(temperature={"value": 12, "units": "degC"}, values={"muH": 1.5})
    data = apply_parameter_set(shipped_model_data("asm3"), pset)
    model = loader.compile_model(loader.ModelSpec.model_validate(data))
    model._parameter_set = pset
    assert reactor_conditions(model) == {"T": 293.15}


# --- a user's own value, and listings ----------------------------------------


def test_an_override_on_a_15_degC_set_is_read_at_15_degC(bsm):
    """The value given holds at the set's temperature, and the summary says so."""
    i = bsm.reaction_names.index("aerobic_growth_autotrophs")
    params = bsm.parameter_values({"muA": 1.0})
    at_15 = _rates(bsm, params, 288.15)[i] / _rates(bsm, bsm.default_parameters(), 288.15)[i]
    assert at_15 == pytest.approx(2.0, rel=1e-12)
    line = next(x for x in bsm.summary().splitlines() if x.startswith("    muA = "))
    assert line.startswith("    muA = 0.5 [bsm, at 15 degC, theta from the model's]")


def test_the_summary_tells_the_set_s_values_from_the_model_s():
    data = apply_parameter_set(
        shipped_model_data("asm3"),
        _set(temperature={"value": 288.15, "units": "K"}, values={"muA": 0.7, "KS": 5.0}),
    )
    model = loader.compile_model(loader.ModelSpec.model_validate(data))
    assert "[" not in next(x for x in model.summary().splitlines() if x.startswith("    muA"))
    model._parameter_set = _set(
        values={"muA": 0.7, "KS": 5.0}, temperature={"value": 288.15, "units": "K"}
    )
    lines = _summary_lines(model)
    assert "[mine, at 15 degC, theta from the model's]" in lines["muA"]
    assert "[mine, at 15 degC, not temperature-corrected]" in lines["KS"]
    assert "[model default, at 20 degC]" in lines["muH"]
    assert "[model default]" in lines["KNOX"]


def test_the_summary_says_when_the_paper_states_no_temperature():
    """A corrected constant is then read at the model's own reference, which is
    not the paper's statement; one the model does not correct is read at none."""
    pset = _set(values={"muA": 0.7, "KS": 5.0}, temperature="not stated")
    data = apply_parameter_set(shipped_model_data("asm3"), pset)
    model = loader.compile_model(loader.ModelSpec.model_validate(data))
    model._parameter_set = pset
    lines = _summary_lines(model)
    assert "muA = 0.7 [mine, at an unstated temperature, read at 20 degC, theta from the model's]" in lines["muA"]
    assert "KS = 5 [mine, at an unstated temperature, not temperature-corrected]" in lines["KS"]


def test_printing_a_set_gives_its_source_its_values_and_what_it_is_not(asm3_koch):
    text = str(asm3_koch.parameter_set)
    assert "Koch et al. (2000)" in text
    assert "bH_NOX = 0.1 at 20 degC, theta=1.07251  (from batch tests; 0.15" in text
    assert "It does not mean the model has been validated for that wastewater" in text
    assert repr(asm3_koch.parameter_set).startswith("ParameterSet('koch_2000', model='asm3', partial")


def test_printing_a_set_shows_what_it_builds_on_and_the_other_rate_law():
    text = str(_set(based_on="koch_2000", other_rate_law={"KS": "a Tessier law"},
                    temperature="not stated"))  # fmt: skip
    assert "Based on: koch_2000" in text
    assert "KS = 5 at an unstated temperature" in text
    assert "Another rate law: KS: a Tessier law" in text


# --- loading: caches, fingerprints, variants ---------------------------------


def test_a_model_with_a_set_is_cached_and_the_plain_one_untouched(asm3_koch):
    asm3 = aquakin.load_model("asm3")
    assert aquakin.load_model("asm3", parameter_set="koch_2000") is asm3_koch
    assert asm3 is not asm3_koch
    assert asm3.parameter_set is None
    assert asm3._aquakin_source.fingerprint == loader.model_fingerprint(
        loader.shipped_model_text("asm3"), "asm3"
    )


def test_a_flowsheet_file_does_not_drop_the_set(asm3_koch):
    """A flowsheet names the set beside the model, rather than being written as
    the plain shipped model; a unit's settings alone, which could not name it,
    are refused."""
    plant = Plant("p", time_unit="d")
    plant.add_influent("feed", asm3_koch.influent({"SS": 60.0}, Q=100.0))
    assert plant.to_spec()["models"]["asm3"]["parameter_set"] == "koch_2000"
    tank = CSTRUnit("tank", asm3_koch, 1000.0, ["in"], conditions={"T": 293.15})
    with pytest.raises(ValueError, match=r"'asm3' is not a shipped model.* with a parameter set"):
        unit_settings(tank)


def test_a_variant_takes_its_base_s_sets_and_warns_of_a_changed_rate():
    assert aquakin.parameter_sets("asm1_ammonia_limitation") == aquakin.parameter_sets("asm1")
    # Heterotroph growth has an ammonia term there; decay, hydrolysis and the
    # nitrifiers are asm1's.
    message = r"'asm1_ammonia_limitation' changes a rate that uses muH, KS, KOH, KNO, etag\.$"
    for _ in range(2):  # also when it comes from the cache
        with pytest.warns(aquakin.ParameterSetWarning, match=message) as caught:
            model = aquakin.load_model("asm1_ammonia_limitation", parameter_set="bsm")
        assert caught[0].filename == __file__
    assert _defaults(model)["muH"] == 4.0
    assert "Caution: Parameter set 'bsm' was published for 'asm1'." in model.summary()


def _variant(tmp_path, **body):
    path = tmp_path / "variant.yaml"
    path.write_text(yaml.safe_dump({"model": {"name": "mine", "extends": "asm3"}, **body}))
    return path


def test_a_file_that_extends_a_model_takes_its_sets_without_a_warning(tmp_path):
    """Its unchanged rates bring no warning, and the set's value replaces the file's."""
    path = _variant(tmp_path, parameters={"KS": {"value": 3.0}, "fSI": {"value": 1e-10}})
    with warnings.catch_warnings():
        warnings.simplefilter("error", aquakin.ParameterSetWarning)
        model = aquakin.load_model_from_file(path, parameter_set="koch_2000")
    values = _defaults(model)
    assert (values["KS"], values["fSI"]) == (10.0, 1e-10)


def test_a_set_on_a_variant_written_per_hour_gives_the_same_rates(tmp_path):
    """The variant restates every rate constant in 1/h, so the set's per-day
    values are converted: each reaction runs at 1/24 of its per-day rate, away
    from the reference temperature too."""
    per_day = aquakin.load_model("asm3", parameter_set="koch_2000")
    shipped = shipped_model_data("asm3")["parameters"]
    hourly = {
        name: {"value": entry["value"] / 24, "units": entry["units"].replace("1/d", "1/h")}
        for name, entry in shipped.items()
        if "1/d" in entry.get("units", "")
    }
    assert len(hourly) >= 10
    with warnings.catch_warnings():
        warnings.simplefilter("error", aquakin.ParameterSetWarning)
        model = aquakin.load_model_from_file(
            _variant(tmp_path, parameters=hourly), parameter_set="koch_2000"
        )
    assert (per_day.time_unit, model.time_unit) == ("d", "h")
    C = per_day.default_concentrations()
    day, hour = (
        np.asarray(m.dCdt(C, m.default_parameters(), m.default_conditions().with_(T=T).fields, 0))
        for T in (per_day.default_conditions().fields["T"][0] - 8.0,)
        for m in (per_day, model)
    )
    assert np.abs(day).max() > 1.0
    np.testing.assert_allclose(24 * hour, day, rtol=1e-12)
    # What the model says of the set is in its own units.
    name = "bH_O2"
    assert model.parameter_set.values[name].value == pytest.approx(
        per_day.parameter_set.values[name].value / 24, rel=1e-15
    )


@pytest.mark.parametrize("units", ["mol/m3", "furlongs", ""])
def test_a_set_value_whose_unit_cannot_be_converted_is_warned_of(tmp_path, units):
    path = _variant(tmp_path, parameters={"KS": {"units": units}})
    shown = units or "no unit"
    with pytest.warns(aquakin.ParameterSetWarning, match=rf"as published: KS \(\S+ there, {shown} here\)"):
        model = aquakin.load_model_from_file(path, parameter_set="koch_2000")
    assert _defaults(model)["KS"] == 10.0


def test_a_variant_without_one_of_the_constants_is_refused(tmp_path):
    asm3 = shipped_model_data("asm3")
    uses = [r["name"] for r in asm3["reactions"] if "autotroph" in r["name"] or "_XA" in r["name"]]
    path = _variant(tmp_path, remove={"parameters": ["muA"], "reactions": uses})
    with pytest.raises(ValueError, match="does not fit model 'mine', which has no parameter 'muA'"):
        aquakin.load_model_from_file(path, parameter_set="koch_2000")


def test_a_rate_only_respelled_is_not_a_changed_one():
    """Spacing, and a named expression written out in place, compare equal."""
    base, data = shipped_model_data("asm3"), shipped_model_data("asm3")
    reaction = next(r for r in data["reactions"] if r["name"] == "Aerobic_storage_of_XSTO")
    expressions = data["expressions"]
    named = next(name for name in expressions if name in reaction["rate"])
    reaction["rate"] = "  " + reaction["rate"].replace(named, f"( {expressions[named]} )")
    assert parameter_set_cautions(_set(), data, base) == ()
    reaction["rate"] += " * 2"
    assert "changes a rate that uses KS." in parameter_set_cautions(_set(), data, base)[0]


def test_an_activity_model_and_a_set_are_both_applied(monkeypatch, restored_model_cache):
    """``adm1`` ships no set, so one is supplied: both options reach the model."""
    adm1 = _set(model="adm1", values={"k_m_ac": 7.5})
    monkeypatch.setattr(loader, "find_parameter_set", lambda *a: adm1)
    model = aquakin.load_model("adm1", parameter_set="mine", activity_model="davies")
    assert _defaults(model)["k_m_ac"] == 7.5
    assert model.parameter_set.name == "mine"
    params = model.default_parameters()
    conditions = model.default_conditions().fields
    plain = aquakin.load_model("adm1")
    pH, pH_plain = (
        float(m.derived_condition_fn(m.default_concentrations(), params, conditions, 0)["pH"])
        for m in (model, plain)
    )
    assert abs(pH - pH_plain) > 1e-3


# --- names that do not fit ----------------------------------------------------


def test_an_unknown_set_lists_those_there_are():
    with pytest.raises(ValueError, match=r"Did you mean: koch_2000\? Available: \['koch_2000', "):
        aquakin.load_model("asm3", parameter_set="koch")


def test_a_set_of_another_model_is_refused_by_name():
    with pytest.raises(ValueError, match=r"published for 'asm3'\. Available: none"):
        aquakin.load_model("adm1", parameter_set="koch_2000")


def test_the_sets_of_an_unknown_model():
    with pytest.raises(FileNotFoundError, match=r"'asm9' not found\. Available: "):
        aquakin.parameter_sets("asm9")
    assert aquakin.parameter_sets("adm1") == []


# --- the file format -----------------------------------------------------------


def test_a_factor_is_written_as_the_paper_prints_it():
    values = _set(values={"muH": {"value": 3.0, "exp": 0.07}, "kH": {"value": 9.0, "theta": 1.04}}).values
    assert (values["muH"].theta, values["kH"].theta) == (math.exp(0.07), 1.04)


def test_the_set_s_temperature_and_factor_reference_a_corrected_constant():
    """With no factor of its own a constant keeps the model's; one the model
    does not correct gains a correction only if the paper gives a factor."""
    pset = _set(
        temperature={"value": 12, "units": "degC"},
        values={"muH": 1.5, "kH": {"value": 5.0, "exp": 0.05}, "KS": 5.0, "KX": {"value": 1.0, "theta": 1.1}},
    )
    before = shipped_model_data("asm3")["parameters"]
    after = apply_parameter_set(shipped_model_data("asm3"), pset)["parameters"]
    assert after["muH"]["temperature"] == {**before["muH"]["temperature"], "ref_T": 285.15}
    assert after["kH"]["temperature"] == {"theta": math.exp(0.05), "ref_T": 285.15}
    assert after["KX"]["temperature"] == {"theta": 1.1, "ref_T": 285.15}
    assert "temperature" not in after["KS"]
    assert after["KS"]["reference"] == "A paper, Table 1"
    assert after["muA"] == before["muA"]


def test_an_unstated_temperature_keeps_the_model_s_reference():
    pset = _set(temperature="not stated", values={"muH": 1.5})
    after = apply_parameter_set(shipped_model_data("asm3"), pset)["parameters"]
    assert after["muH"]["temperature"]["ref_T"] == 293.15


def test_a_model_whose_temperature_is_in_celsius_is_referenced_in_celsius():
    data = shipped_model_data("asm3")
    data["conditions"] = [
        {"name": "pH", "default": 7.0},
        {"name": "T", "units": "degC", "default": 20.0},
    ]
    after = apply_parameter_set(data, _set(values={"muH": 1.5}))["parameters"]
    assert after["muH"]["temperature"]["ref_T"] == 20.0
    data["conditions"] = []
    with pytest.raises(ValueError, match="no temperature condition 'T' to correct with"):
        apply_parameter_set(data, _set(values={"muH": 1.5}))


def test_a_set_starts_from_the_one_it_is_based_on():
    """Its own values win, each keeping its own source and temperature."""
    pset = _set(based_on="koch_2000", temperature={"value": 12, "units": "degC"}, values={"KS": 5.0})
    assert (pset.values["KS"].value, pset.values["KS"].temperature) == (5.0, 12.0)
    assert (pset.values["kH"].value, pset.values["kH"].temperature) == (9.0, 20.0)
    assert pset.values["kH"].source.startswith("Koch et al.")


def test_a_changed_constant_keeps_the_base_set_s_temperature_factor():
    """The paper changed the number, not how it depends on temperature."""
    pset = _set(
        based_on="koch_2000",
        temperature={"value": 12, "units": "degC"},
        values={"qSTO": 6.0, "muH": {"value": 2.0, "theta": 1.1}},
    )
    assert (pset.values["qSTO"].theta, pset.values["qSTO"].exp) == (math.exp(0.07), 0.07)
    assert pset.values["qSTO"].temperature == 12.0
    # A listing says whose factor each is.
    assert "qSTO = 6 at 12 degC, theta=1.07251 from koch_2000" in str(pset)
    assert "muH = 2 at 12 degC, theta=1.1\n" in str(pset)
    assert (pset.values["muH"].theta, pset.values["muH"].exp) == (1.1, None)


def test_a_value_may_hold_at_another_temperature_than_the_set():
    """It is then referenced there, and it alone; a factor on it needs no
    temperature of the set's."""
    at_12 = {"value": 1.5, "exp": 0.07, "temperature": {"value": 12, "units": "degC"}}
    pset = _set(values={"muH": at_12, "qSTO": 9.0})
    assert (pset.values["muH"].temperature, pset.values["qSTO"].temperature) == (12.0, 20.0)
    after = apply_parameter_set(shipped_model_data("asm3"), pset)["parameters"]
    assert after["muH"]["temperature"]["ref_T"] == 285.15
    assert after["qSTO"]["temperature"]["ref_T"] == 293.15
    assert _set(values={"muH": at_12}, temperature="not stated").values["muH"].exp == 0.07


def test_a_constant_fitted_with_another_rate_law_is_a_caution():
    data = shipped_model_data("asm3")
    pset = _set(other_rate_law={"KS": "fitted with a Tessier law"})
    (caution,) = parameter_set_cautions(pset, data, data)
    assert "rate law other than the one in 'asm3': KS (fitted with a Tessier law)." in caution


def test_a_set_that_says_it_is_complete_must_be():
    with pytest.raises(ValueError, match="says it is complete, but gives no value for KALK, KA_O2"):
        apply_parameter_set(shipped_model_data("asm3"), _set(covers="complete"))


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"model": "asm1"}, "it is written for model 'asm1'"),
        ({"values": {"KS": {"value": 1.0, "theta": 1.1, "exp": 0.1}}}, "as 'exp', not both"),
        ({"values": {"KS": {"value": 1.0, "theta": 0.0}}}, "theta must be > 0; got 0.0"),
        ({"values": 3}, "valid dictionary"),
        (
            {"values": {"KS": {"value": 1.0, "temperature": {"value": 12, "units": "degC"}}}},
            "a value with a temperature of its own needs its temperature factor",
        ),
        ({"temperature": {"value": 20, "units": "g"}}, "'g' is not a temperature"),
        ({"temperature": {"value": 20, "units": "K"}}, "20 does not read as a temperature in K"),
        (
            {"temperature": "not stated", "values": {"KS": {"value": 1.0, "exp": 0.1}}},
            "KS: a temperature factor needs the temperature the value holds at",
        ),
        ({"other_rate_law": {"muH": "x"}}, r"other_rate_law names \['muH'\], not among"),
        ({"citation": "x"}, "Extra inputs are not permitted"),
    ],
)
def test_a_malformed_set_file_is_refused(fields, message):
    file_model = fields.pop("model", "asm3")
    body = {"source": "s", "wastewater": "w", "temperature": {"value": 20, "units": "degC"},
            "covers": "partial", "values": {"KS": 5.0}, **fields, "model": file_model}  # fmt: skip
    with pytest.raises(ValueError, match=message):
        _parse_set(yaml.safe_dump(body), "asm3", "mine")


def test_every_set_folder_is_a_shipped_model_s():
    """A set under a misspelled model would never be found."""
    folders = {p.name for p in parameter_sets._folder("").iterdir() if p.is_dir()}
    assert folders <= set(shipped_model_names())
    assert folders == {model for model, _ in SETS}


def test_the_documentation_page_lists_every_shipped_set():
    """Its table: each set with its model, temperature and wastewater, whether it
    is complete, and whether a test runs it, as the set's own file says."""
    page = (Path(__file__).parents[2] / "docs" / "parameter_sets.md").read_text(encoding="utf-8")
    listed = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in page.splitlines()
        if line.startswith("| `")
    ]
    shipped = []
    for s in SHIPPED:
        held = "not stated" if s.temperature is None else f"{s.temperature:g} °C"
        complete = " (*complete*)" if s.covers == "complete" else ""
        tested = "no" if any("No test of aquakin runs" in n for n in s.notes) else "yes"
        shipped.append([f"`{s.model}`", f"`{s.name}`", held, s.wastewater + complete, tested])
    assert sorted(listed) == sorted(shipped)


def test_a_set_of_unstated_temperature_is_read_at_20_degrees_as_the_page_says():
    for s in SHIPPED:
        if s.temperature is None:
            model = aquakin.load_model(s.model)
            for index, _, ref_T, _ in model.temperature_corrections:
                if model.parameters[index] in s.values:
                    assert ref_T == pytest.approx(293.15), (s.name, model.parameters[index])
