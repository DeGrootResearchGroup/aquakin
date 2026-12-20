"""Load-time checks that every temperature a model file reads is on its
condition's scale (``aquakin/schema/temperature_units.py``, #1445).

A ``ref_T`` or a block's ``temperature_units`` on the other scale from the
condition changes a rate by about ``theta ** 273``, with finite numbers.
Declared scales that disagree raise, and a temperature condition must
declare its unit (#1476).
"""

import warnings

import jax.numpy as jnp
import pytest

import aquakin
from aquakin.schema.model_spec import ModelSpec, SpeciationUnitsWarning
from aquakin.schema.temperature_units import condition_scale, scale_of_value
from aquakin.utils.unit_convert import temperature_scale
from aquakin.utils.yaml_text import load_yaml
from tests.helpers import write_yaml

# mu * S / (K + S) * X with mu temperature-corrected (theta 1.07).
_MODEL = """\
model: {{name: tcorr}}
species:
  - {{name: S, units: g/m3, default_concentration: 10.0}}
  - {{name: X, units: g/m3, default_concentration: 1.0}}
conditions:
  - {{name: T, default: {T_default}{T_units}}}
reactions:
  - name: growth
    rate: "mu * [S] / (K + [S]) * [X]"
    parameters:
      mu: {{value: 4.0, units: 1/d, temperature: {{theta: 1.07, ref_T: {ref_T}}}}}
      K: {{value: 10.0, units: g/m3}}
    stoichiometry: {{S: -1, X: 0.5}}
"""


def _spec(T_default, ref_T, T_units=""):
    units = f", units: {T_units}" if T_units else ""
    return load_yaml(_MODEL.format(T_default=T_default, ref_T=ref_T, T_units=units))


def _caught(data):
    """Validate ``data``, returning the warning messages by class name."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ModelSpec(**data)
    return [(w.category.__name__, str(w.message)) for w in caught]


@pytest.mark.parametrize(
    ("units", "scale"),
    [("K", "kelvin"), (" kelvin ", "kelvin"), ("degC", "celsius"), ("°C", "celsius"),
     ("g/m3", None), ("", None)],
)
def test_temperature_scale_reads_the_spelling(units, scale):
    assert temperature_scale(units) == scale


def test_a_value_above_200_reads_as_kelvin():
    assert (scale_of_value(200.0), scale_of_value(200.01), scale_of_value(-5.0)) == (
        "celsius",
        "kelvin",
        "celsius",
    )


def test_condition_scale_is_the_declared_unit():
    assert condition_scale(ModelSpec(**_spec(20.0, 20.0, "degC")).conditions[0]) == "celsius"
    assert condition_scale(ModelSpec(**_spec(293.15, 293.15, "K")).conditions[0]) == "kelvin"


def test_a_temperature_condition_without_a_declared_unit_is_refused_and_its_advice_works(tmp_path):
    """The silent case of #1445 (ref_T 293.15 on a T of 20 made the rate
    theta ** -273 too small) cannot arise: a T that declares no units is refused
    (#1476), with the unit its default reads as. Declaring it, as the message
    says, gives the uncorrected rate at the reference temperature."""
    with pytest.raises(ValueError, match=r"condition 'T' is a temperature but declares no units, so "
                       r"its scale is unknown; write 'units: K' or 'units: degC' \(its default 20\.0 "
                       r"reads as 'units: degC'\)"):
        ModelSpec(**_spec(20.0, 293.15))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p = write_yaml(tmp_path, _MODEL.format(T_default=20.0, ref_T=20.0, T_units=", units: degC"))
        model = aquakin.load_model_from_file(p)
    params = jnp.asarray(model.default_parameters())
    rate = model.rates(jnp.asarray([10.0, 1.0]), params, {"T": jnp.asarray([20.0])}, 0)
    # At T = ref_T the correction is 1: 4 * 10 / (10 + 10) * 1.
    assert float(rate[0]) == pytest.approx(2.0, rel=1e-12)


def test_a_ref_T_on_another_scale_from_a_declared_condition_unit_raises():
    with pytest.raises(ValueError, match=r"ref_T 293\.15, which reads as kelvin, but condition 'T' declares units 'degC'"):
        ModelSpec(**_spec(20.0, 293.15, "degC"))


def test_matching_scales_load_without_a_temperature_warning():
    assert _caught(_spec(293.15, 293.15, "K")) == []
    assert _caught(_spec(20.0, 20.0, "degC")) == []


def test_a_T_nothing_reads_still_declares_its_unit():
    """Every temperature condition declares its scale, read or not (#1476)."""
    data = _spec(293.15, 293.15)
    del data["reactions"][0]["parameters"]["mu"]["temperature"]
    with pytest.raises(ValueError, match=r"'T' is a temperature but declares no units.*reads as 'units: K'"):
        ModelSpec(**data)


def test_another_condition_a_correction_reads_declares_its_unit():
    """A condition is a temperature when a correction reads it, whatever its name."""
    data = _spec(293.15, 293.15, "K")
    data["conditions"].append({"name": "Tw", "default": 288.15})
    data["reactions"][0]["parameters"]["mu"]["temperature"]["condition"] = "Tw"
    with pytest.raises(ValueError, match=r"condition 'Tw' is a temperature but declares no units"):
        ModelSpec(**data)
    data["conditions"][-1]["units"] = "K"
    assert _caught(data) == []


def test_a_declared_temperature_unit_its_default_contradicts_raises():
    with pytest.raises(ValueError, match=r"condition 'T' declares units 'K' \(kelvin\), but its default 20\.0 reads as Celsius"):
        ModelSpec(**_spec(20.0, 293.15, "K"))


def test_a_correction_reading_a_condition_declared_in_a_non_temperature_unit_raises():
    with pytest.raises(ValueError, match=r"temperature correction of 'growth\.mu' reads condition 'T' as a temperature, but it declares units 'm2/m3'"):
        ModelSpec(**_spec(20.0, 20.0, "m2/m3"))


_PRECIPITATION = dict(
    model={"name": "p"},
    species=[{"name": "Ca", "default_concentration": 1.0}, {"name": "X", "default_concentration": 1.0}],
    precipitation={
        "minerals": [
            {
                "name": "m",
                "pKsp": 8.0,
                "solid": "X",
                "rate_constant": {"value": 1.0},
                "ions": [{"species": "Ca", "count": 1, "charge": 2.0}],
            }
        ]
    },
)


def _precipitation(T, units, **block):
    return {
        **_PRECIPITATION,
        "conditions": [{"name": "T", "default": T, "units": units}, {"name": "pH", "default": 7.0}],
        "precipitation": {**_PRECIPITATION["precipitation"], **block},
    }


def test_a_block_s_temperature_units_contradicting_its_declared_condition_raises():
    with pytest.raises(ValueError, match=r"precipitation: temperature_units is 'celsius', but condition 'T' declares units 'K'"):
        ModelSpec(**_precipitation(298.15, "K", temperature_units="celsius"))


def test_a_block_omitting_temperature_units_on_a_declared_kelvin_condition_warns_and_its_advice_works():
    found = _caught(_precipitation(298.15, "K"))
    assert found == [
        (
            "SpeciationUnitsWarning",
            "precipitation: temperature_units is not given, so the condition 'T' is read in "
            "Celsius, but it declares units 'K'. Write 'temperature_units: kelvin' (or "
            "'temperature_units: celsius' if it is celsius).",
        )
    ]
    assert _caught(_precipitation(298.15, "K", temperature_units="kelvin")) == []


def test_a_gases_block_omitting_temperature_units_on_a_celsius_condition_warns():
    """``gases:`` defaults to kelvin, so a Celsius condition is the mirror case."""
    data = {
        "model": {"name": "g"},
        "species": [{"name": "SO2", "default_concentration": 1.0}],
        "conditions": [{"name": "T", "default": 15.0, "units": "degC"}],
        "gases": {"species": {"SO2": {"gas": "O2", "molar_mass": 32000}}},
        "reactions": [{"name": "r", "rate": "k * [SO2]", "parameters": {"k": {"value": 1.0}}, "stoichiometry": {"SO2": -1}}],
    }
    found = _caught(data)
    assert len(found) == 1 and found[0][0] == SpeciationUnitsWarning.__name__
    assert "gases: temperature_units is not given, so the condition 'T' is read in kelvin" in found[0][1]
    assert "Write 'temperature_units: celsius'" in found[0][1]
    data["gases"]["temperature_units"] = "celsius"
    assert _caught(data) == []


def test_a_block_reading_a_condition_declared_in_a_non_temperature_unit_raises():
    with pytest.raises(
        ValueError,
        match=r"precipitation: reads condition 'T' as a temperature, but it declares units 'm', which is not one",
    ):
        ModelSpec(**_precipitation(298.15, "m"))


def test_a_block_on_its_own_default_scale_has_no_temperature_finding_and_an_unstated_unit_is_refused():
    """Omitting ``temperature_units`` is right when the condition is already on
    the block's default scale; the condition itself must declare its unit."""
    assert _caught(_precipitation(25.0, "degC")) == []
    with pytest.raises(ValueError, match=r"condition 'T' is a temperature but declares no units"):
        ModelSpec(**_precipitation(25.0, ""))


def test_a_correction_or_block_without_its_temperature_condition_is_not_a_scale_finding(tmp_path):
    """No condition, nothing to compare a scale against: the findings stay empty,
    and an undeclared correction condition is refused when the model loads."""
    data = _spec(20.0, 293.15, "degC")
    data["reactions"][0]["parameters"]["mu"]["temperature"]["condition"] = "Tw"
    assert _caught(data) == []
    text = _MODEL.format(T_default=20.0, ref_T=293.15, T_units=", units: degC").replace("ref_T: 293.15", "ref_T: 293.15, condition: Tw")
    with pytest.raises(ValueError, match=r"reading the condition 'Tw', which the model does not declare"):
        aquakin.load_model_from_file(write_yaml(tmp_path, text))
    data = _precipitation(298.15, "K")
    data["conditions"] = [c for c in data["conditions"] if c["name"] != "T"]
    assert _caught(data) == []
