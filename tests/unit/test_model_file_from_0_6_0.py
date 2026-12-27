"""A model file written for aquakin 0.6.0, which knew nitrate and the dissolved
gases by the names of the species: the file has no ``nitrogen_form`` and no
``dissolved_gas``. Loading one says which line each species needs, and with
those lines the measurements are the ones 0.6.0 gave."""

import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml

import aquakin
from aquakin.plant.measures import measure_map
from aquakin.schema.loader import (
    compile_model,
    resolve_model_data,
    shipped_model_names,
    shipped_model_text,
)
from aquakin.schema.model_spec import ModelSpec

ROOT = Path(__file__).resolve().parents[2]

#: Nitrate reduced with organic matter, its nitrogen balance closed by the N2 released.
_WASTEWATER = """
model: {name: ours}
species:
  - {name: SS, units: g_COD/m3, composition: {COD: 1.0, N: 0.0}}
  - {name: SNH, units: g_N/m3, composition: {N: 1.0}}
  - {name: SNO, units: g_N/m3, composition: {N: 1.0}}
parameters: {k: {value: 1.0, units: 1/d}}
reactions: [{name: denitrification, rate: "k * [SNO]", stoichiometry: {SNO: -1.0, SS: -2.86}}]
"""

#: Acetate turned to methane, which a sample loses before its COD is measured.
_DIGESTER = """
model: {name: ours}
species:
  - {name: S_ac, units: kg_COD/m3, composition: {COD: 1.0}}
  - {name: S_ch4, units: kg_COD/m3, composition: {COD: 1.0}}
parameters: {k: {value: 1.0, units: 1/d}}
reactions: [{name: uptake, rate: "k * [S_ac]", stoichiometry: {S_ac: -1.0, S_ch4: 1.0}}]
"""


def _load(tmp_path, text):
    """The model, and what loading it said of species known by name."""
    path = tmp_path / "ours.yaml"
    path.write_text(text)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = aquakin.load_model_from_file(path)
    said = [str(w.message) for w in caught]
    return model, [m for m in said if "nitrogen_form" in m or "dissolved_gas" in m]


def _species(name, *, others=(), units="g_N/m3", **fields):
    """A file of ``name`` with ``fields``, beside an ordinary species and ``others``."""
    data = yaml.safe_load(_WASTEWATER)
    data["species"] = [
        {"name": "SS", "units": "g_COD/m3", "composition": {"COD": 1.0}},
        *({"name": o, "units": "g_N/m3", "composition": {}} for o in others),
        {"name": name, "units": units, **fields},
    ]
    data["reactions"] = [{"name": "r", "rate": "k * [SS]", "stoichiometry": {"SS": -1.0}}]
    return yaml.safe_dump(data)


def _channel(model, keyword, concentrations):
    """A measurement of a sample, by hand from the model's weights."""
    C = np.array([concentrations.get(s, 0.0) for s in model.species])
    return float(C @ measure_map(model, [keyword]).W[:, 0])


@pytest.mark.parametrize(
    ("text", "species", "line", "keyword", "sample", "in_0_6_0", "without_the_line"),
    [
        (_WASTEWATER, "SNO", "nitrogen_form: oxidized", "TKN", {"SNO": 10.0, "SNH": 4.0}, 4.0, 14.0),
        (_DIGESTER, "S_ch4", "dissolved_gas: true", "COD", {"S_ac": 0.274, "S_ch4": 1.725}, 274.0, 1999.0),
    ],
    ids=["nitrate", "methane"],
)
def test_the_line_the_warning_gives_restores_the_measurement(
    tmp_path, text, species, line, keyword, sample, in_0_6_0, without_the_line
):
    old, (said,) = _load(tmp_path, text)
    assert species in said and f"`{line}`" in said
    assert _channel(old, keyword, sample) == pytest.approx(without_the_line, rel=1e-12)
    start = f"{{name: {species}, "
    assert text.count(start) == 1
    new, nothing = _load(tmp_path, text.replace(start, f"{start}{line}, "))
    assert nothing == []
    assert _channel(new, keyword, sample) == pytest.approx(in_0_6_0, rel=1e-12)
    assert new.check_nitrogen() == []


@pytest.mark.parametrize(
    ("name", "others", "form"),
    [
        ("SNO", (), "oxidized"),
        ("SNO2", (), "oxidized"),
        ("SNO3", (), "oxidized"),
        ("SNOX", (), "oxidized"),
        ("S_NO", (), "oxidized"),
        ("S_NO3", (), "oxidized"),
        ("S_NOX", (), "oxidized"),
        ("SNO", ("SNO3",), "gas"),
        ("S_NO", ("S_NO3",), "gas"),
        ("SN2", (), "gas"),
        ("SN2O", (), "gas"),
        ("S_N2", (), "gas"),
        ("N2", (), "gas"),
    ],
)
def test_each_nitrogen_name_0_6_0_knew_is_warned_of_once(tmp_path, name, others, form):
    """Without a COD by its name and the form 0.6.0 gave it; with the negative
    COD of an electron acceptor as a species of any name is."""
    _, (said,) = _load(tmp_path, _species(name, others=others, composition={"N": 1.0}))
    assert f"the form it had: {name} (`nitrogen_form: {form}`)" in said
    _, (said,) = _load(tmp_path, _species(name, others=others, composition={"N": 1.0, "COD": -4.57}))
    assert f"['{name}'] carry nitrogen and a negative COD" in said and "0.6.0" not in said


@pytest.mark.parametrize("name", ["S_h2", "S_ch4", "SH2", "SCH4"])
def test_each_gas_name_0_6_0_left_out_of_cod_is_warned_of(tmp_path, name):
    _, (said,) = _load(tmp_path, _species(name, composition={"COD": 1.0}))
    assert f"species ['{name}'] as dissolved gases" in said and "nitrogen_form" not in said


@pytest.mark.parametrize(
    ("name", "fields"),
    [
        ("SNO", {"composition": {"N": 1.0}, "nitrogen_form": "kjeldahl"}),
        ("SNO", {"composition": {"N": 0.0}}),
        ("SNO", {"composition": {}}),
        ("SH2", {"composition": {"COD": 2.0}, "dissolved_gas": False}),  # sulfide, say
        ("S_ch4", {"composition": {"COD": 1.0}, "phase": "gas"}),
        ("S_ch4", {"composition": {}}),
        ("NO3", {"composition": {"N": 1.0}}),  # a name 0.6.0 did not know
    ],
)
def test_a_species_that_says_what_it_is_or_carries_nothing_is_not_warned_of(tmp_path, name, fields):
    _, said = _load(tmp_path, _species(name, **fields))
    assert said == []


def test_a_variant_of_a_shipped_model_inherits_what_its_species_are(tmp_path):
    _, said = _load(tmp_path, "model: {name: ours, extends: asm1}\nparameters: {muA: {value: 0.5}}\n")
    assert said == []


def test_one_warning_names_a_nitrate_and_a_gas(tmp_path):
    data = yaml.safe_load(_species("S_ch4", composition={"COD": 1.0}))
    data["species"].append({"name": "SNO", "units": "g_N/m3", "composition": {"N": 1.0}})
    _, (said,) = _load(tmp_path, yaml.safe_dump(data))
    assert "SNO (`nitrogen_form: oxidized`)" in said and "['S_ch4'] as dissolved gases" in said


def test_no_shipped_or_example_model_is_warned_of(tmp_path):
    examples = sorted((ROOT / "examples").rglob("models/*.yaml"))
    assert len(examples) >= 3
    texts = [(shipped_model_text(name), None) for name in shipped_model_names()]
    for text, folder in [*texts, *((p.read_text(encoding="utf-8"), p.parent) for p in examples)]:
        spec = ModelSpec.model_validate(resolve_model_data(text, "a model", folder))
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*(nitrogen_form|dissolved_gas)")
            compile_model(spec)
