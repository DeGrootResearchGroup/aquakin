"""An ASM1/ADM1 interface keeps the COD and nitrogen of a species a model gained
(#2078): it refuses one it has no equation for, or counts it with one it reads."""

import dataclasses
import re
from contextlib import nullcontext

import numpy as np
import pytest

from aquakin.plant.interfaces import ADM1toASM1, ASM1toADM1
from aquakin.schema.loader import load_model_from_file
from aquakin.schema.model_spec import ModelFileWarning

SLUDGE = {"SI": 30.0, "SS": 50.0, "XI": 1500.0, "XS": 300.0, "XP": 900.0, "XB_H": 2000.0,
          "XB_A": 200.0, "SNH": 30.0, "SND": 5.0, "XND": 20.0, "SALK": 7.0}  # fmt: skip
DIGESTATE = {"X_ac": 1.0, "X_su": 1.0, "S_IN": 0.05, "X_I": 10.0, "S_aa": 0.01, "S_IC": 0.1}


def _with_species(tmp_path, base, units, content):
    path = tmp_path / "model.yaml"
    path.write_text(
        f"model: {{name: more, extends: {base}}}\n"
        f"species:\n  - {{name: XNEW, units: {units}, default_concentration: 0.0,\n"
        f"     phase: particulate, description: an added organism, composition: {content}}}\n"
    )
    return load_model_from_file(path)


def _held(model, C, params=None):
    """g COD and g N per m³ in the liquid."""
    content = model.composition(params=params, electron_acceptor_cod=False)
    per_m3 = 1000.0 if model.species_units[model.species[0]].startswith("kg") else 1.0
    return per_m3 * np.array([
        sum(content.get(s, {}).get(q, 0.0) * float(C[i]) for i, s in enumerate(model.species)
            if model.species_phases[s] != "gas")
        for q in ("COD", "N")
    ])  # fmt: skip


@pytest.mark.parametrize("i_XB", [0.086, 0.07])
@pytest.mark.parametrize("nitrogen", ["0.086", "0.12", "0.05", "i_XB"])
def test_a_carried_organism_brings_its_own_nitrogen_to_the_digester(
    tmp_path, adm1, nitrogen, i_XB
):
    """1000 g COD/m³ of it adds 1000 of COD and its own N, whatever its pool holds."""
    model = _with_species(tmp_path, "asm1", "g_COD/m3", f"{{COD: 1.0, N: {nitrogen}}}")
    translator = ASM1toADM1(model, adm1, carried_as={"XNEW": "XB_H"})
    params = model.default_parameters().at[model.param_index["i_XB"]].set(i_XB)

    def held(x):
        C = model.concentrations({**SLUDGE, "XNEW": x}, base="zero")
        out = translator.translate_with_parameters(C, params, None)
        # A total can balance over a negative species and its opposite.
        assert float(out.min()) >= 0.0
        return _held(adm1, out)

    own = i_XB if nitrogen == "i_XB" else float(nitrogen)
    np.testing.assert_allclose(held(1000.0) - held(0.0), [1000.0, 1000.0 * own], rtol=1e-9)


def test_a_nitrogen_poor_organism_makes_less_protein_and_nothing_else_moves(tmp_path, adm1):
    """All 14 000 g COD/m³ of biomass holding 0.05 g N/g: 0.32 of it is inert at
    0.06, so (0.05 - 0.0192)*14000 = 431.2 g N is left, 4400 of protein at 0.098;
    the other 5120 of degradable COD is 0.4 lipid and 0.6 carbohydrate."""
    model = _with_species(tmp_path, "asm1", "g_COD/m3", "{COD: 1.0, N: 0.05}")
    translator = ASM1toADM1(model, adm1, carried_as={"XNEW": "XB_H"})
    out = translator.translate(model.concentrations({"XNEW": 14000.0, "SALK": 7.0}, base="zero"))
    got = {s: 1000.0 * float(out[adm1.species_index[s]]) for s in adm1.species if s[0] == "X"}
    want = {"X_pr": 4400.0, "X_li": 2048.0, "X_ch": 3072.0, "X_I": 4480.0}
    assert {s: v for s, v in got.items() if v} == pytest.approx(want, rel=1e-6)


def test_an_organism_with_almost_no_nitrogen_is_refused(tmp_path, adm1):
    model = _with_species(tmp_path, "asm1", "g_COD/m3", "{COD: 1.0, N: 0.01}")
    with pytest.raises(ValueError, match="less than the 0\\.0192 the inert part"):
        ASM1toADM1(model, adm1, carried_as={"XNEW": "XB_H"})


def test_an_inert_with_less_nitrogen_than_its_pool_is_refused(tmp_path, adm1):
    model = _with_species(tmp_path, "asm1", "g_COD/m3", "{COD: 1.0, N: 0.02}")
    with pytest.raises(ValueError, match="which holds 0\\.04 more g N per unit"):
        ASM1toADM1(model, adm1, carried_as={"XNEW": "XP"})


@pytest.mark.parametrize("nitrogen", [0.08, 0.12])
def test_a_carried_organism_brings_its_own_nitrogen_back(tmp_path, asm1, nitrogen):
    model = _with_species(tmp_path, "adm1", "kgCOD/m3", f"{{COD: 1.0, N: {nitrogen}}}")
    translator = ADM1toASM1(model, asm1, carried_as={"XNEW": "X_ac"})

    def held(x):
        return _held(
            asm1, translator.translate(model.concentrations({**DIGESTATE, "XNEW": x}, base="zero"))
        )

    np.testing.assert_allclose(held(1.0) - held(0.0), [1000.0, 1000.0 * nitrogen], rtol=1e-9)


def test_an_added_organism_is_refused_and_the_advice_builds(tmp_path, adm1):
    model = _with_species(tmp_path, "asm1", "g_COD/m3", "{COD: 1.0, N: 0.086}")
    with pytest.raises(ValueError, match="would vanish there") as refused:
        ASM1toADM1(model, adm1)
    name = re.search(r"carried_as=\{'(\w+)': <species>\}", str(refused.value)).group(1)
    ASM1toADM1(model, adm1, carried_as={name: "XB_H"})


def test_without_a_composition_the_unit_says_what_a_species_holds(tmp_path, asm1, adm1):
    """A model that declares no contents: g COD is refused, g TSS is not."""
    for units, lost in (("g_COD/m3", True), ("g_TSS/m3", False)):
        model = dataclasses.replace(
            _with_species(tmp_path, "asm1", units, "{COD: 1.0}"), declared_composition=None
        )
        assert model.composition() == {}
        with pytest.raises(ValueError, match="XNEW") if lost else nullcontext():
            ASM1toADM1(model, adm1)


def test_a_species_with_no_cod_or_nitrogen_is_not_refused(tmp_path, adm1):
    with pytest.warns(ModelFileWarning, match="XNEW"):  # it is in no TSS
        model = _with_species(tmp_path, "asm1", "mol/m3", "{}")
    ASM1toADM1(model, adm1)


@pytest.mark.parametrize(
    ("carried_as", "message"),
    [
        ({"XTYPO": "XB_H"}, "names 'XTYPO'"),
        ({"XS": "XB_H"}, "names 'XS'"),
        ({"XNEW": "XTYPO"}, "with 'XTYPO', which the interface does not read"),
        ({"XNEW": "SNH"}, "declares them in"),
    ],
)
def test_a_wrong_carried_as_is_refused(tmp_path, adm1, carried_as, message):
    model = _with_species(tmp_path, "asm1", "g_COD/m3", "{COD: 1.0, N: 0.086}")
    with pytest.raises(ValueError, match=message):
        ASM1toADM1(model, adm1, carried_as=carried_as)


def test_a_pool_with_another_cod_content_is_refused(tmp_path, adm1):
    model = _with_species(tmp_path, "asm1", "g_COD/m3", "{COD: 1.4, N: 0.086}")
    with pytest.raises(ValueError, match=r"1\.4 and 1 g COD per unit"):
        ASM1toADM1(model, adm1, carried_as={"XNEW": "XB_H"})
