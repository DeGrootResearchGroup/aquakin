"""The settings an error suggests are ones the unit accepts on that model."""

import ast
import re

import pytest

import aquakin
from aquakin.plant import (
    Aeration,
    CSTRUnit,
    IdealClarifier,
    IdealThickener,
    PrimaryClarifier,
    TakacsClarifier,
)
from aquakin.plant._constants import lumped_tss_state, model_tss

NOT_ASM1 = ["asm2d", "asm3", "asm3_2step", "asmn_n2o"]


def suggested(message):
    """The keyword arguments an error message says to pass, as values."""
    call = ast.parse(f"f({re.search(r' pass (.*)[.]$', message).group(1)})", mode="eval").body
    return {k.arg: ast.literal_eval(k.value) for k in call.keywords}


def refused(build):
    with pytest.raises(ValueError, match="not in model species") as error:
        build()
    return suggested(str(error.value))


@pytest.mark.parametrize("name", NOT_ASM1)
def test_takacs_suggestion_counts_the_models_own_tss(name):
    model = aquakin.load_model(name)

    def build(**settings):
        return TakacsClarifier("c", model, area=500.0, height=4.0, underflow_Q=100.0, **settings)

    settings = refused(build)
    clarifier = build(**settings)
    C = model.default_concentrations()
    counted = sum(
        f * float(C[model.species_index[s]])
        for s, f in zip(clarifier.particulate_species, clarifier._part_tss_factors, strict=True)
    )
    assert counted == pytest.approx(float(model_tss(C, model)), rel=1e-6)


@pytest.mark.parametrize("name", NOT_ASM1)
@pytest.mark.parametrize(
    "build",
    [
        lambda m, **s: IdealClarifier("c", m, underflow_Q=100.0, **s),
        lambda m, **s: PrimaryClarifier("p", m, volume=900.0, **s),
        lambda m, **s: IdealThickener("t", m, target_tss_percent=5.0, **s),
    ],
    ids=["ideal", "primary", "thickener"],
)
def test_separator_suggestion_settles_every_particulate(name, build):
    model = aquakin.load_model(name)
    settings = refused(lambda: build(model))
    build(model, **settings)
    listed = settings.get("particulate_species") or settings["settling_species"]
    assert set(listed) == {s for s, p in model.species_phases.items() if p == "particulate"}


def test_thickener_suggestion_counts_the_tss_state_once():
    model = aquakin.load_model("asm2d")
    settings = refused(lambda: IdealThickener("t", model, target_tss_percent=5.0))
    assert settings["tss_species"] == [lumped_tss_state(model)] == ["XTSS"]
    assert settings["tss_factor"] == 1.0


@pytest.mark.parametrize(
    "name, oxygen", [("asm2d", "SO2"), ("asm3", "SO2"), ("wats_sewer", "S_O")]
)
def test_aeration_names_the_models_oxygen(name, oxygen):
    model = aquakin.load_model(name)
    conditions = model.condition_defaults()

    def build(**settings):
        aeration = Aeration(do_setpoint=2.0, **settings)
        return CSTRUnit(
            "tank", model, volume=10.0, input_port_names=["in"],
            conditions=conditions, aeration=aeration,
        )

    with pytest.raises(ValueError, match=rf"pass Aeration\(..., species='{oxygen}'\)"):
        build()
    assert build(species=oxygen).aeration.species == oxygen


def test_solids_without_cod_get_no_tss_factors():
    # Minerals hold no COD, so what they weigh as TSS is not known.
    model = aquakin.load_model("precipitation_struvite_calcite")
    takacs = refused(lambda: TakacsClarifier("c", model, area=1.0, height=4.0, underflow_Q=1.0))
    thickener = refused(lambda: IdealThickener("t", model, target_tss_percent=5.0))
    assert list(takacs) == ["particulate_species"]
    assert list(thickener) == ["settling_species"]
    # Following it leaves the TSS to the user, and the error says so.
    with pytest.raises(ValueError, match=r"also give tss_species, .* and tss_factor"):
        IdealThickener("t", model, target_tss_percent=5.0, **thickener)
    IdealThickener("t", model, target_tss_percent=5.0, **thickener,
                   tss_species=thickener["settling_species"], tss_factor=100.0)


def test_no_particulates_leaves_the_message_without_a_suggestion():
    model = aquakin.load_model("ozone_bromate")
    with pytest.raises(ValueError, match=r"not in model species \[.*\]$"):
        IdealClarifier("c", model, underflow_Q=100.0)
    with pytest.raises(ValueError, match=r"\]$"):
        TakacsClarifier("c", model, area=1.0, height=4.0, underflow_Q=1.0)
    with pytest.raises(ValueError, match=r"\]$"):
        IdealThickener("t", model, target_tss_percent=5.0)
    with pytest.raises(ValueError, match=r"Name the dissolved oxygen of model 'ozone_bromate'"):
        CSTRUnit(
            "tank", model, volume=10.0, input_port_names=["in"],
            conditions=model.condition_defaults(), aeration=Aeration(kla=1.0),
        )


def test_printing_a_model_is_one_line():
    text = repr(aquakin.load_model("asm2d"))
    assert text == (
        "<CompiledModel 'asm2d': 19 species, 21 reactions, 76 parameters; summary() lists them>"
    )
