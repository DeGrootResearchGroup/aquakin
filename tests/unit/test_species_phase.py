"""A species' ``phase:``: declared in the model file, otherwise read from its
name, and the one place the units that treat particulates differently look.

The hand-built model below declares phases that disagree with the naming
convention: ``XD`` is dissolved, ``P_floc`` particulate and ``H_space`` a gas
state. Each reader must follow the declaration, so these tests fail on any
reader that still guesses from the name.
"""

from pathlib import Path

import jax.numpy as jnp
import pytest

import aquakin
from aquakin.core.phases import particulate_species, phase_from_name
from aquakin.plant._constants import solids_species
from aquakin.plant.catalog import model_info
from aquakin.plant.measures import _gas_phase
from aquakin.schema.loader import resolve_model_data
from tests.helpers import model_files, write_yaml

_MODEL = """
model: {name: declared_phases}
species:
  - {name: S, phase: soluble, composition: {COD: 1.0}}
  - {name: XD, phase: soluble, composition: {COD: 1.0}}
  - {name: P_floc, phase: particulate, composition: {COD: 1.0}}
  - {name: XB, composition: {COD: 1.0}}
  - {name: H_space, phase: gas, composition: {}}
  - {name: S_gas_x, composition: {}}
reactions:
  - {name: growth, rate: "[S] * [XB]", stoichiometry: {S: -1, XB: 1}}
"""


@pytest.fixture(scope="module")
def declared(tmp_path_factory):
    path = write_yaml(tmp_path_factory.mktemp("phase"), _MODEL)
    return aquakin.load_model_from_file(path), path


def test_a_declared_phase_wins_and_an_undeclared_one_follows_the_name(declared):
    model, _ = declared
    assert model.species_phases == {
        "S": "soluble",
        "XD": "soluble",
        "P_floc": "particulate",
        "XB": "particulate",  # undeclared: X...
        "H_space": "gas",
        "S_gas_x": "gas",  # undeclared: S_gas_...
    }
    assert particulate_species(model) == ("P_floc", "XB")


@pytest.mark.parametrize(
    ("name", "phase"), [("XS", "particulate"), ("S_gas_ch4", "gas"), ("SO", "soluble"), ("O3", "soluble")]
)
def test_the_name_rule(name, phase):
    assert phase_from_name(name) == phase


def test_an_unknown_phase_is_refused(tmp_path):
    text = _MODEL.replace("{name: S, phase: soluble", "{name: S, phase: liquid")
    with pytest.raises(ValueError, match="phase\n  Input should be 'soluble', 'particulate' or 'gas'"):
        aquakin.load_model_from_file(write_yaml(tmp_path, text))


def test_the_clarifier_settles_the_declared_particulates(declared):
    """``solids_species`` settles ``P_floc`` and ``XB``, not the dissolved ``XD``;
    both carry COD, so both count as TSS."""
    model, _ = declared
    assert solids_species(model) == (("P_floc", "XB"), ("P_floc", "XB"))


def test_a_model_with_no_particulates_is_refused_by_the_clarifier(tmp_path):
    text = _MODEL.replace("P_floc, phase: particulate", "P_floc, phase: soluble").replace(
        "{name: XB,", "{name: XB, phase: soluble,"
    )
    model = aquakin.load_model_from_file(write_yaml(tmp_path, text))
    with pytest.raises(ValueError, match="has no particulate species; pass the settling"):
        solids_species(model)


def test_the_biofilm_diffuses_every_species_that_is_not_particulate(declared):
    model, _ = declared
    biofilm = aquakin.BiofilmReactor(
        model,
        model.default_conditions(),
        n_layers=2,
        thickness=1e-4,
        area_per_volume=100.0,
        diffusivity=1e-4,
        boundary_layer=1e-4,
        fixed_mask=jnp.zeros(len(model.species), dtype=bool),
    )
    assert biofilm.soluble_mask.tolist() == [True, True, False, False, True, True]


def test_the_gas_states_and_the_editors_species_records_follow_the_phase(declared):
    model, path = declared
    assert _gas_phase(model) == {"H_space", "S_gas_x"}
    records = model_info("declared_phases", path=path)["species"]
    assert {r["name"]: r["phase"] for r in records} == model.species_phases


def test_a_model_is_described_with_the_factors_a_settler_counts_its_solids_with():
    """Rounded, as they are solved for; a model with no suspended solids has none."""
    assert model_info("asm3")["settler_tss"] == {
        "factors": {"XI": 0.75, "XS": 0.75, "XH": 0.9, "XSTO": 0.6, "XA": 0.9, "XSS": 0.0},
        "per_model_unit": True,
    }
    asm1 = model_info("asm1")["settler_tss"]
    assert asm1["factors"]["XND"] == 0.0 and not asm1["per_model_unit"]
    assert model_info("ozone_bromate")["settler_tss"] is None


@pytest.mark.parametrize("path", model_files())
def test_every_shipped_and_example_species_declares_its_phase(path):
    """The name rule is only for models that do not declare a phase; every
    model aquakin ships, and every example, declares one for every species
    (inherited ones included)."""
    data = resolve_model_data(Path(path).read_text(), path, base_dir=Path(path).parent)
    assert [s["name"] for s in data["species"] if "phase" not in s] == []
