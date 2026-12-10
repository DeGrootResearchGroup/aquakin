"""The ``populations:`` block: validated against the species, compiled to
``CompiledModel.populations``, and merged by name under ``extends:``."""

import pytest

import aquakin
from aquakin.core.compiler import compile_model
from aquakin.core.populations import Population
from aquakin.schema.model_spec import ModelSpec
from tests.helpers import write_yaml

_SPECIES = [{"name": n} for n in ("S", "NH4", "NO3", "XH", "XA", "XSTO")]
_REACTIONS = [{"name": "growth", "rate": "[S]", "stoichiometry": {"S": -1, "XH": 1}}]


def _spec(populations):
    return ModelSpec.model_validate(
        {
            "model": {"name": "pops"},
            "species": _SPECIES,
            "reactions": _REACTIONS,
            "populations": populations,
        }
    )


_HETEROTROPHS = {"name": "H", "biomass": "XH", "stores": ["XSTO"], "substrates": ["S", "XSTO"]}
_NITRIFIERS = {"name": "A", "biomass": "XA", "substrates": ["NH4"], "may_produce": ["NO3"]}


def test_the_block_compiles_to_populations_in_declaration_order():
    model = compile_model(_spec([_HETEROTROPHS, dict(_NITRIFIERS, description="nitrifiers")]))
    assert model.populations == (
        Population("H", "XH", stores=("XSTO",), substrates=("S", "XSTO")),
        Population("A", "XA", substrates=("NH4",), may_produce=("NO3",), description="nitrifiers"),
    )


def test_a_model_without_the_block_has_no_populations():
    assert compile_model(_spec([])).populations == ()


@pytest.mark.parametrize(
    ("populations", "match"),
    [
        ([_HETEROTROPHS, dict(_NITRIFIERS, name="H")], r"Duplicate population names: \['H', 'H'\]"),
        (
            [dict(_HETEROTROPHS, biomass="XHH")],
            r"'H' biomass names undeclared species 'XHH'. Did you mean: XH\?",
        ),
        ([dict(_HETEROTROPHS, stores=["XSO"])], r"'H' stores names undeclared species 'XSO'"),
        ([dict(_HETEROTROPHS, substrates=["SS"])], r"'H' substrates names undeclared species 'SS'"),
        (
            [dict(_NITRIFIERS, may_produce=["NO2"])],
            r"'A' may_produce names undeclared species 'NO2'",
        ),
        ([_HETEROTROPHS, dict(_NITRIFIERS, biomass="XH")], r"'H' and 'A' both declare 'XH'"),
        ([dict(_HETEROTROPHS, stores=["XH"])], r"'H' lists its biomass 'XH' among its own"),
        ([dict(_HETEROTROPHS, substrates=["XH"])], r"'H' lists its biomass 'XH' among its own"),
    ],
    ids=[
        "duplicate-name",
        "undeclared-biomass",
        "undeclared-store",
        "undeclared-substrate",
        "undeclared-product",
        "shared-biomass",
        "biomass-as-store",
        "biomass-as-substrate",
    ],
)
def test_an_inconsistent_block_is_refused(populations, match):
    with pytest.raises(ValueError, match=match):
        _spec(populations)


def test_a_population_needs_a_substrate():
    with pytest.raises(ValueError, match="substrates\n  List should have at least 1 item"):
        _spec([dict(_HETEROTROPHS, substrates=[])])


def test_two_populations_may_share_a_store():
    """Stores are not owned exclusively: two populations can draw on one pool."""
    shared = dict(_NITRIFIERS, stores=["XSTO"])
    assert compile_model(_spec([_HETEROTROPHS, shared])).populations[1].stores == ("XSTO",)


_BASE = """
model: {name: base}
species: [{name: S}, {name: NH4}, {name: NO3}, {name: XH}, {name: XA}]
reactions:
  - {name: growth, rate: "[S]", stoichiometry: {S: -1, XH: 1}}
populations:
  - {name: H, biomass: XH, substrates: [S]}
  - {name: A, biomass: XA, substrates: [NH4], may_produce: [NO3]}
"""


def test_extends_merges_populations_by_name_and_remove_drops_one(tmp_path):
    """A derived model overrides one field of a base population, keeping the
    others, adds a population, and removes one."""
    (tmp_path / "base.yaml").write_text(_BASE)
    derived = write_yaml(
        tmp_path,
        """
model: {name: derived, extends: base.yaml}
species: [{name: XB}]
populations:
  - {name: H, substrates: [S, NH4]}
  - {name: B, biomass: XB, substrates: [S]}
remove:
  populations: [A]
""",
    )
    model = aquakin.load_model_from_file(derived)
    assert model.populations == (
        Population("H", "XH", substrates=("S", "NH4")),
        Population("B", "XB", substrates=("S",)),
    )
