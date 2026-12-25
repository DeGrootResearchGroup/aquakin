"""Which solids of a model precipitate only onto themselves (`seeded_solids`)."""

import pytest

import aquakin
from aquakin.core.mineral_seeds import seeded_solids


@pytest.mark.parametrize(
    "name, solids",
    [
        ("asm2d_chemp", ("X_FePO4", "X_FeOH3")),
        ("precipitation_metal_phosphate", ("X_FePO4", "X_AlPO4", "X_FeOH3", "X_AlOH3")),
        ("precipitation_metal_phosphate_bounded", ("X_FePO4", "X_AlPO4", "X_FeOH3", "X_AlOH3")),
        ("precipitation_struvite_calcite", ("X_struvite", "X_calcite")),
        # Relaxes onto the algebraic equilibrium, so it forms from nothing.
        ("precipitation_metal_phosphate_equilibrium", ()),
        # Its metal phosphate forms from XMeOH and SPO4, not onto itself, and a
        # biomass that grows on itself is not a mineral.
        ("asm2d", ()),
    ],
)
def test_the_solids_that_need_a_seed(name, solids):
    assert seeded_solids(aquakin.load_model(name)) == solids


def test_the_solids_that_take_a_given_metal():
    model = aquakin.load_model("precipitation_metal_phosphate")
    assert seeded_solids(model, consuming="S_Fe3") == ("X_FePO4", "X_FeOH3")
    assert seeded_solids(model, consuming="S_Al") == ("X_AlPO4", "X_AlOH3")
