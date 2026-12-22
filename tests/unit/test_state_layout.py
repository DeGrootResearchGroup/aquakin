"""The declared state layout's types and its inventory (``plant/state_layout.py``).

Each test checks a value against a hand-built expectation: the entries a
species block makes from the model's metadata, the matrix of carried species,
and the inventory ``(state * V) @ carries @ content`` worked out by hand.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant.state_layout import (
    StateEntry,
    StateLayout,
    compartment_vector,
    layout_inventory,
    scalar,
    species_block,
)


def test_a_species_block_takes_phase_and_unit_from_the_model(adm1):
    """Every entry has the model's own phase and unit and carries one unit of its
    species; ``held_in`` moves the named species to another compartment."""
    block = species_block(adm1, held_in={"S_gas_ch4": "gas"})
    assert [e.name for e in block] == list(adm1.species)
    by_name = {e.name: e for e in block}
    assert by_name["S_gas_ch4"].phase == "gas"
    assert by_name["S_gas_ch4"].compartment == "gas"
    assert by_name["S_gas_h2"].phase == "gas"
    assert by_name["S_gas_h2"].compartment == "liquid"
    assert by_name["X_ac"].phase == "particulate"
    assert by_name["S_ac"].phase == "soluble"
    assert by_name["S_IC"].unit == adm1.units_of("S_IC")
    assert by_name["S_IC"].unit != by_name["S_ac"].unit
    assert all(e.carries == ((e.name, 1.0),) for e in block)


def test_a_prefixed_subset_block_names_and_places_its_entries(asm1):
    block = species_block(asm1, prefix="layer3", compartment="layer3", species=["XS", "XB_H"])
    assert [(e.name, e.compartment, e.carries) for e in block] == [
        ("layer3.XS", "layer3", (("XS", 1.0),)),
        ("layer3.XB_H", "layer3", (("XB_H", 1.0),)),
    ]


def _toy_layout():
    """Two species in a liquid, one lumped entry in a layer, a volume and a
    signed integral."""
    return StateLayout.of(
        (
            StateEntry("A", "soluble", "g/m3", "liquid", (("A", 1.0),)),
            StateEntry("B", "particulate", "g/m3", "liquid", (("B", 1.0),)),
            StateEntry(
                "layer1.TSS",
                "particulate",
                "gTSS/m3",
                "layer1",
                (("A", 0.25), ("B", 0.5)),
                approximate=(("N", "estimated"),),
            ),
        ),
        (scalar("V", "m3"), scalar("Q", "m3/{clock}"), scalar("integral", signed=True)),
    )


def test_the_layout_reports_names_phases_units_and_signed_entries():
    lay = _toy_layout()
    assert lay.size == 6
    assert lay.names == ("A", "B", "layer1.TSS", "V", "Q", "integral")
    assert lay.phases == ("soluble", "particulate", "particulate", "none", "none", "none")
    assert lay.units("h") == ("g/m3", "g/m3", "gTSS/m3", "m3", "m3/h", "")
    assert lay.units(None)[4] == "m3/time"
    assert lay.signed == ("integral",)
    assert lay.compartments == ("liquid", "layer1")
    assert lay.caveats() == {"N": "estimated"}


def test_the_carry_matrix_places_each_weight_on_its_species():
    expected = np.zeros((6, 2))
    expected[0, 0] = 1.0
    expected[1, 1] = 1.0
    expected[2] = [0.25, 0.5]
    np.testing.assert_array_equal(_toy_layout().carry_matrix(["A", "B"]), expected)
    # Another species order permutes the columns.
    np.testing.assert_array_equal(_toy_layout().carry_matrix(["B", "A"]), expected[:, ::-1])


def test_the_inventory_is_each_entry_times_its_volume_times_its_content():
    """By hand: liquid 10 m³ holds A = 2, B = 3; layer 4 m³ holds TSS 8 carrying
    A at 0.25 and B at 0.5; the V, Q and integral entries hold nothing."""
    state = jnp.asarray([2.0, 3.0, 8.0, 99.0, 7.0, -5.0])
    volumes = {"liquid": 10.0, "layer1": 4.0}
    content = {"COD": jnp.asarray([1.0, 1.5]), "N": jnp.asarray([0.0, 0.1])}
    # A: 10*2 + 4*8*0.25 = 28; B: 10*3 + 4*8*0.5 = 46.
    inv = layout_inventory(_toy_layout(), ["A", "B"], state, volumes, content)
    assert float(inv["COD"]) == pytest.approx(28.0 + 1.5 * 46.0, rel=1e-15)
    assert float(inv["N"]) == pytest.approx(0.1 * 46.0, rel=1e-15)


def test_the_inventory_traces_over_saved_states():
    """``layout_inventory`` maps over a batch of states (the balance vmaps it),
    giving each state's own inventory."""
    states = jnp.asarray([[2.0, 3.0, 8.0, 0, 0, 0], [1.0, 0.0, 0.0, 0, 0, 0]])
    content = {"COD": jnp.asarray([1.0, 1.0])}

    def one(s):
        return layout_inventory(_toy_layout(), ["A", "B"], s, {"liquid": 10.0, "layer1": 4.0},
                                content)["COD"]

    np.testing.assert_allclose(np.asarray(jax.vmap(one)(states)), [74.0, 10.0], rtol=1e-15)


def test_an_empty_layout_holds_nothing():
    lay = StateLayout()
    assert lay.size == 0 and lay.names == ()
    assert compartment_vector(lay, {}).shape == (0,)
    assert layout_inventory(lay, ["A"], jnp.zeros((0,)), {}, {"COD": jnp.ones(1)}) == {
        "COD": pytest.approx(0.0, abs=0)
    }


def test_a_compartment_without_a_volume_is_refused():
    with pytest.raises(KeyError, match=r"gives no volume for \['layer1'\]"):
        compartment_vector(_toy_layout(), {"liquid": 1.0})


def test_species_head_recognizes_a_leading_concentration_vector(asm1):
    assert StateLayout.of(species_block(asm1), (scalar("V", "m3"),)).species_head(asm1)
    assert not StateLayout.of(
        species_block(asm1, prefix="layer1", compartment="layer1")
    ).species_head(asm1)
    assert not StateLayout.of((scalar("V", "m3"),), species_block(asm1)).species_head(asm1)


def test_a_head_of_loads_is_not_a_concentration_vector(asm1):
    """A species block in another unit than the model's (a delay's held loads)
    is not indexable as concentrations."""
    loads = tuple(
        StateEntry(sp, e.phase, f"{e.unit}·m3/d", "transit", ((sp, 1.0),))
        for sp, e in zip(asm1.species, species_block(asm1), strict=True)
    )
    assert not StateLayout.of(loads).species_head(asm1)


def test_an_unknown_phase_is_refused():
    with pytest.raises(ValueError, match=r"phase 'liquid' is not one of"):
        StateEntry("A", "liquid", "g/m3")


def test_carried_content_needs_a_compartment():
    with pytest.raises(ValueError, match=r"carries \['A'\] but names no compartment"):
        StateEntry("A", "soluble", "g/m3", carries=(("A", 1.0),))


def test_a_non_material_entry_carries_nothing():
    with pytest.raises(ValueError, match=r"phase 'none' \(no material\) but carries"):
        StateEntry("V", "none", "m3", "liquid", (("A", 1.0),))


def test_a_name_used_twice_is_refused():
    with pytest.raises(ValueError, match=r"names \['V'\] more than once"):
        StateLayout.of((scalar("V"), scalar("V")))
