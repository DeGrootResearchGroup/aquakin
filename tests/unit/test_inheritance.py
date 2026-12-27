"""Declarative YAML model inheritance: model.extends + add/modify/remove (#246)."""

import jax.numpy as jnp
import pytest

import aquakin
from aquakin.schema.inheritance import apply_remove, merge_spec, pop_inheritance_keys


def _write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def _derived(tmp_path, body):
    return _write(tmp_path, "derived.yaml", body)


# --- end-to-end: a derived model extending the shipped asm1 ----------------


def test_extends_inherits_the_whole_base(tmp_path):
    """A derived model that only renames inherits every species, reaction and
    parameter of its base."""
    net = aquakin.load_model_from_file(
        _derived(
            tmp_path,
            """
model:
  name: asm1_renamed
  extends: asm1
""",
        )
    )
    base = aquakin.load_model("asm1")
    assert net.name == "asm1_renamed"
    assert net.species == base.species
    assert net.reaction_names == base.reaction_names
    assert net.parameters == base.parameters
    assert jnp.allclose(net.default_parameters(), base.default_parameters())


def test_extends_adds_parameter_and_overrides_expression(tmp_path):
    """The motivating case (#208/#246): add a parameter and override the two
    heterotroph rate expressions; everything else inherited."""
    net = aquakin.load_model_from_file(
        _derived(
            tmp_path,
            """
model:
  name: asm1_nutrient
  extends: asm1
parameters:
  KNH_H: {value: 0.05, units: "g_N/m3", bounds: [0.001, 1.0]}
expressions:
  rho_hetero_aerobic: "muH * [SS] / (KS + [SS]) * [SO] / (KOH + [SO]) * [SNH] / (KNH_H + [SNH]) * [XB_H]"
""",
        )
    )
    base = aquakin.load_model("asm1")
    assert "KNH_H" in net.param_index and "KNH_H" not in base.param_index
    assert net.species == base.species  # rest inherited
    assert net.reaction_names == base.reaction_names
    # The shipped asm1_ammonia_limitation is exactly this pattern.
    amm = aquakin.load_model("asm1_ammonia_limitation")
    assert "KNH_H" in amm.param_index


def test_extends_reaction_field_merge_keeps_base_stoichiometry(tmp_path):
    """Overriding a reaction by name merges fields: change the rate, keep the
    inherited stoichiometry."""
    net = aquakin.load_model_from_file(
        _derived(
            tmp_path,
            """
model:
  name: asm1_rate_tweak
  extends: asm1
parameters:
  scale: {value: 2.0}
reactions:
  - name: aerobic_growth_heterotrophs
    rate: "scale * rho_hetero_aerobic"
""",
        )
    )
    base = aquakin.load_model("asm1")
    i = net.reaction_names.index("aerobic_growth_heterotrophs")
    p = net.default_parameters()
    # Same stoichiometry as the base (inherited), only the rate scaled.
    assert jnp.allclose(net.compute_stoich(p)[i], base.compute_stoich(base.default_parameters())[i])


def test_extends_add_new_reaction(tmp_path):
    net = aquakin.load_model_from_file(
        _derived(
            tmp_path,
            """
model:
  name: asm1_extra
  extends: asm1
parameters:
  k_extra: {value: 0.1}
reactions:
  - name: extra_decay
    rate: "k_extra * [XP]"
    stoichiometry: {XP: -1, XI: 1}
""",
        )
    )
    assert "extra_decay" in net.reaction_names
    assert len(net.reaction_names) == len(aquakin.load_model("asm1").reaction_names) + 1


def test_remove_reaction_and_parameter(tmp_path):
    net = aquakin.load_model_from_file(
        _derived(
            tmp_path,
            """
model:
  name: asm1_no_ammonification
  extends: asm1
remove:
  reactions: [ammonification]
""",
        )
    )
    assert "ammonification" not in net.reaction_names
    assert "ammonification" in aquakin.load_model("asm1").reaction_names


def test_remove_block_explicit_null_is_treated_as_empty(tmp_path):
    """A `remove:` block set to an explicit null (e.g. `reactions: null`) removes
    nothing for that block -- `remove.get(block) or []` collapses None to empty --
    rather than erroring. The base is inherited intact."""
    net = aquakin.load_model_from_file(
        _derived(
            tmp_path,
            """
model:
  name: asm1_remove_null
  extends: asm1
remove:
  reactions: null
""",
        )
    )
    base = aquakin.load_model("asm1")
    assert net.reaction_names == base.reaction_names  # nothing removed
    assert net.species == base.species


# --- error handling ----------------------------------------------------------


def test_unknown_base_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="base model 'no_such_model' not found"):
        aquakin.load_model_from_file(
            _derived(
                tmp_path,
                """
model: {name: x, extends: no_such_model}
""",
            )
        )


def test_cyclic_extends_errors(tmp_path):
    _write(
        tmp_path,
        "a.yaml",
        "model: {name: a, extends: ./b.yaml}\n"
        "species: [{name: A, default_concentration: 1.0}]\n"
        "reactions: [{name: r, rate: '1.0', stoichiometry: {A: -1}}]\n",
    )
    _write(tmp_path, "b.yaml", "model: {name: b, extends: ./a.yaml}\n")
    with pytest.raises(ValueError, match="cyclic 'extends' chain"):
        aquakin.load_model_from_file(tmp_path / "a.yaml")


def test_remove_without_extends_errors(tmp_path):
    with pytest.raises(ValueError, match="'remove:' has no effect without 'extends:'"):
        aquakin.load_model_from_file(
            _derived(
                tmp_path,
                """
model: {name: x}
species: [{name: A, default_concentration: 1.0}]
reactions: [{name: r, rate: "1.0", stoichiometry: {A: -1}}]
remove: {reactions: [r]}
""",
            )
        )


def test_extends_declared_twice_errors(tmp_path):
    with pytest.raises(ValueError, match="declare 'extends' once"):
        aquakin.load_model_from_file(
            _derived(
                tmp_path,
                """
extends: asm1
model: {name: x, extends: asm1}
""",
            )
        )


def test_remove_nonexistent_reaction_errors(tmp_path):
    with pytest.raises(ValueError, match=r"remove\.reactions names .* not in the base"):
        aquakin.load_model_from_file(
            _derived(
                tmp_path,
                """
model: {name: x, extends: asm1}
remove: {reactions: [nope]}
""",
            )
        )


def test_relative_path_extends(tmp_path):
    """``extends`` resolves a relative path against the extending file's dir."""
    _write(
        tmp_path,
        "base.yaml",
        """
model: {name: tiny}
species:
  - {name: A, default_concentration: 1.0}
  - {name: B, default_concentration: 0.0}
parameters: {k: {value: 0.5}}
reactions: [{name: decay, rate: "k * [A]", stoichiometry: {A: -1, B: 1}}]
""",
    )
    net = aquakin.load_model_from_file(
        _derived(
            tmp_path,
            """
model: {name: tiny_fast, extends: ./base.yaml}
parameters: {k: {value: 2.0}}
""",
        )
    )
    assert net.name == "tiny_fast"
    assert float(net.default_parameters()[net.param_index["k"]]) == 2.0  # overridden


# --- unit: the pure merge helpers --------------------------------------------


def test_merge_spec_named_list_field_merge():
    base = {
        "reactions": [
            {"name": "r1", "rate": "a", "stoichiometry": {"A": -1}},
            {"name": "r2", "rate": "b"},
        ]
    }
    derived = {
        "reactions": [
            {"name": "r1", "rate": "c"},  # override field
            {"name": "r3", "rate": "d"},
        ]
    }  # append
    out = merge_spec(base, derived, source="<t>")
    r = {e["name"]: e for e in out["reactions"]}
    assert r["r1"] == {
        "name": "r1",
        "rate": "c",
        "stoichiometry": {"A": -1},
    }  # rate overridden, stoich kept
    assert r["r2"]["rate"] == "b"  # untouched
    assert r["r3"]["rate"] == "d"  # appended
    assert [e["name"] for e in out["reactions"]] == ["r1", "r2", "r3"]


def test_pop_inheritance_keys_reads_model_extends():
    data = {"model": {"name": "x", "extends": "asm1"}, "remove": {"reactions": ["r"]}}
    extends, remove = pop_inheritance_keys(data, "<t>")
    assert extends == "asm1" and remove == {"reactions": ["r"]}
    assert "extends" not in data["model"] and "remove" not in data


def test_apply_remove_unknown_block_errors():
    with pytest.raises(ValueError, match="unknown block"):
        apply_remove({"reactions": []}, {"widgets": ["x"]}, "<t>")


def test_merge_named_list_entry_without_name_errors():
    """A named-list entry lacking a 'name' cannot be merged by name and errors
    (inheritance.py line 85)."""
    base = {"reactions": [{"rate": "a"}]}
    derived = {"reactions": [{"name": "r1", "rate": "b"}]}
    with pytest.raises(ValueError, match="must be a mapping with a 'name'"):
        merge_spec(base, derived, source="<t>")


def test_apply_remove_non_mapping_errors():
    """A ``remove:`` that is not a mapping is rejected (inheritance.py line 107)."""
    with pytest.raises(ValueError, match="'remove:' must be a mapping"):
        apply_remove({"reactions": []}, ["reactions"], "<t>")


def test_remove_nonexistent_parameter_errors():
    """Removing a parameter absent from the base model errors
    (inheritance.py line 135)."""
    with pytest.raises(ValueError, match=r"remove\.parameters 'nope' is not in the base"):
        apply_remove({"parameters": {"k": {"value": 1.0}}}, {"parameters": ["nope"]}, "<t>")


def test_apply_remove_tolerates_nameless_base_entry():
    # A base named-list entry lacking a 'name' must be un-targetable by remove:
    # rather than tripping a bare KeyError; removing a present name still works and
    # the nameless sibling is retained.
    data = {"reactions": [{"name": "a", "rate": "1"}, {"rate": "2"}, {"name": "b", "rate": "3"}]}
    apply_remove(data, {"reactions": ["a"]}, "t")
    names = [e.get("name") for e in data["reactions"]]
    assert "a" not in names and "b" in names and None in names  # nameless retained


@pytest.mark.parametrize("block", ["species", "reactions"])
def test_merge_spec_refuses_a_name_repeated_in_the_derived_list(block):
    """A name declared twice in the derived list is refused, as it is in a file
    without ``extends:``, instead of being deep-merged into one entry (#1337)."""
    base = {block: [{"name": "a"}]}
    derived = {block: [{"name": "c", "x": 1}, {"name": "c", "y": 2}]}
    with pytest.raises(ValueError, match=f"<t>: '{block}' declares the name 'c' more than once"):
        merge_spec(base, derived, source="<t>")


def test_merge_spec_refuses_a_name_repeated_in_the_base_list():
    base = {"conditions": [{"name": "T"}, {"name": "T"}]}
    with pytest.raises(ValueError, match=r"<t> \(base\): 'conditions' declares the name 'T'"):
        merge_spec(base, {"conditions": [{"name": "pH"}]}, source="<t>")


def test_extends_file_with_a_reaction_pasted_twice_is_refused(tmp_path):
    """End to end: the derived file repeats reaction ``r2`` (neither copy in the
    base); loading it names the duplicate rather than building a hybrid."""
    _write(
        tmp_path,
        "base.yaml",
        """
model: {name: base}
species:
  - {name: A, default_concentration: 1.0}
  - {name: B}
reactions:
  - name: r1
    rate: "k * [A]"
    parameters: {k: {value: 0.5}}
    stoichiometry: {A: -1, B: 1}
""",
    )
    derived = _derived(
        tmp_path,
        """
model: {name: child, extends: base.yaml}
reactions:
  - name: r2
    rate: "k * [B]"
    parameters: {k: {value: 1.0}}
    stoichiometry: {B: -1}
  - name: r2
    rate: "k * [A]"
    stoichiometry: {A: -2}
""",
    )
    with pytest.raises(ValueError, match="'reactions' declares the name 'r2' more than once"):
        aquakin.load_model_from_file(derived)


# --- a restated stoichiometry, and remove: with a redeclaration (#1483) -----

_BASE_AB = """
model: {name: base}
species:
  - {name: A, default_concentration: 1.0}
  - {name: B}
  - {name: C}
reactions:
  - name: R
    rate: "k * [A]"
    parameters: {k: {value: 0.1, units: "1/s"}}
    stoichiometry: {A: -1, B: 1}
  - name: other
    rate: "k * [B]"
    parameters: {k: {value: 0.2, units: "1/s"}}
    stoichiometry: {B: -1}
"""


def _stoich_row(net, reaction):
    import numpy as np

    return np.asarray(net.stoich_matrix)[net.reaction_names.index(reaction)].tolist()


def test_restated_stoichiometry_merges_species_by_species(tmp_path):
    """A derived reaction's stoichiometry adds to the base's per species (the
    documented merge): A -> B restated as {A: -1, C: 1} is A -> B + C."""
    _write(tmp_path, "base.yaml", _BASE_AB)
    net = aquakin.load_model_from_file(
        _derived(
            tmp_path,
            """
model: {name: derived, extends: base.yaml}
reactions:
  - name: R
    stoichiometry: {A: -1, C: 1}
""",
        )
    )
    assert _stoich_row(net, "R") == [-1.0, 1.0, 1.0]


def test_null_drops_a_base_species_from_a_reaction(tmp_path):
    """`B: null` takes B out of the base reaction, so A -> B becomes A -> C."""
    _write(tmp_path, "base.yaml", _BASE_AB)
    net = aquakin.load_model_from_file(
        _derived(
            tmp_path,
            """
model: {name: derived, extends: base.yaml}
reactions:
  - name: R
    stoichiometry: {B: null, C: 1}
""",
        )
    )
    assert _stoich_row(net, "R") == [-1.0, 0.0, 1.0]


def test_an_empty_composition_replaces_the_bases(tmp_path):
    """``composition: {}`` declares that a species carries none of the
    quantities, over a base that gives it some; a partial one still merges."""
    body = """
model: {name: mine, extends: asm3}
species:
  - {name: SNH4, composition: {}}
  - {name: XI, composition: {P: 0.01}}
"""
    base = aquakin.load_model("asm3").composition()
    assert base["SNH4"] == {"N": 1.0} and set(base["XI"]) == {"COD", "N"}
    got = aquakin.load_model_from_file(_derived(tmp_path, body)).composition()
    assert got["SNH4"] == {}
    assert got["XI"] == {**base["XI"], "P": 0.01}
    assert {k: v for k, v in got.items() if k not in ("SNH4", "XI")} == {
        k: v for k, v in base.items() if k not in ("SNH4", "XI")
    }


def test_null_for_a_species_the_base_reaction_lacks_is_refused(tmp_path):
    _write(tmp_path, "base.yaml", _BASE_AB)
    with pytest.raises(ValueError, match=r"sets \['C'\] to null, but the base reaction"):
        aquakin.load_model_from_file(
            _derived(
                tmp_path,
                """
model: {name: derived, extends: base.yaml}
reactions:
  - name: R
    stoichiometry: {C: null}
""",
            )
        )


def test_removed_and_redeclared_reaction_replaces_the_base_one(tmp_path):
    """`remove:` applies to the base before the merge, so a reaction removed and
    declared again is the new one alone: A -> C at rate 0.1 [A], not lost."""
    import numpy as np

    _write(tmp_path, "base.yaml", _BASE_AB)
    net = aquakin.load_model_from_file(
        _derived(
            tmp_path,
            """
model: {name: derived, extends: base.yaml}
remove:
  reactions: [R]
reactions:
  - name: R
    rate: "k * [A]"
    parameters: {k: {value: 0.1, units: "1/s"}}
    stoichiometry: {A: -1, C: 1}
""",
        )
    )
    assert net.reaction_names == ["other", "R"]
    assert _stoich_row(net, "R") == [-1.0, 0.0, 1.0]
    dcdt = np.asarray(net.dCdt(net.default_concentrations(), net.default_parameters(), {}, 0))
    np.testing.assert_allclose(dcdt, [-0.1, 0.0, 0.1], rtol=1e-12, atol=0)


def test_a_removed_species_loses_its_coefficient_in_every_reaction(tmp_path):
    """`remove: {species: [B]}` takes B out of R's stoichiometry too, so A -> B
    becomes A -> (nothing) and the model loads without naming B anywhere."""
    _write(tmp_path, "base.yaml", _BASE_AB)
    net = aquakin.load_model_from_file(
        _derived(
            tmp_path,
            """
model: {name: derived, extends: base.yaml}
remove: {species: [B], reactions: [other]}
""",
        )
    )
    assert net.species == ["A", "C"]
    assert _stoich_row(net, "R") == [-1.0, 0.0]


@pytest.mark.parametrize("override", ["", "    stoichiometry: {B: null}\n"])
def test_a_removed_species_may_still_be_nulled_by_hand(tmp_path, override):
    """A file that also writes the removed species as null loads the same."""
    _write(tmp_path, "base.yaml", _BASE_AB)
    reactions = f"reactions:\n  - name: R\n{override}" if override else ""
    net = aquakin.load_model_from_file(
        _derived(
            tmp_path,
            "model: {name: derived, extends: base.yaml}\n"
            "remove: {species: [B], reactions: [other]}\n" + reactions,
        )
    )
    assert _stoich_row(net, "R") == [-1.0, 0.0]


_NEW_REACTION_NAMING_B = """
model: {name: derived, extends: base.yaml}
remove: {species: [B], reactions: [other]}
reactions:
  - name: extra
    rate: "k * [A]"
    parameters: {k: {value: 0.3, units: "1/s"}}
    stoichiometry: {A: -1, B: 0.5}
"""


@pytest.mark.parametrize(
    ("reactions", "name"),
    [
        (_NEW_REACTION_NAMING_B.split("reactions:\n", 1)[1], "extra"),
        ("  - name: R\n    stoichiometry: {B: 2}\n", "R"),
    ],
    ids=["new reaction", "restated base reaction"],
)
def test_a_coefficient_the_file_gives_a_removed_species_is_refused(tmp_path, reactions, name):
    """A coefficient the derived file itself gives a species its `remove:`
    removes, in a new reaction or a restated base one, is refused naming the
    reaction and the species (issue #1642, owner's decision): it used to be
    dropped with the base's, and the model loaded without it."""
    _write(tmp_path, "base.yaml", _BASE_AB)
    path = _derived(
        tmp_path,
        "model: {name: derived, extends: base.yaml}\n"
        "remove: {species: [B], reactions: [other]}\n"
        "reactions:\n" + reactions,
    )
    with pytest.raises(
        ValueError,
        match=rf"reaction '{name}' gives a coefficient to 'B', which remove: removes; "
        r"declare it again under species:, or leave the coefficient out\.",
    ):
        aquakin.load_model_from_file(path)


def test_a_refused_coefficient_loads_once_its_species_is_declared_again(tmp_path):
    """Following the refusal's advice, declaring the removed species again
    under `species:`, keeps the file's own coefficient: the new reaction is
    A -> 0.5 B, and the base reaction R keeps its B too."""
    _write(tmp_path, "base.yaml", _BASE_AB)
    net = aquakin.load_model_from_file(
        _derived(
            tmp_path,
            _NEW_REACTION_NAMING_B.replace(
                "reactions:\n  - name: extra", "species:\n  - {name: B}\nreactions:\n  - name: extra"
            ),
        )
    )
    assert net.species == ["A", "C", "B"]
    assert _stoich_row(net, "extra") == [-1.0, 0.0, 0.5]
    assert _stoich_row(net, "R") == [-1.0, 0.0, 1.0]


def test_a_removed_and_redeclared_species_keeps_its_coefficients(tmp_path):
    """A species removed and declared again replaces the base entry; the
    reactions still name it."""
    _write(tmp_path, "base.yaml", _BASE_AB)
    net = aquakin.load_model_from_file(
        _derived(
            tmp_path,
            """
model: {name: derived, extends: base.yaml}
remove: {species: [B]}
species:
  - {name: B, default_concentration: 2.0}
""",
        )
    )
    assert net.species == ["A", "C", "B"]
    assert _stoich_row(net, "R") == [-1.0, 0.0, 1.0]
    assert float(net.default_concentrations()[net.species_index["B"]]) == 2.0


@pytest.mark.parametrize(
    "extra, error, message",
    [
        ("reactions:\n  - {name: other, stoichiometry: {C: 1}}\n", KeyError,
         "rate expression references undeclared species 'B'"),
        ("", ValueError, "Reaction 'other' must declare at least one species"),
        ("remove: {species: [B], reactions: [other]}\nreactions:\n  - {name: new, rate: k}\n",
         ValueError, "Reaction 'new' must declare at least one species"),
    ],
)
def test_a_reaction_left_naming_or_emptied_by_a_removed_species_is_refused(
    tmp_path, extra, error, message
):
    """`other` runs at k [B] and only consumes B: its rate still names B, and
    without another coefficient it is left with none. A new reaction with no
    stoichiometry at all gets the schema's own refusal."""
    _write(tmp_path, "base.yaml", _BASE_AB)
    with pytest.raises(error, match=message):
        aquakin.load_model_from_file(
            _derived(
                tmp_path,
                "model: {name: derived, extends: base.yaml}\n"
                + ("" if extra.startswith("remove") else "remove: {species: [B]}\n")
                + extra,
            )
        )
