"""A declared composition may be written as expressions of parameters.

A species' ``composition:`` content may be a number or an expression of
parameters and numbers. The table is compiled once and evaluated at the
parameter vector a caller gives, so the conservation check, measured channels
and the mass balance's content vectors all follow a calibrated fraction. A
species flagged ``excluded_from_lab_cod`` carries no COD under the lab-COD
convention. A model declares a composition on every species or on none, and
``auto`` refuses to balance on an expression content.
"""

import re

import numpy as np
import pytest

import aquakin
from aquakin.plant.measures import measure_map
from aquakin.utils.composition import canonical_content
from tests.conftest import FIXTURES
from tests.helpers import write_yaml

# Growth on S with yield Y; the biomass carries i_N of nitrogen, which the
# ammonia coefficient supplies, so COD and N balance at every Y and i_N.
_MODEL = """
model: {name: n_toy}
parameters:
  i_N: {value: 0.08}
  Y: {value: 0.6}
species:
  - {name: S, units: gCOD/m3, composition: {COD: 1.0, N: 0.03}}
  - {name: X, units: gCOD/m3, composition: {COD: 1.0, N: i_N}}
  - {name: NH, units: gN/m3, composition: {N: 1.0}}
  - {name: O, units: gO2/m3, composition: {COD: -1.0}}
  - {name: NO3, units: gN/m3, composition: {COD: "-32/7", N: 1.0}, excluded_from_lab_cod: true, nitrogen_form: oxidized}
  - {name: C, units: gC/m3, composition: {}}
reactions:
  - name: growth
    rate: "mu * [S] * [X]"
    parameters: {mu: {value: 1.0}}
    stoichiometry: {S: "-1/Y", X: 1, O: "-(1-Y)/Y", NH: "0.03/Y - i_N"}
"""


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    return aquakin.load_model_from_file(write_yaml(tmp_path_factory.mktemp("toy"), _MODEL))


def _with(model, **values):
    p = np.asarray(model.default_parameters(), float).copy()
    for name, value in values.items():
        p[model.param_index[name]] = value
    return p


def test_an_expression_content_is_evaluated_at_the_parameters(model):
    assert model.species_composition["X"] == {"COD": 1.0, "N": "i_N"}
    assert model.composition()["X"] == {"COD": 1.0, "N": 0.08}
    assert model.composition(params=_with(model, i_N=0.11))["X"] == {"COD": 1.0, "N": 0.11}
    assert model.composition()["NO3"]["COD"] == pytest.approx(-32 / 7, rel=1e-15)
    assert model.composition()["C"] == {}


@pytest.mark.parametrize("i_N", [0.05, 0.12])
def test_conservation_holds_at_every_parameter_value(model, i_N):
    p = _with(model, i_N=i_N, Y=0.45)
    assert model.check_conservation(params=p, atol=1e-12, rtol=0) == []
    # The table at the defaults counts the biomass at 0.08 g N while the
    # ammonia coefficient supplies i_N, so N is off by 0.08 - i_N.
    stale = model.check_conservation(params=p, atol=1e-12, rtol=0, composition=model.composition())
    assert [(r, q) for r, q, _ in stale] == [("growth", "N")]
    assert stale[0][2] == pytest.approx(0.08 - i_N, rel=1e-12)


def test_lab_cod_leaves_out_only_the_flagged_species(model):
    lab = model.composition(electron_acceptor_cod=False)
    assert lab["NO3"] == {"N": 1.0}
    assert lab["O"] == {"COD": -1.0}  # oxygen is not flagged
    j = model.species_index["NO3"]
    assert canonical_content(model, "COD")[j] == pytest.approx(-32 / 7, rel=1e-15)
    assert canonical_content(model, "COD", electron_acceptor_cod=False)[j] == 0.0


def test_measured_nitrogen_follows_the_expression(model):
    m = measure_map(model, ("TN",))
    expected = {"S": 0.03, "X": 0.08, "NH": 1.0, "NO3": 1.0}
    assert dict(zip(model.species, m.W[:, 0], strict=True)) == pytest.approx(
        {s: expected.get(s, 0.0) for s in model.species}, rel=1e-15, abs=0
    )
    # TN moves with i_N through the biomass's content only, one for one.
    assert m.params == ("i_N",)
    slope = np.zeros(model.n_species)
    slope[model.species_index["X"]] = 1.0
    np.testing.assert_allclose(m.dW[0, :, 0], slope, rtol=1e-9, atol=1e-12)
    j = model.species_index["X"]
    assert canonical_content(model, "N", params=_with(model, i_N=0.11))[j] == 0.11


def test_a_model_with_a_declared_composition_has_measured_channels():
    # wats_sewer declares a composition on every species but has no shipped
    # table, so its COD and TN channels read the declared one.
    net = aquakin.load_model("wats_sewer")
    m = measure_map(net, ("COD", "TN"))
    comp = net.composition(electron_acceptor_cod=False)
    cod = [max(comp[s].get("COD", 0.0), 0.0) for s in net.species]
    np.testing.assert_array_equal(m.W[:, 0], cod)
    assert m.W[net.species_index["X_BH"], 1] == 0.07
    assert m.W[net.species_index["S_NO"], 1] == 1.0


def test_every_species_declares_a_composition_or_none(tmp_path):
    partial = _MODEL.replace("  - {name: C, units: gC/m3, composition: {}}", "  - {name: C, units: gC/m3}")
    with pytest.raises(ValueError, match=r"species \['C'\] declare no `composition:`"):
        aquakin.load_model_from_file(write_yaml(tmp_path, partial))
    # The message's advice, `composition: {}`, is the fixture's own C species.
    assert aquakin.load_model_from_file(write_yaml(tmp_path, _MODEL)).composition()["C"] == {}


def test_the_flag_needs_a_cod_to_leave_out(tmp_path):
    body = _MODEL.replace("{name: C, units: gC/m3, composition: {}}",
                          "{name: C, units: gC/m3, composition: {}, excluded_from_lab_cod: true}")
    with pytest.raises(ValueError, match="sets excluded_from_lab_cod but its composition declares no COD"):
        aquakin.load_model_from_file(write_yaml(tmp_path, body))


@pytest.mark.parametrize(
    ("content", "error", "match"),
    [
        ('""', ValueError, r"composition\['N'\] is an empty expression"),
        ("i_Q", KeyError, r"Composition of 'X' \['N'\] references identifier 'i_Q' which is not a model-level"),
        ('"[S] * i_N"', ValueError, r"Composition of 'X' \['N'\] uses an unsupported expression element \(SpeciesNode\)"),
        ('"i_N *"', ValueError, r"Failed to parse composition of 'X' \['N'\]"),
        (".inf", ValueError, r"composition\['N'\] must be finite"),
    ],
)
def test_a_bad_content_is_refused_at_load(tmp_path, content, error, match):
    body = _MODEL.replace("composition: {COD: 1.0, N: i_N}", f"composition: {{COD: 1.0, N: {content}}}")
    with pytest.raises(error, match=match):
        aquakin.load_model_from_file(write_yaml(tmp_path, body))


def test_auto_refuses_to_balance_on_an_expression_content(tmp_path):
    body = _MODEL.replace('NH: "0.03/Y - i_N"', "NH: auto").replace(
        "model: {name: n_toy}", "model: {name: n_toy}\nconserved_for: [N]"
    )
    with pytest.raises(ValueError, match=r"composition of 'X', whose N content is an expression \('i_N'\)"):
        aquakin.load_model_from_file(write_yaml(tmp_path, body))
    # As the message says, the coefficient written out loads and balances.
    body = _MODEL.replace("model: {name: n_toy}", "model: {name: n_toy}\nconserved_for: [N]")
    net = aquakin.load_model_from_file(write_yaml(tmp_path, body))
    assert net.check_conservation(atol=1e-12, rtol=0) == []


def test_a_model_with_no_composition_has_no_content():
    # ozone_bromate declares no composition and has no shipped table.
    net = aquakin.load_model("ozone_bromate")
    with pytest.raises(KeyError, match="'ozone_bromate', and it declares no `composition:` on its species"):
        canonical_content(net, "COD")


def test_a_table_passed_in_is_used_instead_of_the_models_own(model):
    vec = canonical_content(model, "N", composition={"X": {"N": 0.5}, "NO3": {"COD": 2.0}})
    expected = np.zeros(model.n_species)
    expected[model.species_index["X"]] = 0.5
    np.testing.assert_array_equal(vec, expected)


# --- a content written as a parameter is read in the parameter's unit (#1711) ---


@pytest.fixture(scope="module")
def asm1_kg_cod_models():
    """``asm1`` with its COD species and ``KS`` in ``kg_COD/m3``, the nitrogen
    fractions ``i_XB`` / ``i_XP`` left in ``g_N/g_COD`` (``"per_gram"``, whose
    kinetics are 1000 times off in nitrogen) or declared in ``g_N/kg_COD``
    (``"per_kg"``, consistent), each at the shipped model's state."""
    return {
        case: aquakin.load_model_from_file(FIXTURES / f"asm1_kg_cod_fractions_{case}.yaml")
        for case in ("per_gram", "per_kg")
    }


def _shipped_state_in(model, asm1):
    """The shipped ``asm1``'s default state written in ``model``'s units (its
    COD species in kg rather than g)."""
    scale = {sp: 1e-3 for sp, unit in model.species_units.items() if unit.startswith("kg")}
    C = np.asarray(asm1.default_concentrations())
    return np.array([C[asm1.species_index[sp]] * scale.get(sp, 1.0) for sp in model.species])


@pytest.mark.parametrize("case", ["per_gram", "per_kg"])
def test_a_parameter_content_is_read_in_its_declared_unit(asm1_kg_cod_models, asm1, case):
    """The nitrogen a state holds is the shipped ``asm1``'s at the same
    physical state (77.1 g N/m3), whether ``i_XB`` / ``i_XP`` declare
    ``g_N/g_COD`` or ``g_N/kg_COD`` (issue #1711, owner's decision: convert).
    Declared in ``g_N/kg_COD`` (86, 60) they used to be read as g N per g COD,
    1000 times too much nitrogen (56 121 g N/m3)."""
    model = asm1_kg_cod_models[case]
    expected = float(canonical_content(asm1, "N") @ np.asarray(asm1.default_concentrations()))
    assert expected == pytest.approx(77.1, rel=1e-9)
    total = float(canonical_content(model, "N") @ _shipped_state_in(model, asm1))
    assert total == pytest.approx(expected, rel=1e-12)


def test_check_conservation_reads_contents_as_the_mass_balance_does(asm1_kg_cod_models):
    """``check_conservation`` reads each content per unit of the species'
    declared concentration, as ``canonical_content`` does (issue #1711).
    Fractions left in ``g_N/g_COD`` beside biomass in ``kg_COD/m3`` give an
    ammonia coefficient of -0.086 g N per kg of biomass formed, which carries
    86 g N: every growth reaction loses 85.9 g N. Declared in ``g_N/kg_COD``
    the same reactions balance nitrogen. The check used to compare raw
    coefficients with raw contents, so it reported nothing for the first.
    (Both models keep oxygen in ``g_O2/m3`` beside kg of biomass, so their COD
    does not balance, which the check now reports too; nitrogen is the case.)"""
    per_gram = asm1_kg_cod_models["per_gram"].check_conservation(quantities=["N"])
    growth = {r: v for r, q, v in per_gram if r.endswith("growth_heterotrophs")}
    assert set(growth) == {"aerobic_growth_heterotrophs", "anoxic_growth_heterotrophs"}
    for residual in growth.values():
        assert residual == pytest.approx(86.0 - 0.086, rel=1e-9)
    assert asm1_kg_cod_models["per_kg"].check_conservation(quantities=["N"]) == []


@pytest.mark.parametrize(
    ("content", "species_unit", "parameter_unit", "factor"),
    [
        ("i_N", "kg_COD/m3", "g_N/kg_COD", 1e-3),  # per kg of the measure -> per g
        ("i_N", "g_COD/m3", "g_N/g_COD", 1.0),  # already per gram
        ("i_N", "mmol/m3", "g_N/mmol", 1e3),  # an amount: per mole
        ("i_N", "g_COD/m3", "", 1.0),  # no declared unit: read as written
        ("i_N", "widgets/m3", "g_N/kg_COD", 1.0),  # the species' unit cannot be read
        ("i_N", "-", "g_N/kg_COD", 1.0),  # the species' unit is not a concentration
        ("i_N", "g_COD/m3", "1/d", 1.0),  # not a ratio of masses: read as written
        ("2 * i_N", "kg_COD/m3", "g_N/kg_COD", 2e-3 / 2),  # an expression: its unit is i_N's
        (0.08, "kg_COD/m3", "g_N/kg_COD", 1.0),  # a number
    ],
)
def test_content_unit_factor(content, species_unit, parameter_unit, factor):
    """A content written with parameters is brought to grams per gram (or per
    mole) of the species' measure from the unit its parameters declare (an
    expression's unit inferred as the units audit infers a coefficient's); a
    number, or a unit the factor cannot be read from, leaves the content as
    written."""
    from aquakin.core.declared_composition import content_unit_factor

    units = {"i_N": parameter_unit} if parameter_unit else {}
    assert content_unit_factor(content, species_unit, units) == pytest.approx(
        factor, rel=1e-12
    )


def test_an_expression_content_is_read_in_its_parameters_units(tmp_path):
    """A content written as an expression of parameters (``2 * h_N``) is read in
    the unit the expression has from its parameters' declared units: with
    ``h_N`` = 43 g N/kg COD, the biomass holds 0.086 g N per g COD, 86 g N per
    kg of its declared concentration, which the decay's 86 g N of ammonia per
    kg balances. It used to be read as 86 g N per g COD."""
    model = aquakin.load_model_from_file(
        write_yaml(
            tmp_path,
            """
model: {name: expression_content}
parameters:
  h_N: {value: 43.0, units: "g_N/kg_COD"}
species:
  - {name: X, units: kg_COD/m3, composition: {COD: 1.0, N: "2 * h_N"}}
  - {name: NH, units: g_N/m3, composition: {N: 1.0}}
reactions:
  - name: decay
    rate: "b * [X]"
    parameters: {b: {value: 0.1, units: "1/d"}}
    stoichiometry: {X: -1, NH: 86.0}
""",
        )
    )
    assert canonical_content(model, "N")[model.species_index["X"]] == pytest.approx(
        86.0, rel=1e-12
    )
    assert model.check_conservation(quantities=["N"]) == []


def test_an_auto_coefficient_is_solved_in_its_species_units(tmp_path):
    """An ``auto`` coefficient is solved with each content read at its species'
    unit scale: substrate and biomass in ``kg_COD/m3`` and oxygen in
    ``g_O2/m3``, growth on 1.5 kg of substrate per kg of biomass takes 500 g of
    oxygen per kg, as ``check_conservation`` agrees. It used to be solved on the
    contents as written, giving -0.5, 1000 times too little."""
    model = aquakin.load_model_from_file(
        write_yaml(
            tmp_path,
            """
model: {name: auto_on_two_scales}
species:
  - {name: S, units: kg_COD/m3, composition: {COD: 1.0}}
  - {name: X, units: kg_COD/m3, composition: {COD: 1.0}}
  - {name: O, units: g_O2/m3, composition: {COD: -1.0}}
reactions:
  - name: growth
    rate: "mu * [S]"
    parameters: {mu: {value: 1.0, units: "1/d"}}
    stoichiometry: {S: -1.5, X: 1.0, O: auto}
    conserved_for: [COD]
""",
        )
    )
    oxygen = float(np.asarray(model.stoich_matrix)[0, model.species_index["O"]])
    assert oxygen == pytest.approx(-500.0, rel=1e-12)
    assert model.check_conservation() == []


def test_a_borrowed_table_is_read_in_the_borrowing_models_units(tmp_path, asm1):
    """A model with ``asm1``'s species and no ``composition:`` borrows asm1's
    table, and reads each content in its own parameters' units: with its
    biomass in ``kg_COD/m3`` and ``i_XB`` / ``i_XP`` in ``g_N/kg_COD`` it
    holds the shipped model's 77.1 g N/m3 at the same state. The borrowed
    table used to read ``i_XB`` = 86 as g N per g COD (56 121 g N/m3)."""
    import re
    from importlib.resources import files

    from aquakin.utils.composition import composition_base

    text = (files("aquakin.models") / "asm1.yaml").read_text(encoding="utf-8")
    text = re.sub(r", (composition: \{[^}]*\}|excluded_from_lab_cod: true|nitrogen_form: \w+)", "", text)
    text = re.sub(r"^  name: asm1\s*$", "  name: asm1_flat_kg", text, count=1, flags=re.M)
    for sp in ("SI", "SS", "XI", "XS", "XB_H", "XB_A", "XP"):
        text = re.sub(
            rf'(name: {sp},.*?)units: "g_COD/m3",(\s+)default_concentration: ([0-9.]+)',
            lambda m: f'{m[1]}units: "kg_COD/m3",{m[2]}default_concentration: {float(m[3]) / 1000}',
            text,
        )
    text = re.sub(r"^  KS: .*$", '  KS: {value: 0.02, units: "kg_COD/m3", bounds: [0.001, 0.2]}', text, flags=re.M)
    for name, value in (("i_XB", 86.0), ("i_XP", 60.0)):
        text = re.sub(
            rf"^  {name}: .*$",
            f'  {name}: {{value: {value}, units: "g_N/kg_COD", bounds: [1.0, 200.0], transform: positive_log}}',
            text,
            flags=re.M,
        )
    model = aquakin.load_model_from_file(write_yaml(tmp_path, text))
    assert model.declared_composition is None and composition_base(model) == "asm1"
    expected = float(canonical_content(asm1, "N") @ np.asarray(asm1.default_concentrations()))
    total = float(canonical_content(model, "N") @ _shipped_state_in(model, asm1))
    assert total == pytest.approx(expected, rel=1e-12)


def test_an_auto_coefficient_reads_a_non_concentration_species_as_written(tmp_path):
    """A species whose unit is not a concentration (a dimensionless tracer)
    is read at scale 1 when an ``auto`` coefficient is solved, and leaves the
    other species' scales as they are: oxygen still takes 500 g per kg of
    biomass grown."""
    model = aquakin.load_model_from_file(
        write_yaml(
            tmp_path,
            """
model: {name: auto_with_a_tracer}
species:
  - {name: S, units: kg_COD/m3, composition: {COD: 1.0}}
  - {name: X, units: kg_COD/m3, composition: {COD: 1.0}}
  - {name: O, units: g_O2/m3, composition: {COD: -1.0}}
  - {name: TR, units: "-", composition: {}}
reactions:
  - name: growth
    rate: "mu * [S]"
    parameters: {mu: {value: 1.0, units: "1/d"}}
    stoichiometry: {S: -1.5, X: 1.0, O: auto, TR: 1.0}
    conserved_for: [COD]
""",
        )
    )
    oxygen = float(np.asarray(model.stoich_matrix)[0, model.species_index["O"]])
    assert oxygen == pytest.approx(-500.0, rel=1e-12)


def test_conversion_factor_from_an_inferred_dimension():
    """``conversion_factor_from`` converts a parsed dimension as
    ``conversion_factor`` converts its unit string: ``g_N/kg_COD`` to grams
    per gram is 1e-3; an unreadable target gives ``None``; a target of another
    quantity is refused naming both."""
    from aquakin.utils.unit_convert import conversion_factor_from
    from aquakin.utils.unit_parse import parse_units

    dimension = parse_units("g_N/kg_COD")
    assert conversion_factor_from(dimension, "g/g") == pytest.approx(1e-3, rel=1e-12)
    assert conversion_factor_from(dimension, "widgets") is None
    with pytest.raises(ValueError, match=r"cannot convert .* they measure different quantities"):
        conversion_factor_from(dimension, "1/d")


# --- a content read as written is reported on load (#1725) ---------------------

_CONTENT_UNITS_MODEL = """
model: {{name: content_units}}
parameters:
  i_N: {{value: {value}, units: "{unit}"}}
species:
  - {{name: X, units: kg_COD/m3, composition: {{COD: 1.0, N: "{content}"}}}}
  - {{name: NH, units: g_N/m3, composition: {{N: 1.0}}}}
reactions:
  - name: decay
    rate: "b * [X]"
    parameters: {{b: {{value: 0.1, units: "1/d"}}}}
    stoichiometry: {{X: -1, NH: 86.0}}
"""


@pytest.mark.parametrize(
    ("unit", "content", "found"),
    [
        ("", "i_N", r"whose unit cannot be derived \(a parameter in it declares no readable unit\)"),
        ("kmol_N/kg_COD", "i_N", r"whose unit is N\.kmol/COD\.kg"),
        ("1/d", "14 * i_N", r"whose unit is 1/d"),
        ("mmol_N/g_COD", "14 * i_N + i_N", r"whose unit is N\.mmol/COD\.g"),
    ],
    ids=["unit cannot be derived", "not the expected ratio", "a number times neither", "a sum, not a product"],
)
def test_a_content_read_as_written_warns_on_load(tmp_path, unit, content, found):
    """A content whose unit cannot be derived (its parameter declares none),
    or is not the ratio a content has (an amount of nitrogen per mass of COD,
    with no molar mass; nor a number times a content per mole), is read as
    written, and loading warns, naming the species, the content, the unit
    found and the unit expected (issue #1725, owner's decision). Each used to
    load silently."""
    text = _CONTENT_UNITS_MODEL.format(value=0.086, unit=unit, content=content)
    with pytest.warns(
        aquakin.ModelFileWarning,
        match=rf"species 'X' \(in 'kg_COD/m3'\) gives its N content as '{re.escape(content)}', {found}, "
        r"where g/g is expected; it is read as written",
    ):
        aquakin.load_model_from_file(write_yaml(tmp_path, text))


def test_a_molar_mass_times_a_content_per_mole_does_not_warn(tmp_path):
    """``14 * i_N`` with ``i_N`` in ``kmol_N/kg_COD`` (the molar-mass form ADM1
    writes its nitrogen and carbon in) is grams of nitrogen per gram of COD, so
    loading gives no composition warning."""
    import warnings

    text = _CONTENT_UNITS_MODEL.format(value=0.006, unit="kmol_N/kg_COD", content="14 * i_N")
    with warnings.catch_warnings():
        warnings.simplefilter("error", aquakin.ModelFileWarning)
        aquakin.load_model_from_file(write_yaml(tmp_path, text))


@pytest.mark.parametrize(
    ("unit", "value", "content", "warns"),
    [
        ("kmol_N/kg_COD", 0.006, "14 * i_N", False),
        ("mol_N/g_COD", 0.006, "14 * i_N", False),
        ("mmol_N/g_COD", 6.0, "0.014 * i_N", True),  # right as written, but the 0.014's unit is unknown
        ("mmol_N/g_COD", 6.0, "14 * i_N / 1000", True),
        ("mol_N/kg_COD", 6.0, "0.014 * i_N", True),
    ],
)
def test_a_molar_mass_number_is_read_as_written_and_named_unless_per_mol_per_gram(
    tmp_path, unit, value, content, warns
):
    """A number times a content per mole is read as written: here 0.084 g N per
    g COD, 84 per kg of the biomass's concentration. Its number states no
    unit, so only a content in exactly mol/g (kmol/kg) says it is a molar mass
    in g/mol; in mmol/g or mol/kg the number may be in g/mol (1000 times too
    large) or g/mmol (right), and loading warns that it cannot tell, naming a
    parameter in g/mol as the way out (#2061)."""
    import warnings

    text = _CONTENT_UNITS_MODEL.format(value=value, unit=unit, content=content)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = aquakin.load_model_from_file(write_yaml(tmp_path, text))
    found = [str(w.message) for w in caught if issubclass(w.category, aquakin.ModelFileWarning)]
    if warns:
        (message,) = found
        assert f"gives its N content as '{content}', a number times a content in" in message
        assert "where a molar mass in g/mol times a content in mol/g is expected" in message
        assert "state the content in mol/g, or the molar mass as a parameter in g/mol" in message
        assert "a molar mass as a parameter in g/mol (M * i) included" in message
    else:
        assert found == []
    assert canonical_content(model, "N")[model.species_index["X"]] == pytest.approx(84.0, rel=1e-12)


@pytest.mark.parametrize("content", ["i_N / 14", "14 * i_N / 1000", "1 / 14 * i_N", "14 * (i_N / 1000)"])
def test_a_content_in_mol_per_gram_divided_by_a_number_warns(tmp_path, content):
    """A molar mass multiplies a content in mol/g. Divided by it, or by 1000
    after it, the value read as written is wrong: 0.006 mol N per g COD is
    0.084 g N, not 0.0004 or 0.00008."""
    text = _CONTENT_UNITS_MODEL.format(value=0.006, unit="mol_N/g_COD", content=content)
    with pytest.warns(aquakin.ModelFileWarning, match=r"whose unit is N\.mol/COD\.g, where g/g is expected"):
        model = aquakin.load_model_from_file(write_yaml(tmp_path, text))
    assert canonical_content(model, "N")[model.species_index["X"]] < 0.6  # read as written: right is 84


@pytest.mark.parametrize(
    ("content", "read", "warns"),
    [
        ("14 * i_N", 84.0, False),
        ("14 * i_N / Y", 84.0, False),  # a yield, say: a parameter's value is not judged
        ("14000 * i_N / 1000", 84.0, False),
        ("i_N / 14", 0.006 / 14e-3, True),
        ("1 / 14 * i_N", 0.006 / 14e-3, True),
        ("14 * i_N / 1000", 0.084, True),
        ("14 * (i_N / 1000)", 0.084, True),
        ("0.001 * 14 * i_N", 0.084, True),
        ("14 * 0.001 * i_N", 0.084, True),
        ("i_N * 14 * 0.001", 0.084, True),
        ("0.014 * i_N", 0.084, True),
        ("i_N / (1000 / 14)", 0.084, True),
        ("0.05 * 14 * i_N", 4.2, True),  # right, but a fraction hides the molar mass
    ],
)
def test_numbers_below_any_molar_mass_warn_with_a_content_in_mol_per_gram(
    tmp_path, content, read, warns
):
    """0.006 mol N per g COD is 0.084 g N, 84 per kg of the biomass, with a molar
    mass of 14 g/mol. Every content is read as written; numbers that come to less
    than 1 g/mol, below hydrogen, cannot be a molar mass, however they are
    spelled, and the warning says what they come to (#2145)."""
    import warnings

    text = _CONTENT_UNITS_MODEL.format(value=0.006, unit="mol_N/g_COD", content=content).replace(
        "parameters:\n", 'parameters:\n  Y: {value: 1.0, units: "-"}\n'
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = aquakin.load_model_from_file(write_yaml(tmp_path, text))
    found = [str(w.message) for w in caught if issubclass(w.category, aquakin.ModelFileWarning)]
    assert len(found) == warns
    if warns:
        assert "whose unit is N.mol/COD.g, where g/g is expected" in found[0]
        assert f"numbers come to {read / 6:.3g}, less than any molar mass" in found[0]
    assert canonical_content(model, "N")[model.species_index["X"]] == pytest.approx(read, rel=1e-12)


@pytest.mark.parametrize("content", ["14 * i_N / 0", "i_N * Y"])
def test_a_content_per_mole_with_no_usable_number_warns(content):
    """A division by zero, and a content with no molar mass at all."""
    from aquakin.core.declared_composition import content_unit_issue

    units = {"i_N": "mol_N/g_COD", "Y": "-"}
    assert "where g/g is expected" in content_unit_issue(content, "kg_COD/m3", units)


def test_a_molar_mass_given_as_a_parameter_in_grams_per_mole_converts(tmp_path):
    """The way out the warning names: ``M * i_N`` with ``M`` in g/mol and
    ``i_N`` in mmol/g is converted by its declared units, with no warning, to
    the same 0.084 g N per g COD."""
    import warnings

    text = _CONTENT_UNITS_MODEL.format(value=6.0, unit="mmol_N/g_COD", content="M * i_N").replace(
        "parameters:\n", 'parameters:\n  M: {value: 14.0, units: "g_N/mol_N"}\n'
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", aquakin.ModelFileWarning)
        model = aquakin.load_model_from_file(write_yaml(tmp_path, text))
    assert canonical_content(model, "N")[model.species_index["X"]] == pytest.approx(84.0, rel=1e-12)


def test_declaring_the_parameters_unit_as_the_warning_advises_converts_the_content(tmp_path):
    """Following the warning's advice, declaring ``i_N``'s unit (``g_N/g_COD``),
    silences it and converts the content: the biomass holds 0.086 g N per g COD,
    86 g N per kg of its declared concentration."""
    import warnings

    text = _CONTENT_UNITS_MODEL.format(value=0.086, unit="g_N/g_COD", content="i_N")
    with warnings.catch_warnings():
        warnings.simplefilter("error", aquakin.ModelFileWarning)
        model = aquakin.load_model_from_file(write_yaml(tmp_path, text))
    assert canonical_content(model, "N")[model.species_index["X"]] == pytest.approx(
        86.0, rel=1e-12
    )


def test_no_shipped_or_example_model_warns_of_a_content_unit(restored_model_cache):
    """Every shipped model, and every project and example model file, loads
    with no composition-unit warning: each content written with parameters
    converts, or is the molar-mass form (ADM1's 34)."""
    import warnings

    from aquakin.schema.loader import clear_model_cache
    from tests.helpers import load_model_file, model_files

    clear_model_cache()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for path in model_files():
            load_model_file(path)
    assert [str(w.message) for w in caught if "content as" in str(w.message)] == []
