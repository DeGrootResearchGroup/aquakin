"""The rate-unit audit says what it could not check, and checks scales (#1448).

``check_units()`` skips a sub-expression whose units it cannot determine, so
``units_coverage`` reports what it skipped. Its comparisons are scale-aware
(``mg/L`` is ``g/m3``, ``kg/m3`` is not), the species of one reaction must imply
one scale, and a computed exponent needs a dimensionless base and exponent.
"""

import dataclasses

import pytest

import aquakin
from aquakin.core.nodes import ASTNode, MultiplyNode, RateFunction, SpeciesNode
from aquakin.core.parser import parse_rate_expression
from aquakin.schema.loader import shipped_model_names
from aquakin.utils.units import (
    DIMENSIONLESS,
    _Ctx,
    _infer,
    check_rate_units,
    parse_units,
    units_coverage,
)
from tests.helpers import write_yaml


def _check(expr, species, params, conditions=None):
    """The findings for ``expr`` as reaction ``R``, each argument ``{name: unit}``."""
    return check_rate_units(
        parse_rate_expression(expr),
        "R",
        {name: parse_units(u) for name, u in species.items()},
        {f"R.{name}": parse_units(u) for name, u in params.items()},
        {name: parse_units(u) for name, u in (conditions or {}).items()},
    )


# ----- one scale-aware comparison ---------------------------------------------


@pytest.mark.parametrize(
    "expr", ["k * ([A] + [B])", "k * max([A], [B])", "k * monod([A], K) * [A]"]
)
def test_the_same_quantity_spelled_on_another_scale_is_not_a_mismatch(expr):
    """``mg/L`` is ``g/m3``: comparing the spellings, as the audit did, flagged it."""
    found = _check(expr, {"A": "g/m3", "B": "mg/L"}, {"k": "1/d", "K": "mg/L"})
    assert found == []


@pytest.mark.parametrize(
    ("expr", "location"),
    [
        ("k * ([A] + [B])", "'+' operands"),
        ("k * ([A] - [B])", "'-' operands"),
        ("k * min([A], [B])", "'min' operands"),
        ("k * monod([A], K) * [A]", "Monod term"),
    ],
)
def test_a_scale_mismatch_says_it_is_one_with_the_factor(expr, location):
    found = _check(expr, {"A": "g/m3", "B": "kg/m3"}, {"k": "1/d", "K": "kg/m3"})
    assert [w.location for w in found] == [location]
    assert "the same quantity on scales a factor of 1000 apart" in found[0].detail


def test_a_currency_mismatch_is_still_one():
    found = _check("k * ([A] + [B])", {"A": "g_COD/m3", "B": "g_N/m3"}, {"k": "1/d"})
    assert [w.location for w in found] == ["'+' operands"]
    assert "scale" not in found[0].detail


def test_a_monod_ratio_compares_its_ratio_with_its_constant():
    """``monod_ratio(A, B, K)`` saturates in ``A / B``, so ``K`` is a ratio too."""
    species = {"A": "g_COD/m3", "B": "g_COD/m3"}
    assert _check("k * monod_ratio([A], [B], K) * [A]", species, {"k": "1/d", "K": "-"}) == []
    found = _check("k * monod_ratio([A], [B], K) * [A]", species, {"k": "1/d", "K": "g/m3"})
    assert [w.location for w in found] == ["Monod-ratio term"]
    assert "differ in units: - vs g/m^3" in found[0].detail


# ----- a computed exponent ----------------------------------------------------


def test_a_temperature_correction_s_power_is_dimensionless_so_the_rate_is_checked():
    """``theta ** (T - T_ref)`` is dimensionless, so a rate that uses it is
    checked to its root: here the dropped ``[A]`` factor is found. Before, the
    power's units were unknown and the whole rate was skipped."""
    units = ({"A": "g/m3"}, {"k": "1/d", "theta": "-"}, {"T": "K"})
    assert _check("k * [A] * theta ** ({T} - 293.15)", *units) == []
    found = _check("k * theta ** ({T} - 293.15)", *units)
    assert [w.location for w in found] == ["rate root"]


def test_a_computed_exponent_must_be_dimensionless():
    units = ({"A": "g/m3"}, {"k": "1/d", "K": "g/m3"})
    assert _check("k * [A] * 2 ** ([A] / K)", *units) == []
    found = _check("k * [A] * 2 ** [A]", *units)
    assert [w.location for w in found] == ["'**' exponent"]
    assert "found g/m^3" in found[0].detail


def test_a_computed_exponent_needs_a_dimensionless_base():
    """``[A] ** n`` has units that depend on ``n``'s value: refused, and the
    rate is not checked further (its units are not determined)."""
    found = _check("k * [A] ** n", {"A": "g/m3"}, {"k": "1/d", "n": "-"})
    assert [w.location for w in found] == ["'**' base"]
    # A base of unknown units leaves the power unknown, and the rate unchecked.
    ctx = _Ctx("R", {"A": parse_units("g/m3")}, {"R.b": None, "R.n": DIMENSIONLESS}, {}, [])
    assert _infer(parse_rate_expression("b ** n"), ctx) is None
    assert ctx.unknown == ["parameter 'b'"] and ctx.warnings == []


# ----- the stoichiometry's scale ----------------------------------------------

_YIELD_MODEL = """\
model: {{name: scales}}
species:
  - {{name: S, units: g/m3, default_concentration: 10.0}}
  - {{name: X, units: kg/m3, default_concentration: 1.0}}
parameters:
  f: {{value: 1000.0, units: "{f_units}"}}
reactions:
  - name: growth
    rate: "k * [X]"
    parameters:
      k: {{value: 1.0, units: 1/d}}
    stoichiometry: {{S: {s_coef}, X: 1}}
"""


@pytest.fixture(scope="module")
def yield_models(tmp_path_factory):
    """The model with a numeric yield, a converting yield and a dimensionless
    one, by name."""
    variants = {
        "numeric": ("-1.5", "g/kg"),
        "converting": ('"-1.5 * f"', "g/kg"),
        "dimensionless": ('"-1.5 * f"', "-"),
    }
    out = {}
    for name, (s_coef, f_units) in variants.items():
        text = _YIELD_MODEL.format(s_coef=s_coef, f_units=f_units)
        path = write_yaml(tmp_path_factory.mktemp(name), text)
        out[name] = aquakin.load_model_from_file(path)
    return out


def test_a_numeric_yield_between_two_scales_of_one_quantity_is_found(yield_models):
    """The reproduction in #1448: ``S`` in g/m3 consumed at 1.5 per unit of
    ``X`` in kg/m3 is consumed 1000 times too slowly, and nothing said so."""
    found = yield_models["numeric"].check_units()
    assert [(w.reaction, w.location) for w in found] == [("growth", "stoichiometry scale")]
    assert "'S' in g/m^3, 'X' in kg/m^3" in found[0].detail
    assert yield_models["numeric"].check_units(check_stoichiometry=False) == []


def test_a_coefficient_that_declares_the_conversion_is_consistent(yield_models):
    """``1.5 * f`` with ``f`` in g/kg is 1500 g of S per kg of X: consistent.
    The same parameter declared dimensionless converts nothing."""
    assert yield_models["converting"].check_units() == []
    found = yield_models["dimensionless"].check_units()
    assert [w.location for w in found] == ["stoichiometry scale"]


def test_a_coefficient_without_an_expression_is_left_out_of_the_scale_check(yield_models):
    """A hand-built model may hold a plain callable as a coefficient: its units
    are unknown, so ``S`` is not compared and the finding goes."""
    net = yield_models["dimensionless"]
    opaque = [(i, j, lambda params, fn=fn: fn(params)) for i, j, fn in net.stoich_dynamic]
    assert dataclasses.replace(net, stoich_dynamic=opaque).check_units() == []


# ----- what the audit could not check -----------------------------------------

_BLANK_MODEL = """\
model: {name: blanks}
species:
  - {name: A, units: g/m3, default_concentration: 1.0}
  - {name: B, units: "", default_concentration: 1.0}
conditions:
  - {name: T, default: 293.15, units: K}
  - {name: I, default: 1.0}
reactions:
  - name: known
    rate: "k * [A]"
    parameters:
      k: {value: 1.0, units: 1/d}
    stoichiometry: {A: -1}
  - name: blank_species
    rate: "k2 * [B] * [A] / (K + [A])"
    parameters:
      k2: {value: 1.0, units: 1/d}
      K: {value: 1.0, units: g/m3}
    stoichiometry: {A: -1}
  - name: blank_parameter_and_condition
    rate: "q * {I} * [A]"
    parameters:
      q: {value: 1.0}
    stoichiometry: {A: -1}
"""


@pytest.fixture(scope="module")
def blanks_model(tmp_path_factory):
    path = write_yaml(tmp_path_factory.mktemp("blanks"), _BLANK_MODEL)
    return aquakin.load_model_from_file(path)


def test_coverage_names_what_kept_each_reaction_from_being_checked(blanks_model):
    net = blanks_model
    assert net.check_units() == []  # the skipped reactions find nothing ...
    coverage = units_coverage(net)  # ... and coverage says why
    assert coverage.checked == ("known",)
    assert coverage.unchecked == {
        "blank_species": ("species 'B'",),
        "blank_parameter_and_condition": ("parameter 'q'", "condition 'I'"),
    }
    assert not coverage.complete
    assert str(coverage).splitlines() == [
        "1 of 3 reactions checked in full",
        "  blank_species: species 'B'",
        "  blank_parameter_and_condition: parameter 'q', condition 'I'",
    ]


@dataclasses.dataclass(frozen=True)
class _Opaque(RateFunction):
    """A rate function without a dimension rule."""

    X: ASTNode
    KIND = "test_units_opaque"
    FUNCTION_NAME = "units_opaque"

    @staticmethod
    def op(o):
        return o[0]


@dataclasses.dataclass(frozen=True)
class _Undetermined(_Opaque):
    """A rate function whose dimension rule gives no answer."""

    KIND = "test_units_undetermined"
    FUNCTION_NAME = "units_undetermined"

    @staticmethod
    def DIMENSION(arg_dims):
        return None


@pytest.mark.parametrize(
    ("node", "reason"),
    [
        (_Opaque, "rate function _Opaque (it declares no DIMENSION)"),
        (_Undetermined, "rate function _Undetermined (its DIMENSION gave none)"),
    ],
)
def test_coverage_names_a_rate_function_without_a_dimension(node, reason):
    """Built directly (not registered, so no global state changes)."""
    ctx = _Ctx("R", {"X": parse_units("g/m3")}, {}, {}, [])
    assert _infer(MultiplyNode(node(SpeciesNode("X")), SpeciesNode("X")), ctx) is None
    assert ctx.unknown == [reason]


def test_coverage_of_a_fully_declared_model_is_complete():
    coverage = aquakin.units_coverage(aquakin.load_model("asm1"))
    assert coverage.complete and len(coverage.checked) == 8


# The reactions of each shipped model the audit checks in full. Coverage may
# only rise: raise an entry when a model's units are completed. What stops the
# rest: the precipitation models' derived rate conditions declare no unit,
# wats_sewer's T is in degC (not a unit the parser reads), uv_h2o2's fluence
# unit is the model's own, and asm2d_chemp's precipitation conditions as above.
RECORDED_FLOOR_COVERAGE = {
    "adm1": 25,
    "asm1": 8,
    "asm1_ammonia_limitation": 8,
    "asm2d": 21,
    "asm2d_chemp": 19,
    "asm2d_tud": 22,
    "asm3": 12,
    "asm3_2step": 19,
    "asm3_2step_anammox": 22,
    "asm3_2step_comammox": 22,
    "asm3_2step_n2o": 23,
    "asm3_2step_n2o_nhx": 23,
    "asm3_biop": 23,
    "asmn_n2o": 20,
    "ozone_bromate": 12,
    "precipitation_metal_phosphate": 0,
    "precipitation_metal_phosphate_bounded": 0,
    "precipitation_metal_phosphate_equilibrium": 0,
    "precipitation_struvite_calcite": 0,
    "uv_h2o2": 9,
    "wats_sewer": 0,
}


def test_every_shipped_model_has_a_coverage_record():
    assert sorted(RECORDED_FLOOR_COVERAGE) == shipped_model_names()


@pytest.mark.parametrize("name", sorted(RECORDED_FLOOR_COVERAGE))
def test_a_shipped_model_s_unit_coverage_does_not_fall(name):
    checked = len(units_coverage(aquakin.load_model(name)).checked)
    assert checked >= RECORDED_FLOOR_COVERAGE[name], f"{name}: fewer reactions checked in full"
    assert checked == RECORDED_FLOOR_COVERAGE[name], (
        f"{name}: {checked} reactions checked in full; raise its RECORDED_FLOOR_COVERAGE entry"
    )


def test_an_expression_of_an_undeclared_parameter_has_no_dimension():
    from aquakin.utils.units import expression_dimension

    assert str(expression_dimension("2 * k", {"k": "1/d"})) == "1/d"
    assert expression_dimension("2 * k", {"other": "1/d"}) is None
