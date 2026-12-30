"""Conversion factors between units (``aquakin.utils.unit_convert``).

Each factor is written out from the definition of the units (60 s to the
minute, 1e5 Pa to the bar), not from the module's table.
"""

from fractions import Fraction

import pytest

from aquakin.utils.unit_convert import (
    _scaled_row,
    check_time_unit,
    cod_per_unit,
    concentration_scale,
    conversion_factor,
    conversion_factor_from,
    names_element_mass,
    per_cubic_metre,
    states_currency,
    to_base_units,
    units_match,
)
from aquakin.utils.unit_parse import parse_units


@pytest.mark.parametrize(
    ("source", "target", "factor"),
    [
        ("m3/min", "m3/d", 1440.0),
        ("m3/s", "m3/d", 86400.0),
        ("1/h", "1/d", 24.0),
        ("1/d", "1/min", 1.0 / 1440.0),
        ("L/s", "m3/d", 86.4),
        ("bar", "Pa", 1.0e5),
        ("bar*m3/kmol", "Pa*m3/mol", 100.0),
        ("kgCOD/m3", "g_COD/m3", 1000.0),
        ("mg/L", "g/m3", 1.0),
        ("kmol/m3", "mol/L", 1.0),
        # Two symbols of one base (litres and metres) add their powers.
        ("L/m2", "m", 1.0e-3),
        ("L/m2/h", "m/d", 0.024),
        # A power of a scaled unit is the power of its factor.
        ("dm2", "m2", 1.0e-2),
        ("m6/kg2", "L2/g2", 1.0),
    ],
)
def test_a_factor_is_the_ratio_of_the_two_units(source, target, factor):
    assert conversion_factor(source, target) == pytest.approx(factor, rel=1e-12)
    assert conversion_factor(target, source) == pytest.approx(1.0 / factor, rel=1e-12)
    assert conversion_factor_from(parse_units(source), target) == pytest.approx(factor, rel=1e-12)


def test_a_conversion_from_a_parsed_dimension_is_refused_or_unknown_as_from_a_string():
    kilograms = parse_units("kg/m3")
    assert conversion_factor_from(kilograms, "") is None
    with pytest.raises(ValueError, match="they measure different"):
        conversion_factor_from(kilograms, "mol/m3")


@pytest.mark.parametrize(
    ("unit", "cod"),
    [
        ("kg_COD/m3", 1.0), ("g_COD/m3", 1.0),
        ("g_TSS/m3", 0.0), ("g_N/m3", 0.0), ("mol/m3", 0.0),
        ("g_COD/m2", 0.0),  # COD on an area is not a concentration of it
        ("furlongs", None), ("", None), (None, None),
    ],
)
def test_the_cod_a_unit_states(unit, cod):
    assert cod_per_unit(unit) == cod


@pytest.mark.parametrize(
    ("unit", "is_one"),
    [
        ("g_N/m3", True), ("kg_P/m3", True), ("mg_S/L", True),
        ("g/m3", False), ("g_COD/m3", False), ("g_SS/m3", False), ("mol/m3", False),
        ("g_N/g_COD", False), ("g_N/m2", False), ("furlongs", False),
    ],
)
def test_a_unit_that_is_the_mass_of_one_element(unit, is_one):
    """A state in such a unit is a content of other solids, so counting it as a
    solid, or a solid as it, changes every TSS."""
    assert names_element_mass(unit) is is_one


def test_a_unit_states_a_currency_only_when_it_names_it():
    assert states_currency("kg_TSS/m3", "TSS")
    assert not states_currency("kg_TSS/m3", "COD")
    assert not states_currency("g/m3", "TSS")
    assert not states_currency("furlongs", "TSS")
    assert states_currency("g_N/g_COD", "COD") and states_currency("g_N/g_COD", "N")


def test_a_concentration_is_scaled_to_grams_or_moles():
    assert concentration_scale("kg_COD/m3") == ("g/m3", pytest.approx(1000.0, rel=1e-12))
    assert concentration_scale("mol/L") == ("mol/m3", pytest.approx(1000.0, rel=1e-12))
    assert concentration_scale("") is None
    with pytest.raises(ValueError, match="neither a mass nor an amount of substance per volume"):
        concentration_scale("1/d")


def test_a_time_unit_is_checked():
    for unit in ("d", "h", "min", "s"):
        check_time_unit(unit)
    for unit in ("m", "fortnights", ""):
        with pytest.raises(ValueError, match="clock must be a unit of time"):
            check_time_unit(unit, what="clock")


def test_units_match_to_a_relative_tolerance():
    """Units a thousandth apart are not one unit, however small or large, and in
    either order; within ``rtol`` they are."""
    for a, b in (("kg/m3", "g/m3"), ("1/s", "1/d"), ("Pa", "bar")):
        assert units_match(a, b) is False and units_match(b, a) is False
        assert units_match(a, b, rtol=1.0) is True and units_match(b, a, rtol=1.0) is True
    assert units_match("mg/L", "g_COD/m3") is True
    assert units_match("g/m3", "mol/m3") is False and units_match("", "g/m3") is None


def test_a_unit_in_base_symbols_carries_its_whole_factor():
    """Not only the ratio of two: one kg/m3 is 1000 g/m3."""
    assert to_base_units(parse_units("kg/m3")) == (parse_units("g/m3"), 1000.0)
    assert to_base_units(parse_units("g/m3")) == (parse_units("g/m3"), 1.0)


def test_a_prefixed_unit_composes_with_the_unit_it_scales():
    """A millimetre is 1/1000 of a base unit; a millilitre is 1/1000 of a litre,
    itself 1/1000 of a cubic metre."""
    milli = Fraction(1, 1000)
    assert _scaled_row("m", milli) == ("m", 1, milli)
    assert _scaled_row("L", milli) == ("m", 3, milli * milli)


def test_the_number_in_front_of_a_unit_multiplies_it():
    assert conversion_factor("10 g/m3", "g/m3") == 10.0
    assert conversion_factor("g/m3", "10 g/m3") == 0.1


def test_a_carbon_mass_is_the_mass_of_one_element():
    assert names_element_mass("g_C/m3")


def test_two_quantities_are_named_with_their_dimensions():
    with pytest.raises(ValueError) as error:
        conversion_factor("g/m3", "mol/m3")
    assert str(error.value) == (
        "cannot convert 'g/m3' to 'mol/m3': they measure different quantities (g/m^3 vs mol/m^3)."
    )


def test_equal_units_match_with_no_tolerance_at_all():
    assert units_match("kg/m3", "g/L", rtol=0.0) is True


@pytest.mark.parametrize(
    ("unit", "factor", "written"),
    [
        ("gCOD/L", 1000.0, "gCOD/m³"),
        ("kgN/m3", 1000.0, "gN/m³"),
        ("mg/L", 1.0, "g/m³"),  # it names nothing it counts
        ("mol/L", 1000.0, "mol/m³"),
        ("mg L-1", 1.0, "g/m³"),  # written with no slash
        ("gCOD L^-1", 1000.0, "gCOD/m³"),
        ("g_N L-1", 1000.0, "gN/m³"),
        ("L-1 g COD", 1000.0, "gCOD/m³"),
        ("mg SS L-1", 1.0, "gSS/m³"),
        ("10 gCOD/m3", 10.0, "gCOD/m³"),
        ("g COD N L-1", 1000.0, "gCODN/m³"),  # names two, and keeps both
        ("mg_COD/L", 1.0, "g_COD/m³"),  # with a slash, as it was written
        ("mg_COD/m³", 1.0, "mg_COD/m³"),  # per m³ already: left as it is
        ("1/d", 1.0, "1/d"),  # no mass or amount per volume
        ("?", 1.0, "?"),
    ],
)
def test_a_concentration_written_per_cubic_metre(unit, factor, written):
    assert per_cubic_metre(unit) == (factor, written)


@pytest.mark.parametrize(
    ("unit", "advice"), [("days", " Write 'd'."), ("fortnights", ""), ("m", "")]
)
def test_a_time_unit_that_is_refused_says_what_to_write_when_it_can(unit, advice):
    with pytest.raises(ValueError) as error:
        check_time_unit(unit)
    assert str(error.value) == (
        f"time_unit must be a unit of time such as 'd', 'h', 'min' or 's'; got {unit!r}.{advice}"
    )
