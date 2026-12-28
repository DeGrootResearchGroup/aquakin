"""Conversion factors between units (``aquakin.utils.unit_convert``).

Each factor is written out from the definition of the units (60 s to the
minute, 1e5 Pa to the bar), not from the module's table.
"""

import pytest

from aquakin.utils.unit_convert import (
    check_time_unit,
    cod_per_unit,
    concentration_scale,
    conversion_factor,
    conversion_factor_from,
    names_element_mass,
    states_currency,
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
