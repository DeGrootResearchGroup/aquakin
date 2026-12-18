"""``aquakin.utils.units`` keeps exporting every name it has exported.

The module was split by concern: ``Dimension`` and the unit-string parser are in
``utils/unit_parse.py``, the scale-aware comparison and conversion in
``utils/unit_convert.py``, and the dimensional audit of rate expressions stays
in ``utils/units.py``, which re-exports what moved: the package, the plant
layer and the tests import from it, some of them private names (``_lex``,
``_ProductParser``). The list below is every name defined in the module before
the split, with the parser's symbol list made public as ``UNIT_SYMBOLS``
(``core/units.py`` reads it), and the coverage report ``units_coverage`` /
``UnitsCoverage`` added since (#1448).
"""

import importlib

import pytest

EXPORTED = [
    "CELSIUS_SPELLINGS",
    "DIMENSIONLESS",
    "Dimension",
    "TIME_TOKENS",
    "UnitWarning",
    "UnitsCoverage",
    "_CURRENCY_TOKENS",
    "_Ctx",
    "_DeclaresDimension",
    "_LENGTH_TOKEN",
    "_MASS_TOKENS",
    "_MICRO_SPELLINGS",
    "_NUMBER_RE",
    "_PREFIXED_BASES",
    "_PREFIXED_SYMBOLS",
    "_PREFIXES",
    "_ParseError",
    "_ProductParser",
    "_SUPERSCRIPT_TO_ASCII",
    "_TO_BASE",
    "UNIT_SYMBOLS",
    "_WORD_RE",
    "_additive_terms",
    "_comparable",
    "_drop_currency",
    "_has_currency",
    "_infer",
    "_is_literal_half_saturation",
    "_lex",
    "_match_longest",
    "_normalise_molarity",
    "_param_dim",
    "_parse_product",
    "_read_exponent",
    "_root_issue",
    "_same_quantity",
    "_stoichiometry_issue",
    "_tokenize_word",
    "_unit_stoichiometry_species",
    "check_model_units",
    "check_rate_units",
    "check_time_unit",
    "conversion_factor",
    "parse_units",
    "to_base_units",
    "unit_base",
    "units_coverage",
    "units_match",
]


def _units_module():
    return importlib.import_module("aquakin.utils.units")


@pytest.mark.parametrize("name", EXPORTED)
def test_name_still_importable(name):
    """Each name is an attribute of the module, as ``from ... import`` needs."""
    assert hasattr(_units_module(), name), f"aquakin.utils.units lost {name!r}"


def test_all_lists_exactly_the_exported_names():
    """``__all__`` is the re-export list; it names exactly the pinned set, so a
    name dropped from it (and with it the import that kept it alive) fails."""
    assert sorted(_units_module().__all__) == sorted(EXPORTED)
