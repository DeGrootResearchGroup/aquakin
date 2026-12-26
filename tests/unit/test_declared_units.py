"""Every number a flowsheet's settings hold declares what it is in.

The declaration is in the setting's annotation (:mod:`aquakin.utils.quantity`); the
catalogue carries it to the editor. A setting without one is refused here.
"""

import re
from typing import Annotated

import pytest

from aquakin.plant.catalog import catalog, plant_options
from aquakin.utils import quantity
from aquakin.utils.quantity import InUnit, NoUnit, declared
from aquakin.utils.unit_parse import parse_units

NUMERIC = {
    "number", "scheduled_number", "integer", "number_map", "port_map",
    "scheduled_port_map", "aeration",
}  # fmt: skip
#: A mass "as CaCO3" is a basis, not a unit: only its own conversion reads it.
UNREADABLE = {"mg CaCO3/L"}


def _numbers(where, settings):
    """``(path, setting, the settings beside it)`` for every setting that holds
    numbers, those of a record or a tagged class included."""
    for s in settings:
        path = f"{where}.{s['name']}"
        if s["fields"]:
            groups = {"": s["fields"]} if isinstance(s["fields"], list) else s["fields"]
            for kind, fields in groups.items():
                yield from _numbers(f"{path}{kind and '.'}{kind}", fields)
        elif s["type"] in NUMERIC:
            yield path, s, settings


NUMBERS = {
    path: (s, beside)
    for kind in catalog()["kinds"]
    for path, s, beside in _numbers(kind["kind"], kind["settings"])
} | {f"plant.{s.name}": (s.to_json(), []) for s in plant_options() if s.type in NUMERIC}


def _texts(unit):
    """Every unit a declaration can give, as text."""
    if "keys" in unit:
        return [text for one in unit["keys"].values() for text in _texts(one)]
    if "units" in unit:
        return list(unit["units"].values())
    return [unit["unit"]] if "unit" in unit and not unit.get("temperature") else []


@pytest.mark.parametrize("path", NUMBERS)
def test_a_setting_declares_its_unit(path):
    setting, beside = NUMBERS[path]
    unit = setting["unit"]
    assert unit is not None, (
        f"{path} holds a number and declares no unit: annotate it with one of "
        "aquakin.utils.quantity (Volume, Flow, Annotated[float, InUnit('g/m3')], "
        "Annotated[float, NoUnit('fraction')], ...)"
    )
    species = {s["name"] for s in beside if s["type"] == "species"}
    if setting["type"] == "aeration":
        species = {"species"}
    for text in _texts(unit):
        for name in set(re.findall(r"\{(\w+)\}", text)) - {"clock"}:
            assert name in species, f"{path}: {{{name}}} is no species setting beside it"
        plain = re.sub(r"\{(\w+)\}", lambda m: "d" if m[1] == "clock" else "g/m3", text)
        assert parse_units(plain) is not None or plain in UNREADABLE, f"{path}: {text!r}"
    if "by" in unit:
        (law,) = [s for s in beside if s["name"] == unit["by"]]
        assert set(unit["units"]) <= set(law["choices"])
    if setting["type"] == "number_map" and "keys" in unit and setting["default"]:
        assert set(unit["keys"]) == set(setting["default"])


_IN_HELP = re.compile(r"\(((?:[^(),;:]|\([^()]*\)){1,20})|,\s*(m³/d)\b")
_READS = {"m^3": "m3", "m^2/day": "m2/d", "g O2/m³": "g/m3", "mJ/cm²/log": "mJ/cm2"}


def _help_unit(text):
    """The first unit the help gives in brackets, readable, or ``None``."""
    for match in _IN_HELP.finditer(text):
        found = (match[1] or match[2]).strip()
        found = _READS.get(found, found.replace("³", "3").replace("²", "2").replace("·", "*"))
        if re.fullmatch(r"[%\w/*()]+", found) and re.search(r"^(m\d?|1/|d|K|%|g|mW|mJ|bar)(\W|\d|$)", found):
            return found
    return None


@pytest.mark.parametrize(
    "path", [p for p, (s, _) in NUMBERS.items() if _help_unit(s["help"]) and "unit" in s["unit"]]
)
def test_the_help_and_the_declaration_name_one_unit(path):
    """The help is written by hand, per day where the setting is on the plant's clock."""
    text = NUMBERS[path][0]["unit"]["unit"].replace("{clock}", "d")
    if "{" in text:
        assert _help_unit(NUMBERS[path][0]["help"]) == "g/m3"  # the usual unit of a species
    else:
        assert parse_units(text) == parse_units(_help_unit(NUMBERS[path][0]["help"]))


# --- reading an annotation ------------------------------------------------------


def test_an_annotation_gives_its_types_and_its_unit():
    names = vars(quantity)
    assert declared("Flow | str | None", names) == ("float | str | None", InUnit("m3/{clock}"))
    assert declared("dict[str, Fraction]", names) == ("dict[str, float]", NoUnit("fraction"))
    written = "Annotated[float | None, InUnit('bar')]"
    assert declared(written, names) == ("float | None", InUnit("bar"))
    assert declared("Annotated[float, 'a note']", names) == ("float", None)
    assert declared("Literal['Volume'] | None", names) == ("Literal['Volume'] | None", None)


def test_an_annotation_declares_one_unit():
    with pytest.raises(ValueError, match="declares more than one unit"):
        declared("Volume | Flow", vars(quantity))


def test_a_number_without_a_unit_says_what_it_is():
    with pytest.raises(ValueError, match="'ratio of sorts' is not one of"):
        NoUnit("ratio of sorts")


def test_a_name_that_is_no_declaration_is_left_alone():
    assert declared("Volume", {"Volume": float}) == ("Volume", None)
    assert declared("Mine", {"Mine": Annotated[int, NoUnit("count")]}) == ("int", NoUnit("count"))
