"""The unit spellings a user may write, and that each is read as what it says."""

import itertools
import re

import pytest

import aquakin
from aquakin.core.units import prettify_units
from aquakin.integrate._solution import species_in_unit
from aquakin.integrate.calibration.loss import _observation_unit_factors
from aquakin.plant import CSTRUnit, Plant, read_influent_csv
from aquakin.utils.result_files import read_trajectory
from aquakin.utils.unit_convert import conversion_factor
from aquakin.utils.unit_parse import parse_units, refusal_hint
from tests.conftest import FIXTURES


@pytest.mark.parametrize("spelled, symbol, factor", [
    *((word, "s", 1.0) for word in ("sec", "secs", "second", "seconds")),
    *((word, "min", 1.0) for word in ("mins", "minute", "minutes")),
    *((word, "h", 1.0) for word in ("hr", "hrs", "hour", "hours")),
    *((word, "d", 1.0) for word in ("day", "days")),
    ("day-1", "1/d", 1.0),
    ("hr^-1", "1/h", 1.0),
    ("day^0.5", "d^0.5", 1.0),
    ("m2/day", "m2/d", 1.0),
    ("m³/hour", "m3/h", 1.0),
    ("MLD", "m3/d", 1000.0),
    ("mg/l", "g/m3", 1.0),
    ("ml", "L", 1e-3),
    ("ul", "L", 1e-6),
    ("ng/L", "g/m3", 1e-6),
    ("nmol/L", "mol/m3", 1e-6),
    ("nM", "umol/L", 1e-3),
    ("kPa", "bar", 0.01),
    # Read letter by letter, these were a metre times a bar, a molarity times a
    # pascal, an hour times a pascal, a day or an hour times a litre.
    ("mbar", "Pa", 100.0),
    ("m3/d/mbar", "m3/d/bar", 1000.0),
    ("MPa", "bar", 10.0),
    ("hPa", "mbar", 1.0),
    ("mg/dL", "g/m3", 10.0),
    ("hL/d", "m3/d", 0.1),
    ("%", "-", 0.01),
    ("7 %", "-", 0.07),
    ("7%", "-", 0.07),
    ("1/%", "-", 100.0),
    ("kJ", "J", 1000.0),
    ("mJ/cm2", "J/m2", 10.0),
    ("mW/cm2", "W/m2", 10.0),
    ("mW s", "mJ", 1.0),
    ("kWh", "MJ", 3.6),
    ("MWh/d", "kWh/h", 1000.0 / 24.0),
    ("MW", "kW", 1000.0),
    ("Wh", "J", 3600.0),
])
def test_a_spelling_is_read_as_what_it_says(spelled, symbol, factor):
    assert conversion_factor(spelled, symbol) == factor


@pytest.mark.parametrize("text", [
    "mol%", "wt%", "%COD", "dl", "hl", "Ml", "mgl", "sl", "kgday", "hoursd", "dJ", "kPas",
    "mg NH4/L", "MGD", "ppm", "NTU", "fortnight",
])
def test_a_spelling_is_not_looked_for_inside_another_word(text):
    """``dl`` is a decilitre and ``mol%`` a mole percent: neither is a day times
    a litre or a hundredth of a mole, so they stay unknown."""
    assert parse_units(text) is None


@pytest.mark.parametrize("text", ["Mg", "Mg/d", "MgCOD/m3", "Mg_TSS/d", "Mg-1", "mS", "mS/cm", "mS_COD"])
def test_a_unit_one_capital_from_another_is_refused(text):
    """``Mg`` was read as grams times a molarity, ``mS`` as metres of sulfur."""
    assert parse_units(text) is None
    assert refusal_hint(text).startswith(f" '{text[:2]}' is not read, being so close to")


def test_the_refusals_leave_their_neighbours_alone():
    assert conversion_factor("mg", "kg") == 1e-6
    assert conversion_factor("ms", "s") == 1e-3
    assert conversion_factor("1000 kg/d", "kg/d") == 1000.0
    for text in ("mg/L", "ms", "S_Mg", "ppm"):
        assert refusal_hint(text) == ""


def test_every_reader_of_a_unit_says_what_to_write_instead(asm1, tmp_path):
    hint = re.escape("write '1000 kg' for a megagram (a tonne).")
    with pytest.raises(ValueError, match=hint):
        asm1.influent({"SS": 60.0}, Q=1.0, units={"SS": "Mg_COD/m3"})
    with pytest.raises(ValueError, match=hint):
        species_in_unit(asm1, "SS", 1.0, "Mg/m3")
    with pytest.raises(ValueError, match=hint):
        _observation_unit_factors([("SS", "g_COD/m3")], {"SS": "Mg/m3"}, "observation_units")
    table = tmp_path / "data.csv"
    table.write_text("t,SS [Mg/m3]\n0,1\n1,2\n")
    with pytest.raises(ValueError, match=hint):
        read_trajectory(table, units={"SS": "g_COD/m3"})
    feed = tmp_path / "feed.csv"
    order = ["t", "Q", *asm1.species]
    heads = ["time", "flow", *(f"{s} [Mg/m3]" if s == "SS" else s for s in asm1.species)]
    feed.write_text("\n".join(",".join(map(str, r)) for r in (heads, [0.0] * 15, [1.0] * 15)))
    with pytest.raises(ValueError, match=hint):
        read_influent_csv(feed, asm1, column_order=order)


def test_a_power_is_not_an_energy():
    with pytest.raises(ValueError, match="measure different quantities"):
        conversion_factor("kW", "kJ")


@pytest.mark.parametrize("a, b", itertools.permutations(
    ["g/m3", "kg/m3", "mg/L", "ug/L", "mg/m3", "ug/m3", "g/ML", "ng/L"], 2))
def test_a_conversion_and_its_reverse_are_the_nearest_floats(a, b):
    """A factor is rounded once: ``mg/m3`` to ``ug/m3`` is 1000, not
    1000.0000000000001."""
    exponents = {"g/m3": 0, "kg/m3": 3, "mg/L": 0, "ug/L": -3, "mg/m3": -3, "ug/m3": -6,
                 "g/ML": -3, "ng/L": -6}
    assert conversion_factor(a, b) == float(f"1e{exponents[a] - exponents[b]}")


def test_a_rate_constant_per_day_spelled_out_sets_the_clock(tmp_path):
    """While ``1/day`` could not be read, the model had no time unit and an
    hourly plant ran its rates per hour."""
    text = (FIXTURES / "simple_model.yaml").read_text()
    assert '"s-1"' in text
    path = tmp_path / "per_day.yaml"
    path.write_text(text.replace('"s-1"', '"1/day"'))
    assert aquakin.load_model_from_file(path).time_unit == "d"


def test_a_spelled_out_exponent_is_shown_like_a_symbol_s():
    assert prettify_units("day-1") == "day⁻¹"


@pytest.mark.parametrize("spelled, symbol", [
    ("day", "d"), ("days", "d"), ("hr", "h"), ("hrs", "h"), ("hour", "h"), ("hours", "h"),
    ("minute", "min"), (" minutes ", "min"), ("sec", "s"), ("seconds", "s"),
])
def test_a_clock_is_written_by_its_symbol(spelled, symbol):
    with pytest.raises(ValueError, match=f"got {spelled!r}. Write {symbol!r}."):
        Plant("p", time_unit=spelled)


@pytest.mark.parametrize("per_day, per_hour", [("1/day", "1/h"), ("1/d", "1/hr")])
def test_two_clocks_in_one_model_are_reported_however_they_are_spelled(tmp_path, per_day, per_hour):
    """The spelled-out rate could not be read, so the model took the other one's
    clock: S, decaying per day, ran 24 times off and no check said so."""
    path = tmp_path / "mixed.yaml"
    path.write_text(f"""model: {{name: mixed, version: "1.0", description: x}}
species:
  - {{name: S, units: g/m3, default_concentration: 1.0, description: x}}
  - {{name: X, units: g/m3, default_concentration: 1.0, description: x}}
reactions:
  - {{name: r1, description: x, rate: "ks * [S]", stoichiometry: {{S: -1}},
     parameters: {{ks: {{value: 0.5, units: "{per_day}"}}}}}}
  - {{name: r2, description: x, rate: "kx * [X]", stoichiometry: {{X: -1}},
     parameters: {{kx: {{value: 0.1, units: "{per_hour}"}}}}}}
""")
    model = aquakin.load_model_from_file(path)
    assert model.time_unit is None
    (finding,) = model.check_units()
    assert finding.location == "time unit" and "r1 -> 1/d, r2 -> 1/h" in finding.detail
    plant = Plant("p", time_unit="d")
    plant.add_unit(CSTRUnit("tank", model, volume=100.0, input_port_names=["in"]))
    plant.add_influent("feed", model.influent({"S": 1.0}, Q=1.0), to="tank.in")
    assert any("r1 -> 1/d, r2 -> 1/h" in issue.detail for issue in plant.check().unit_issues)
