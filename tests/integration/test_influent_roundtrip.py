"""A saved influent reads back as the kind it was written from (#1423, step 10).

A constant pattern (an :class:`InfluentExpression` of plain numbers) is written
as its own settings, with its clock and units. It used to read back as a sampled
:class:`InfluentSeries`, which a second save wrote on the plant's clock and in
the model's units, so the file changed and its studies went stale. The reader
now builds a record only from settings in the form the record writer writes
(:func:`aquakin.plant.influent.written_as_record`) and a pattern from the rest.
"""

from pathlib import Path

import numpy as np
import pytest
import yaml

from aquakin.core.time_expr import is_time_expression
from aquakin.plant import InfluentSeries, Plant
from aquakin.plant.influent import InfluentExpression, written_as_record
from aquakin.plant.spec import spec_fingerprint

PROJECTS = Path(__file__).parents[2] / "aquakin" / "projects"
LAB = {"total_cod": 420.0, "tkn": 40.0, "ammonia": 28.0, "alkalinity": 330.0}


def _spec(feed: dict | None = None, time_unit: str = "h") -> dict:
    """A mixer on an asm1 plant on ``time_unit``, fed by ``feed`` when given."""
    units = {"mix": {"kind": "mixer", "model": "asm1"}}
    connections = []
    if feed is not None:
        units["u"] = {"kind": "influent", "model": "asm1", **feed}
        connections = ["u.out -> mix.in1"]
    return {
        "format": 2,
        "name": "feed",
        "models": {"asm1": {"source": "shipped"}},
        "options": {"time_unit": time_unit},
        "units": units,
        "connections": connections,
    }


def _saved_twice(feed) -> tuple[dict, dict, Plant]:
    """``feed`` added to the plant and saved, then that spec read and saved
    again; the plant read from the first save is returned with both."""
    plant = Plant.from_spec(_spec())
    plant.add_influent("u", feed, to="mix.in1")
    first = plant.to_spec()
    back = Plant.from_spec(first)
    return first, back.to_spec(), back


def test_a_constant_pattern_on_its_own_clock_saves_unchanged(asm1):
    """The audit's case: 770 m3/d written per day on an hourly plant. Both saves
    hold Q = 770 on 'd', the fingerprints agree, and the plant read back feeds
    770/24 m3/h."""
    feed = InfluentExpression(asm1, Q=770.0, composition={"SS": 69.5}, time_unit="d")
    first, second, back = _saved_twice(feed)
    assert first["units"]["u"]["Q"] == 770.0
    assert first["units"]["u"]["time_unit"] == "d"
    assert second == first
    assert spec_fingerprint(second) == spec_fingerprint(first)
    read = back._influents_added["u"]
    assert isinstance(read, InfluentExpression)
    assert float(back.influents["u"].at(0.0).Q) == pytest.approx(770.0 / 24.0, rel=1e-14)


def test_a_constant_pattern_keeps_its_units_and_a_species_at_zero(asm1):
    """Declared units and a species written at zero are a pattern's, never a
    record's: they survive the second save, and the flow is still converted
    (5 L/s is 432 m3/d on the model's days)."""
    feed = InfluentExpression(
        asm1, Q=5.0, composition={"SS": 0.0, "SNH": 20.0}, units={"Q": "L/s"}
    )
    first, second, back = _saved_twice(feed)
    entry = first["units"]["u"]
    assert entry["units"] == {"Q": "L/s"}
    assert entry["composition"] == {"SS": 0.0, "SNH": 20.0}
    assert second == first
    flow = float(back.influents["u"].at(0.0).Q)  # m3/h on the hourly plant
    assert flow == pytest.approx(5.0e-3 * 3600.0, rel=1e-12)


def test_a_constant_record_still_reads_as_the_same_record(asm1):
    """A constant record is written in record form and reads back as an
    InfluentSeries holding the same samples, bit for bit."""
    feed = InfluentSeries.constant(asm1, Q=18000.0, T=288.15, SS=69.5, SNH=31.6)
    first, second, back = _saved_twice(feed)
    assert written_as_record(first["units"]["u"])
    assert second == first
    read = back.influents["u"]
    assert isinstance(read, InfluentSeries)
    for x, y in ((feed.Q / 24.0, read.Q), (feed.C, read.C), (feed.T, read.T)):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def test_a_tabulated_series_still_reads_as_a_series(asm1, tmp_path):
    """A varying record is written as a table and read back as the
    InfluentSeries it was, sample for sample."""
    t = np.array([0.0, 1.0, 2.0])
    C = np.zeros((3, len(asm1.species)))
    C[:, asm1.species_index["SS"]] = [60.0, 70.0, 80.0]
    feed = InfluentSeries(t=t, Q=np.array([10.0, 20.0, 15.0]), C=C, model=asm1)
    plant = Plant.from_spec(_spec(time_unit="d"))
    plant.add_influent("u", feed, to="mix.in1")
    plant.to_spec(tmp_path / "flowsheet.yaml")
    back = Plant.from_spec(tmp_path / "flowsheet.yaml")
    read = back._influents_added["u"]
    assert isinstance(read, InfluentSeries)
    np.testing.assert_array_equal(np.asarray(read.Q), [10.0, 20.0, 15.0])
    np.testing.assert_array_equal(np.asarray(read.C), C)


def test_a_lab_feed_is_judged_by_its_settings_not_its_states(asm1):
    """The states characterized from lab measurements hold species at zero
    (SO, SNO), which settings could not hold as a record; the feed's own
    settings are a record's, so it reads as an InfluentSeries, as before."""
    plant = Plant.from_spec(_spec({"Q": 2000.0, "lab": LAB}))
    read = plant._influents_added["u"]
    assert isinstance(read, InfluentSeries)
    assert float(read.C[0, asm1.species_index["SO"]]) == 0.0
    assert float(read.C[0, asm1.species_index["SNH"]]) == 28.0


@pytest.mark.parametrize(
    ("settings", "record"),
    [
        ({"Q": 10.0, "composition": {"SS": 1.0}}, True),
        ({"Q": 10.0, "T": 288.15, "composition": {}, "time_unit": None, "units": None}, True),
        ({"Q": "10 + t", "composition": {"SS": 1.0}}, False),
        ({"Q": 10.0, "composition": {"SS": "1 + t"}}, False),
        ({"Q": 10.0, "T": "288 + t"}, False),
        ({"Q": 10.0, "time_unit": "d"}, False),
        ({"Q": 10.0, "units": {"Q": "L/s"}}, False),
        ({"Q": "Q0", "constants": {"Q0": 10.0}}, False),
        ({"Q": 10.0, "composition": {"SS": 0.0}}, False),
    ],
)
def test_which_settings_are_a_records(settings, record):
    """Only plain numbers with no clock, units, constants or zero species are a
    record's settings."""
    assert written_as_record(settings) is record


def _read_before(entry: dict) -> type:
    """The class the reader built before #1423: a pattern when any value is an
    expression or the entry sets constants, else the sampled series."""
    values = (entry.get("Q"), entry.get("T"), *(entry.get("composition") or {}).values())
    patterned = entry.get("constants") or any(is_time_expression(v) for v in values)
    return InfluentExpression if patterned else InfluentSeries


@pytest.mark.parametrize("project", ["bsm1", "bsm2"])
def test_a_shipped_flowsheet_reads_and_saves_its_influent_as_before(project):
    """Each shipped project's influent reads as the class it always did, and a
    save writes its entry back unchanged (the settings the file predates
    unset), so the influent cannot turn its studies stale."""
    path = PROJECTS / project / "flowsheet.yaml"
    entries = {
        name: entry
        for name, entry in yaml.safe_load(path.read_text(encoding="utf-8"))["units"].items()
        if entry["kind"] == "influent"
    }
    assert entries
    plant = Plant.from_spec(path)
    written = plant.to_spec()["units"]
    for name, entry in entries.items():
        assert type(plant._influents_added[name]) is _read_before(entry)
        # A setting a file holds as null is unset, as one to_spec leaves out is.
        assert {key: written[name].get(key) for key in entry} == entry
        assert not any(v for key, v in written[name].items() if key not in entry)


# Every influent entry a test fixture spells out, as the test files hold them:
# the catalogue's buildable case and the literal ones of the spec, clock and
# editor tests (a table entry needs its file and is read as before regardless).
_FIXTURE_ENTRIES = [
    {"model": "asm1", "Q": 18000.0, "composition": {"SS": 69.5}},
    {"model": "asm1", "Q": 2000.0, "composition": {"SS": 69.5}, "T": 288.15},
    {"model": "asm1", "Q": "2400 + 24*t", "time_unit": "d"},
    {
        "model": "asm1",
        "Q": "Q0*(1 + A*sin(2*pi*t))",
        "composition": {"SNH": 30.0},
        "constants": {"Q0": 18446.0, "A": 0.2},
    },
]


@pytest.mark.parametrize("entry", _FIXTURE_ENTRIES)
def test_a_fixture_influent_reads_as_before(asm1, entry):
    """A fixture's influent reads as the class it did before, and a sampled one
    holds the samples built from its numbers directly, bit for bit."""
    plant = Plant.from_spec(_spec(entry, time_unit="d"))
    read = plant._influents_added["u"]
    assert type(read) is _read_before(entry)
    if isinstance(read, InfluentSeries):
        direct = InfluentSeries.constant(
            asm1, Q=entry["Q"], T=entry.get("T"), **entry["composition"]
        )
        for x, y in ((direct.Q, read.Q), (direct.C, read.C), (direct.T, read.T)):
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
