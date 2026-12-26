"""Re-saving a flowsheet spec leaves it, and its fingerprint, as it was (#1423, step 16).

A saved study records its plant's fingerprint, so a save that rewrites a
setting the plant does not depend on turns every study of that plant stale.
Two such rewrites are pinned here: an aeration's ``stripped`` at its default
(re-saving the shipped BSM1 flowsheet added ``stripped: []``), and an influent
``time_unit`` equal to the plant's clock (a save dropped it).
"""

import shutil
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant import CSTRUnit, Plant, characterize_influent, read_influent_table
from aquakin.plant.catalog import aeration_field_unset
from aquakin.plant.influent import InfluentExpression
from aquakin.plant.spec import spec_fingerprint
from aquakin.utils.yaml_text import load_yaml

PROJECTS = Path(__file__).parents[2] / "aquakin" / "projects"


def _without_version(spec: dict) -> dict:
    """A spec apart from the aquakin version, which every save records anew."""
    return {k: v for k, v in spec.items() if k != "aquakin"}


@pytest.mark.parametrize("project", ["bsm1", "bsm2"])
def test_a_shipped_flowsheet_resaves_as_it_is(project, tmp_path):
    """Saving a shipped project over itself writes the same file, apart from
    the version line, with the same fingerprint."""
    shutil.copytree(PROJECTS / project, tmp_path / project)
    path = tmp_path / project / "flowsheet.yaml"
    before_text = path.read_text(encoding="utf-8")
    before = spec_fingerprint(path)
    Plant.from_spec(path).to_spec(path)
    after_text = path.read_text(encoding="utf-8")
    assert _without_version(load_yaml(after_text)) == _without_version(load_yaml(before_text))
    drop_version = [line for line in before_text.splitlines() if not line.startswith("aquakin:")]
    assert [l for l in after_text.splitlines() if not l.startswith("aquakin:")] == drop_version
    assert spec_fingerprint(path) == before


def _tank_spec(aeration: dict) -> dict:
    return {
        "format": 2,
        "name": "tank",
        "models": {"asm1": {"source": "shipped"}},
        "options": {"time_unit": "d"},
        "units": {
            "tank": {
                "kind": "cstr",
                "model": "asm1",
                "volume": 1000.0,
                "conditions": {"T": 288.15},
                "aeration": {"kla": 120.0, **aeration},
            }
        },
        "connections": [],
    }


@pytest.mark.parametrize(
    "unset", [{"stripped": []}, {"kla_signal": None}, {"air": None}, {"stripped": {}}]
)
def test_an_aeration_field_spelled_out_empty_is_the_plant_without_it(unset):
    """A ``written_when_set`` aeration field written empty fingerprints as the
    entry without it, and a save leaves it out: it saves as the entry without
    it does, and the second save is the first."""
    bare, spelled = _tank_spec({}), _tank_spec(unset)
    assert spec_fingerprint(spelled) == spec_fingerprint(bare)
    written = Plant.from_spec(spelled).to_spec()
    assert set(unset).isdisjoint(written["units"]["tank"]["aeration"])
    assert written == Plant.from_spec(bare).to_spec()
    assert Plant.from_spec(written).to_spec() == written


def test_a_set_stripped_gas_is_written_and_fingerprinted():
    """A stripped gas the tank does use is written and moves the fingerprint."""
    stripped = _tank_spec({"stripped": {"SNO": 1.0}})
    written = Plant.from_spec(stripped).to_spec()
    assert written["units"]["tank"]["aeration"]["stripped"]
    assert spec_fingerprint(stripped) != spec_fingerprint(_tank_spec({}))


@pytest.mark.parametrize(
    ("name", "value", "unset"),
    [
        ("stripped", [], True),
        ("stripped", None, True),
        ("stripped", [{"species": "SNO", "ratio": 1.0}], False),
        ("kla_signal", None, True),
        ("kla_signal", "kla_tank", False),
        ("air", {}, True),
        ("kla", 0.0, False),  # a field written whatever its value
        ("do_setpoint", None, False),
    ],
)
def test_which_aeration_fields_are_left_out(name, value, unset):
    assert aeration_field_unset(name, value) is unset


def _feed_spec(feed: dict, base_dir=None) -> dict:
    return {
        "format": 2,
        "name": "feed",
        "models": {"asm1": {"source": "shipped"}},
        "options": {"time_unit": "d"},
        "units": {
            "u": {"kind": "influent", "model": "asm1", **feed},
            "mix": {"kind": "mixer", "model": "asm1"},
        },
        "connections": ["u.out -> mix.in1"],
    }


@pytest.mark.parametrize(
    "feed",
    [
        {"Q": 770.0, "composition": {"SS": 69.5}, "time_unit": "d"},
        {"Q": "770 + 10*t", "time_unit": "d"},
        {"Q": 770.0, "time_unit": "min", "units": {"t": "h"}},
    ],
)
def test_an_influent_time_unit_the_file_declared_survives_a_save(feed):
    """The entry's own ``time_unit`` is written back even when it is the
    plant's clock, or one ``units["t"]`` overrides, so the save is the file."""
    spec = _feed_spec(feed)
    written = Plant.from_spec(spec).to_spec()
    assert written["units"]["u"]["time_unit"] == feed["time_unit"]
    assert spec_fingerprint(written) == spec_fingerprint(spec)
    assert Plant.from_spec(written).to_spec() == written


def test_an_influent_without_a_time_unit_is_saved_without_one():
    """A feed whose entry declares no clock, or one built in Python on the
    plant's clock, is written without a time_unit, as before."""
    spec = _feed_spec({"Q": 770.0, "composition": {"SS": 69.5}})
    assert Plant.from_spec(spec).to_spec()["units"]["u"]["time_unit"] is None


def test_a_table_influent_keeps_its_declared_plant_clock(asm1, tmp_path):
    """A table entry's ``time_unit: d`` on a day plant survives a save too."""
    import numpy as np

    from aquakin.plant import InfluentSeries, write_influent_table

    C = np.zeros((2, len(asm1.species)))
    C[:, asm1.species_index["SS"]] = 60.0
    table = InfluentSeries(t=np.array([0.0, 1.0]), Q=np.array([10.0, 20.0]), C=C, model=asm1)
    write_influent_table(table, tmp_path / "feed.csv")
    (tmp_path / "flowsheet.yaml").write_text("{}", encoding="utf-8")
    spec = _feed_spec({"series": "feed.csv", "time_unit": "d"})
    plant = Plant.from_spec(spec, base_dir=tmp_path)
    plant.to_spec(tmp_path / "flowsheet.yaml")
    saved = load_yaml((tmp_path / "flowsheet.yaml").read_text(encoding="utf-8"))
    assert saved["units"]["u"]["time_unit"] == "d"
    assert saved["units"]["u"]["series"] == "feed.csv"


_LAB = {"total_cod": 420.0, "tkn": 34.4, "ammonia": 24.0}


def _fed_tank(model, feed):
    plant = Plant("tank", time_unit="d")
    plant.add_unit(CSTRUnit("tank", model, volume=500.0, input_port_names=["in"],
                            conditions={"T": 293.15}))
    plant.add_influent("feed", feed, to="tank.in")
    return plant


def _recorded_feed(kind, model, folder):
    """An influent that records what it was made from: a table, or lab numbers."""
    if kind == "table":
        (folder / "feed.csv").write_text("t,Q,SS,SNH\n0,1000,60,30\n1,1200,70,32\n")
        return read_influent_table(folder / "feed.csv", model)
    if kind == "lab":
        return characterize_influent(model, flow=1000.0, **_LAB)
    spec = _feed_spec({"Q": "1000 + 100*sin(2*pi*t)", "lab": dict(_LAB)})
    return Plant.from_spec(spec).influents["u"]


def _edit(feed, sno):
    if isinstance(feed, InfluentExpression):
        feed.composition = {**feed.composition, "SNO": sno}
        return
    feed.C = feed.C.at[:, feed.model.species_index["SNO"]].set(sno)


@pytest.mark.parametrize("kind", ["table", "lab", "lab pattern"])
def test_an_influent_edited_after_it_was_read_is_saved_as_edited(kind, asm1, tmp_path):
    """The spec held the table or the measurements the influent came from, so it
    read back without the edit (SNO 0 where the plant had 5)."""
    feed = _recorded_feed(kind, asm1, tmp_path)
    _edit(feed, 5.0)
    plant = _fed_tank(asm1, feed)
    plant.to_spec(tmp_path / "flowsheet.yaml")
    saved = load_yaml((tmp_path / "flowsheet.yaml").read_text(encoding="utf-8"))["units"]["feed"]
    assert not saved.get("lab")
    back = Plant.from_spec(tmp_path / "flowsheet.yaml")
    for t in (0.0, 0.3, 1.0):
        had, has = plant.influents["feed"].at(t), back.influents["feed"].at(t)
        assert float(has.C[asm1.species_index["SNO"]]) == 5.0
        np.testing.assert_allclose(has.C, had.C, rtol=1e-14)
        assert float(has.Q) == pytest.approx(float(had.Q), rel=1e-14)


def test_the_flow_and_temperature_a_table_was_given_after_it_was_read_are_saved(asm1, tmp_path):
    feed = _recorded_feed("table", asm1, tmp_path)
    feed.T = jnp.asarray([285.0, 286.0])  # the table has none
    _fed_tank(asm1, feed).to_spec(tmp_path / "warm" / "flowsheet.yaml")
    back = Plant.from_spec(tmp_path / "warm" / "flowsheet.yaml").influents["feed"]
    np.testing.assert_array_equal(back.T, [285.0, 286.0])
    np.testing.assert_array_equal(back.Q, [1000.0, 1200.0])
    feed.Q = 2.0 * feed.Q
    _fed_tank(asm1, feed).to_spec(tmp_path / "flowsheet.yaml")
    back = Plant.from_spec(tmp_path / "flowsheet.yaml")
    np.testing.assert_array_equal(back.influents["feed"].Q, [2000.0, 2400.0])


@pytest.mark.parametrize("kind", ["table", "lab", "lab pattern"])
def test_an_influent_not_edited_is_saved_as_its_source(kind, asm1, tmp_path):
    """The other side: an influent left alone, or set back to the same values,
    keeps its table or its measurements; and measurements with another flow
    stay measurements, since the flow is not one of them."""
    feed = _recorded_feed(kind, asm1, tmp_path)
    _edit(feed, 0.0)
    if kind == "lab":
        feed.Q = 2.0 * feed.Q
    entry = _fed_tank(asm1, feed).to_spec()["units"]["feed"]
    if kind == "table":
        assert entry["series"] == str((tmp_path / "feed.csv").resolve())
    else:
        assert entry["lab"] == _LAB
    if kind == "lab":
        assert entry["Q"] == 2000.0


def test_measurements_whose_flow_was_made_to_vary_are_saved_as_a_series(asm1, tmp_path):
    """Measurements describe a constant feed: given a varying flow they were
    written beside the series, which the reader refuses."""
    feed = _recorded_feed("lab", asm1, tmp_path)
    feed.Q = feed.Q * jnp.asarray([1.0, 2.0])
    plant = _fed_tank(asm1, feed)
    plant.to_spec(tmp_path / "flowsheet.yaml")
    back = Plant.from_spec(tmp_path / "flowsheet.yaml").influents["feed"]
    np.testing.assert_array_equal(back.Q, feed.Q)
    np.testing.assert_array_equal(back.C, feed.C)
