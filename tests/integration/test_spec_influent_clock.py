"""A flowsheet spec's influents are on the plant's clock, written and read alike.

ASM1 runs on days; these plants run on hours, so a value read on the wrong
clock is off by a factor of 24 and cannot pass.
"""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
import yaml

import aquakin
from aquakin.plant import CSTRUnit, InfluentExpression, Plant
from aquakin.plant.influent import InfluentSeries, read_influent_table, write_influent_table
from aquakin.plant.spec import SpecError

TIMES_H = (0.0, 6.0, 12.0, 30.0)
PROJECTS = Path(__file__).resolve().parents[2] / "examples" / "projects"


@pytest.fixture(scope="module")
def asm1():
    return aquakin.load_model("asm1")


def _hourly(model, feed):
    plant = Plant("hourly", time_unit="h")
    plant.add_unit(
        CSTRUnit(
            name="tank",
            model=model,
            volume=1000.0,
            input_port_names=["in"],
            conditions={"T": 293.15},
        )
    )
    plant.add_influent("feed", feed, to="tank.in")
    return plant


def _feed_at(plant, t):
    s = plant.influents["feed"].at(t)
    return float(s.Q), np.asarray(s.C)


def _spec(units, time_unit="h"):
    return {
        "format": 2,
        "name": "x",
        "options": {"time_unit": time_unit},
        "models": {"asm1": {"source": "shipped"}},
        "units": {
            **units,
            "tank": {
                "kind": "cstr",
                "model": "asm1",
                "volume": 1000.0,
                "input_port_names": ["in"],
                "conditions": {"T": 293.15},
            },
        },
        "connections": ["feed.out -> tank.in"],
    }


def _feeds(model, folder: Path):
    """Each kind of feed, built per day as the model is, with what its flow is in
    m³/h at 0 h and 12 h, worked out by hand."""
    C = np.zeros((2, model.n_species))
    C[:, model.species_index["SS"]] = [60.0, 80.0]
    C[:, model.species_index["SNH"]] = [30.0, 20.0]
    table = InfluentSeries(t=jnp.array([0.0, 1.0]), Q=jnp.array([2400.0, 4800.0]), C=C, model=model)
    write_influent_table(table, folder / "feed.csv")
    return {
        "constant": (InfluentSeries.constant(model, Q=2400.0, SS=69.5, SNH=31.6), (100.0, 100.0)),
        # 2400 m³/d rising to 4800 over one day: 150 m³/h at half a day.
        "table": (read_influent_table(folder / "feed.csv", model), (100.0, 150.0)),
        # t is in days: at 12 h the flow is 2400 + 24*0.5 m³/d.
        "expression": (
            InfluentExpression(
                model, Q="2400 + 24*t", composition={"SS": "60 + 40*t", "SNH": 31.6}
            ),
            (100.0, 2412.0 / 24),
        ),
        "declared units": (
            InfluentExpression(
                model, Q="100 + 2*t", units={"Q": "m3/h", "SNH": "mg/L"}, composition={"SNH": 31.6}
            ),
            (100.0, 101.0),
        ),
    }


@pytest.mark.parametrize("kind", ["constant", "table", "expression", "declared units"])
def test_an_influent_survives_a_round_trip_on_an_hourly_plant(asm1, tmp_path, kind):
    """``to_spec`` -> ``from_spec`` keeps Q (checked against hand-worked values
    in m³/h) and the composition at several times."""
    feed, expected_q = _feeds(asm1, tmp_path)[kind]
    before = _hourly(asm1, feed)
    for t, q in zip((0.0, 12.0), expected_q, strict=True):
        assert _feed_at(before, t)[0] == pytest.approx(q, rel=1e-12)
    before.to_spec(tmp_path / "flowsheet.yaml")
    after = Plant.from_spec(tmp_path / "flowsheet.yaml")
    for t in TIMES_H:
        q0, c0 = _feed_at(before, t)
        q1, c1 = _feed_at(after, t)
        assert q1 == pytest.approx(q0, rel=1e-12), t
        np.testing.assert_allclose(c1, c0, rtol=1e-12, atol=0)
    assert np.any(_feed_at(after, 0.0)[1] != 0.0)  # the composition was compared, not zeros


def test_a_table_feed_keeps_its_file_and_says_its_clock(asm1, tmp_path):
    """The spec points at the table it was read from, and records that the table
    is per day rather than writing a converted copy."""
    feed, _ = _feeds(asm1, tmp_path)["table"]
    spec = _hourly(asm1, feed).to_spec(tmp_path / "flowsheet.yaml")
    entry = spec["units"]["feed"]
    assert entry["series"] == "feed.csv" and entry["time_unit"] == "d"
    assert not (tmp_path / "data").exists()


def test_a_pattern_keeps_its_units_and_clock_in_the_spec(asm1, tmp_path):
    feed, _ = _feeds(asm1, tmp_path)["declared units"]
    entry = _hourly(asm1, feed).to_spec()["units"]["feed"]
    assert entry["units"] == {"Q": "m3/h", "SNH": "mg/L"} and entry["time_unit"] == "d"
    feed, _ = _feeds(asm1, tmp_path)["constant"]
    entry = _hourly(asm1, feed).to_spec()["units"]["feed"]
    # A constant is written as the plant sees it, on the plant's clock.
    assert entry["Q"] == 100.0 and entry["time_unit"] is None and entry["units"] is None


def test_a_hand_written_hourly_spec_is_read_on_the_plants_clock(asm1):
    """``Q: "100 + t"`` on ``time_unit: h`` is 100 m³/h at 0 h and 124 at 24 h;
    a constant ``Q: 100`` is 100 m³/h."""
    pattern = Plant.from_spec(
        _spec({"feed": {"kind": "influent", "model": "asm1", "Q": "100 + t"}})
    )
    assert _feed_at(pattern, 0.0)[0] == pytest.approx(100.0, rel=1e-12)
    assert _feed_at(pattern, 24.0)[0] == pytest.approx(124.0, rel=1e-12)
    constant = Plant.from_spec(
        _spec(
            {"feed": {"kind": "influent", "model": "asm1", "Q": 100.0, "composition": {"SS": 69.5}}}
        )
    )
    q, c = _feed_at(constant, 5.0)
    assert q == 100.0 and c[asm1.species_index["SS"]] == 69.5


def test_a_feed_on_its_own_clock_is_converted_to_the_plants(asm1, tmp_path):
    """``time_unit: d`` puts a table and a pattern per day on an hourly plant."""
    _feeds(asm1, tmp_path)  # writes feed.csv
    table = Plant.from_spec(
        _spec(
            {"feed": {"kind": "influent", "model": "asm1", "series": "feed.csv", "time_unit": "d"}}
        ),
        base_dir=tmp_path,
    )
    assert _feed_at(table, 12.0)[0] == pytest.approx(150.0, rel=1e-12)
    pattern = Plant.from_spec(
        _spec({"feed": {"kind": "influent", "model": "asm1", "Q": "2400 + 24*t", "time_unit": "d"}})
    )
    assert _feed_at(pattern, 24.0)[0] == pytest.approx(2424.0 / 24, rel=1e-12)


def test_a_day_clock_spec_reads_exactly_as_before(asm1):
    """On a plant whose clock is the model's, a constant feed is the series built
    from the numbers directly, bit for bit, with no units declared."""
    spec = yaml.safe_load((PROJECTS / "bsm1" / "flowsheet.yaml").read_text())
    entry = spec["units"]["influent"]
    plant = Plant.from_spec(PROJECTS / "bsm1" / "flowsheet.yaml")
    direct = InfluentSeries.constant(asm1, Q=entry["Q"], **entry["composition"])
    got = plant.influents["influent"]
    assert got.units is None
    np.testing.assert_array_equal(np.asarray(got.Q), np.asarray(direct.Q))
    np.testing.assert_array_equal(np.asarray(got.C), np.asarray(direct.C))


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"Q": 1.0, "time_unit": "hours"}, "an influent's time_unit must be a unit of time"),
        ({"series": "feed.csv", "units": {"Q": "m3/h"}}, "set none of them, nor units"),
        ({"Q": 1.0, "units": {"Q": 3}}, r"'units.Q' must be a unit \(text\)"),
    ],
)
def test_an_influent_clock_or_unit_that_cannot_be_read_is_refused(
    asm1, tmp_path, settings, message
):
    _feeds(asm1, tmp_path)
    spec = _spec({"feed": {"kind": "influent", "model": "asm1", **settings}})
    with pytest.raises(SpecError, match=message):
        Plant.from_spec(spec, base_dir=tmp_path)
