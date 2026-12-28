"""The flowsheet document behind the canvas (no page, no worker)."""

import pytest
import yaml

from aquakin.plant import Plant
from aquakin_ui.document import Flowsheet, edge_id

from .conftest import PROJECTS


def test_a_spec_opened_and_saved_builds_the_same_plant(bsm1_flowsheet):
    original = Plant.from_spec(PROJECTS / "bsm1" / "flowsheet.yaml")
    saved = Plant.from_spec(bsm1_flowsheet.to_spec(), base_dir=PROJECTS / "bsm1")
    assert saved.to_spec() == original.to_spec()
    assert saved.labels["tank3"] == "Aerobic zone 1"


def test_a_spec_without_a_layout_is_laid_out_left_to_right(bsm1_flowsheet):
    line = ("influent", "inlet_mix", "tank1", "tank2", "tank5")
    xs = [bsm1_flowsheet.units[u].position["x"] for u in line]
    assert xs == sorted(xs) and len(set(xs)) == len(xs)
    # A long line wraps into a second band below the first.
    assert bsm1_flowsheet.units["clarifier"].position["y"] > bsm1_flowsheet.units["tank1"].position["y"]
    spots = {(u.position["x"], u.position["y"]) for u in bsm1_flowsheet.units.values()}
    assert len(spots) == len(bsm1_flowsheet.units)


def test_ports_follow_settings_and_dropped_connections_are_reported(bsm1_flowsheet):
    assert bsm1_flowsheet.ports("inlet_mix") == (["fresh", "internal_recycle", "ras"], ["out"])
    settings = {**bsm1_flowsheet.units["inlet_mix"].settings, "input_port_names": ["fresh", "ras"]}
    dropped = bsm1_flowsheet.apply("inlet_mix", settings, "Front mixer")
    assert dropped == ["tank5_split.internal_recycle -> inlet_mix.internal_recycle"]
    assert bsm1_flowsheet.units["inlet_mix"].label == "Front mixer"
    unfed, dangling = bsm1_flowsheet.port_status()
    assert unfed["inlet_mix"] == [] and "internal_recycle" in dangling["tank5_split"]


def test_a_sensor_reads_an_outlet_without_taking_it(bsm1_flowsheet):
    before = bsm1_flowsheet.port_status()[1]["clarifier"]
    assert "overflow" in before
    uid = bsm1_flowsheet.add("sensor", {"x": 0, "y": 400}, {"model": "asm1", "measured": "SNH"})
    assert bsm1_flowsheet.connect("clarifier", "overflow", uid, "measured") is None
    assert bsm1_flowsheet.port_status()[1]["clarifier"] == before


SENSOR = {"signal_name": "reading", "tau": 0.01, "model": "asm1", "measured": "SNH"}


def test_an_outlet_feeds_one_unit_and_any_number_of_readers(bsm1_flowsheet, tmp_path):
    """Readers wired after the unit that takes the stream and before one, each kept
    through a save and a reload, and accepted by aquakin; a second unit is refused
    whether or not the outlet is read."""
    doc = bsm1_flowsheet
    probe, final = (doc.add("sensor", {"x": 0, "y": y}, {**SENSOR, "signal_name": n}) for y, n in ((0, "a"), (9, "b")))
    pi = doc.add("pi_controller", {"x": 0, "y": 18}, {
        "model": "asm1", "measured_species": "SNH", "signal_name": "c", "setpoint": 2.0, "Kp": 1.0, "Ti": 0.1,
        "Tt": 0.1, "offset": 100.0, "out_min": 0.0, "out_max": 240.0, "input_port": "measured",
    })  # fmt: skip
    tank = doc.add("cstr", {"x": 0, "y": 400}, {
        "model": "asm1", "volume": 10.0, "input_port_names": ["in"], "conditions": {"T": 288.15},
    })  # fmt: skip
    other = doc.add("cstr", {"x": 0, "y": 500}, {"model": "asm1"})
    for reader in (probe, pi):  # tank1.out feeds tank2
        assert doc.connect("tank1", "out", reader, "measured") is None
    assert "already feeds a unit" in doc.connect("tank1", "out", tank, "in")
    assert doc.connect("clarifier", "overflow", final, "measured") is None
    assert doc.connect("clarifier", "overflow", tank, "in") is None  # the reader did not take it
    assert "already feeds a unit" in doc.connect("clarifier", "overflow", other, "in")
    doc.remove(units=[other])

    path = tmp_path / "flowsheet.yaml"
    path.write_text(yaml.safe_dump(doc.to_spec()))
    again = Flowsheet.from_spec(doc.catalog, yaml.safe_load(path.read_text()), base_dir=PROJECTS / "bsm1")
    assert sorted(again.connections) == sorted(doc.connections)
    plant = Plant.from_spec(doc.to_spec(), base_dir=PROJECTS / "bsm1")
    check = plant.check()
    assert check.ok
    assert f"{tank}.out" in check.dangling_outputs and "clarifier.overflow" not in check.dangling_outputs


def test_wiring_rules(bsm1_flowsheet):
    uid = bsm1_flowsheet.add("cstr", {"x": 0, "y": 400}, {"model": "asm1"})
    assert uid == "cstr1"
    assert bsm1_flowsheet.connect("tank1", "out", "tank2", "inlet") == "tank2.inlet is already fed"
    assert "already feeds a unit" in bsm1_flowsheet.connect("tank1", "out", uid, "in")
    assert "do not exist" in bsm1_flowsheet.connect("tank1", "nope", uid, "in")
    assert bsm1_flowsheet.connect(uid, "out", uid, "in") == "a unit cannot feed itself"
    bsm1_flowsheet.remove(edges=["tank1.out->tank2.inlet"])
    assert bsm1_flowsheet.connect("tank1", "out", uid, "in") is None


def test_removing_a_unit_drops_its_connections_streams_and_endpoints(bsm1_flowsheet):
    bsm1_flowsheet.remove(units=["clarifier"])
    assert all("clarifier" not in edge_id(c) for c in bsm1_flowsheet.connections)
    assert "effluent" not in bsm1_flowsheet.meta["streams"] and bsm1_flowsheet.meta["effluent_endpoint"] is None


def test_the_design_flow_survives_the_editor(bsm1_flowsheet):
    """Saving an opened flowsheet keeps it, and one without it gains none."""
    assert bsm1_flowsheet.to_spec()["design_flow"] == 18446.0
    del bsm1_flowsheet.meta["design_flow"]
    assert "design_flow" not in bsm1_flowsheet.to_spec()


def test_recycles_are_aquakins_when_known(bsm1_flowsheet):
    recycles = Plant.from_spec(PROJECTS / "bsm1" / "flowsheet.yaml").check().recycles
    back = bsm1_flowsheet.back_edges(recycles)
    assert {f"{c[0]}.{c[1]}" for c in back} == set(recycles)
    assert back == bsm1_flowsheet.back_edges()  # the depth-first walk agrees on BSM1


def test_project_models_are_listed_first(ui_catalog):
    path = PROJECTS / "bsm2" / "flowsheet.yaml"
    doc = Flowsheet.from_spec(ui_catalog, yaml.safe_load(path.read_text()), base_dir=path.parent)
    assert doc.model_names()[0] == "asm1_bsm2"
    assert doc.model_files()["asm1_bsm2"].endswith("models/asm1_bsm2.yaml")
    assert (
        Plant.from_spec(doc.to_spec(), base_dir=path.parent).to_spec()
        == Plant.from_spec(path).to_spec()
    )


def test_a_unit_of_an_unknown_kind_is_refused_on_reading(ui_catalog):
    spec = {"format": 2, "units": {"t": {"kind": "cstrr"}}, "connections": []}
    with pytest.raises(ValueError, match="unit 't' is of kind 'cstrr'"):
        Flowsheet.from_spec(ui_catalog, spec)
