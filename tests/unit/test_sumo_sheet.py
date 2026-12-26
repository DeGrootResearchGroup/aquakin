"""A plant's SUMO setup sheet and influent tables, read back."""

import csv
import dataclasses

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant.bsm import build_bsm1, load_bsm1_influent
from aquakin.plant.influent import InfluentSeries
from aquakin.plant.sumo_sheet import write_sumo_influent, write_sumo_plant_sheet
from aquakin.utils.sumoslang import SumoExportError
from tests.sumoslang_reader import read_xlsx


@pytest.fixture(scope="module")
def sheets(asm1, tmp_path_factory):
    plant = build_bsm1(model=asm1)
    plant.add_influent("feed", load_bsm1_influent("dry", asm1), to="inlet_mix.fresh")
    path = tmp_path_factory.mktemp("sheet") / "bsm1.xlsx"
    write_sumo_plant_sheet(plant, path)
    return read_xlsx(path)


def grid(cells):
    rows = {}
    for (row, column), text in sorted(cells.items()):
        rows.setdefault(row, {})[column] = text
    return [tuple(row.get(c, "") for c in range(1, max(row) + 1)) for row in rows.values()]


def test_every_setting_of_the_benchmark_is_listed(sheets):
    """BSM1's published volumes, kLa, flows and settler, by unit."""
    settings = {(r[0], r[3]): r[4] for r in grid(sheets["Units"])[1:] if len(r) > 3}
    volumes = [settings[f"tank{i}", "volume"] for i in range(1, 6)]
    assert volumes == ["1000", "1000", "1333", "1333", "1333"]
    klas = [settings.get((f"tank{i}", "aeration.kla")) for i in range(1, 6)]
    assert klas == [None, None, "240", "240", "84"]
    assert settings["tank5_split", "output_port_flows.internal_recycle"] == "55338"
    assert settings["underflow_split", "output_port_flows.ras"] == "18446"
    assert (settings["clarifier", "area"], settings["clarifier", "height"]) == ("1500", "4")
    assert settings["clarifier", "settling_params.v0"] == "474"
    assert "XB_H" in settings["clarifier", "particulate_species"].split(", ")
    # A fixed kLa needs no controller, and no correction no theta.
    assert not {k for _, k in settings if k in ("aeration.Kp", "aeration.kla_theta")}


def test_each_unit_names_its_counterpart(sheets):
    kinds = {r[0]: r[1:3] for r in grid(sheets["Units"])[1:] if len(r) == 3}
    assert kinds["tank1"] == ("CSTR", "CSTR")
    assert kinds["clarifier"] == ("Secondary clarifier", "Clarifier (1D layered flux model)")
    assert kinds["feed"] == ("Influent", "Influent")


def test_every_pipe_is_listed(sheets):
    pipes = {r[:4] for r in grid(sheets["Pipes"])[1:]}
    assert len(pipes) == 11
    assert ("feed", "out", "inlet_mix", "fresh") in pipes
    assert ("underflow_split", "ras", "inlet_mix", "ras") in pipes


def test_the_constants_and_the_average_influent_are_the_benchmarks(sheets):
    constants = {r[1]: float(r[2]) for r in grid(sheets["Constants"])[1:]}
    assert (constants["muH"], constants["bH"], constants["i_XB"]) == (4.0, 0.3, 0.08)
    average = {r[1]: float(r[2]) for r in grid(sheets["Influents"])[1:]}
    # The dry-weather averages published with BSM1.
    assert average["Flow (average over time)"] == pytest.approx(18446, rel=1e-3)
    assert average["SS"] == pytest.approx(69.5, rel=1e-3)
    assert average["XS"] == pytest.approx(202.32, rel=1e-3)
    assert average["SNH"] == pytest.approx(31.56, rel=1e-3)


def test_a_setting_that_holds_records_is_listed_field_by_field(tmp_path):
    from aquakin.plant.sumo_sheet import _leaves

    phases = [{"name": "fill", "hours": 1.0, "mixed": True}, {"name": "settle", "hours": None}]
    assert dict(_leaves("phases", phases)) == {
        "phases.1.name": "fill",
        "phases.1.hours": 1.0,
        "phases.1.mixed": "yes",
        "phases.2.name": "settle",
    }
    controlled = {"do_setpoint": 2.0, "Kp": 25.0, "temperature_correction": True, "ref_T": 293.15}
    assert dict(_leaves("aeration", controlled)) == {
        "aeration.do_setpoint": 2.0,
        "aeration.Kp": 25.0,
        "aeration.temperature_correction": "yes",
        "aeration.ref_T": 293.15,
    }


# --- influents --------------------------------------------------------------------


def series(model, t, Q=(100.0, 200.0, 150.0)):
    rows = np.outer([1.0, 2.0, 3.0], np.asarray(model.default_concentrations()))
    return InfluentSeries(t=jnp.array(t), Q=jnp.array(Q), C=jnp.array(rows), model=model)


def read_tsv(path):
    with open(path) as file:
        return list(csv.reader(file, delimiter="\t"))


def test_the_pasted_table_is_in_hours_with_a_row_of_units(asm1, tmp_path):
    write_sumo_influent(series(asm1, [0.0, 0.25, 1.0]), tmp_path / "feed.tsv")
    header, units, *rows = read_tsv(tmp_path / "feed.tsv")
    assert header[:3] == ["time", "Q", "SI_inf"]
    assert units[:3] == ["h", "m3/d", "g COD.m-3"]
    assert [float(r[0]) for r in rows] == [0.0, 6.0, 24.0]
    assert [float(r[1]) for r in rows] == [100.0, 200.0, 150.0]
    assert [float(r[2]) for r in rows] == [30.0, 60.0, 90.0]


def test_the_loadtsv_file_is_in_days_with_full_names(asm1, tmp_path):
    write_sumo_influent(series(asm1, [0.0, 0.25, 1.0]), tmp_path / "feed.tsv", "Influent1")
    header, *rows = read_tsv(tmp_path / "feed.tsv")
    assert header[:2] == ["Sumo__Time", "Sumo__Plant__Influent1__param__Q"]
    assert header[-1] == "Sumo__Plant__Influent1__param__SALK_inf"
    assert [float(r[0]) for r in rows] == [0.0, 0.25, 1.0]


def test_a_model_in_seconds_is_written_per_day(tmp_path):
    model = aquakin.load_model("ozone_bromate")
    write_sumo_influent(series(model, [0.0, 3600.0, 86400.0]), tmp_path / "feed.tsv", "In")
    _, *rows = read_tsv(tmp_path / "feed.tsv")
    assert [float(r[0]) for r in rows] == pytest.approx([0.0, 1 / 24, 1.0], rel=1e-12)
    assert float(rows[0][1]) == pytest.approx(100.0 * 86400.0, rel=1e-12)


def test_a_step_in_the_series_is_refused(asm1, tmp_path):
    with pytest.raises(SumoExportError, match="two of its samples share a time"):
        write_sumo_influent(series(asm1, [0.0, 0.5, 0.5]), tmp_path / "feed.tsv")


def test_an_influent_temperature_is_refused_with_what_to_do(asm1, tmp_path):
    warm = dataclasses.replace(series(asm1, [0.0, 0.5, 1.0]), T=jnp.full(3, 288.0))
    with pytest.raises(SumoExportError, match="it carries a temperature"):
        write_sumo_influent(warm, tmp_path / "feed.tsv")
    write_sumo_influent(dataclasses.replace(warm, T=None), tmp_path / "feed.tsv")
    assert len(read_tsv(tmp_path / "feed.tsv")) == 5


def test_the_average_of_one_instant_and_of_no_flow(asm1):
    from aquakin.plant.sumo_sheet import _averages

    flow, load = _averages(series(asm1, [0.0, 0.0, 0.0]))
    assert (flow, float(load[0])) == (100.0, 30.0)
    flow, load = _averages(series(asm1, [0.0, 1.0, 2.0], (0.0, 0.0, 0.0)))
    assert (flow, float(load[0])) == (0.0, 60.0)


def test_a_pipe_that_changes_model_says_so():
    from aquakin.plant.sumo_sheet import _pipe_rows

    entry = {"from": "tank.out", "to": "digester.inlet", "translator": {"kind": "asm1_to_adm1"}}
    note = "the stream changes model here"
    assert _pipe_rows(["a.out -> b.in", entry])[1:] == [
        ["a", "out", "b", "in", ""],
        ["tank", "out", "digester", "inlet", note],
    ]
