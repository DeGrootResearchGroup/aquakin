"""Study result files: every value keyed by name, read back bit for bit."""

import os
import re
import stat

import numpy as np
import pytest

from aquakin.study import (
    read_matrix,
    read_named_values,
    read_table,
    read_trajectory,
    write_matrix,
    write_named_values,
    write_trajectory,
)
from aquakin.utils.result_files import write_yaml
from tests.helpers import run_in_ascii_locale

AWKWARD = [0.1, 1 / 3, 1e-300, -2.5e17, np.nextafter(1.0, 2.0)]


def test_named_values_read_back_exactly(tmp_path):
    params = {"asm1.muH": 1 / 3, "asm1.KS": np.float64(10.0), "adm1.k_m_ac": np.asarray(8.0)}
    state = {"tank1": {"SNH": AWKWARD[1], "SO": 0.0}, "clarifier": {"layer1.TSS": AWKWARD[4]}}
    for values in (params, state):
        path = write_named_values(tmp_path / "v.yaml", values)
        back = read_named_values(path)
        assert back == {
            k: ({kk: float(vv) for kk, vv in v.items()} if isinstance(v, dict) else float(v))
            for k, v in values.items()
        }
        assert list(back) == list(values)  # order kept
    with pytest.raises(TypeError, match="keyed by name"):
        write_named_values(tmp_path / "bad.yaml", {0: 1.0})


def test_a_trajectory_reads_back_exactly(tmp_path):
    t = np.linspace(0.0, 1.0, 5)
    columns = {"effluent.SNH": np.asarray(AWKWARD), "effluent.Q": np.array([1, 2, np.inf, 4, 5.0])}
    path = write_trajectory(tmp_path / "s.csv", t, columns)
    assert path.read_text().splitlines()[0] == "t,effluent.SNH,effluent.Q"
    t2, back = read_trajectory(path)
    np.testing.assert_array_equal(t2, t)
    assert list(back) == list(columns)
    for name, values in columns.items():
        np.testing.assert_array_equal(back[name], values)
    with pytest.raises(ValueError, match="has 2 values for 5 times"):
        write_trajectory(tmp_path / "x.csv", t, {"a": [1.0, 2.0]})
    with pytest.raises(ValueError, match="'t' is the time column"):
        write_trajectory(tmp_path / "x.csv", t, {"t": t})


def test_a_trajectory_reads_only_the_columns_asked_for(tmp_path):
    t = np.array([0.0, 0.5, 1.0])
    columns = {"a.SNH": np.array(AWKWARD[:3]), "a.Q": np.array([1.0, np.nan, 3.0]), "b": -t}
    path = write_trajectory(tmp_path / "s.csv", t, columns)
    from aquakin.utils.result_files import trajectory_header

    assert trajectory_header(path) == ["t", "a.SNH", "a.Q", "b"]
    t2, back = read_trajectory(path, ["b", "a.SNH"])
    np.testing.assert_array_equal(t2, t)
    assert list(back) == ["b", "a.SNH"]  # in the order asked for
    np.testing.assert_array_equal(back["b"], -t)
    np.testing.assert_array_equal(back["a.SNH"], columns["a.SNH"])
    t3, none = read_trajectory(path, [])
    np.testing.assert_array_equal(t3, t)
    assert none == {}
    with pytest.raises(ValueError, match=r"has no column 'a\.SO'"):
        read_trajectory(path, ["a.SO"])


def test_a_trajectory_of_no_rows_reads_back_empty(tmp_path):
    import warnings

    path = write_trajectory(tmp_path / "s.csv", [], {"a": []})
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # an empty run is not something to warn about
        t, back = read_trajectory(path)
    assert t.shape == (0,) and back["a"].shape == (0,)


def test_a_one_row_trajectory_keeps_its_shape(tmp_path):
    path = write_trajectory(tmp_path / "s.csv", [2.0], {"a": [1 / 3], "b": [AWKWARD[4]]})
    t, back = read_trajectory(path)
    np.testing.assert_array_equal(t, [2.0])
    np.testing.assert_array_equal(back["b"], [AWKWARD[4]])


def test_a_matrix_keeps_its_row_and_column_names(tmp_path):
    names = ["asm1.muH", "asm1.KS"]
    F = np.array([[AWKWARD[0], AWKWARD[1]], [AWKWARD[1], AWKWARD[3]]])
    m, rows, cols = read_matrix(write_matrix(tmp_path / "F.csv", F, names))
    np.testing.assert_array_equal(m, F)
    assert rows == names and cols == names
    m, rows, cols = read_matrix(write_matrix(tmp_path / "J.csv", F[:, :1], names, ["only"]))
    assert m.shape == (2, 1) and cols == ["only"]
    with pytest.raises(ValueError, match="shape"):
        write_matrix(tmp_path / "bad.csv", F, ["a"])


def test_tables_hold_numbers_text_and_empty_cells(tmp_path):
    from aquakin.study import read_table, write_table

    path = write_table(
        tmp_path / "t.csv",
        {"rank": [1, 2], "name": ["a", "b"], "value": [1 / 3, None], "x": [np.nan, -np.inf]},
    )
    back = read_table(path)
    assert back["rank"] == [1.0, 2.0] and back["name"] == ["a", "b"]
    assert back["value"] == [1 / 3, None]
    assert np.isnan(back["x"][0]) and back["x"][1] == -np.inf
    with pytest.raises(ValueError, match="same length"):
        write_table(tmp_path / "bad.csv", {"a": [1], "b": [1, 2]})


def test_files_that_are_not_results_are_refused(tmp_path):
    (tmp_path / "list.yaml").write_text("- 1\n- 2\n")
    with pytest.raises(ValueError, match="holds no named values"):
        read_named_values(tmp_path / "list.yaml")
    (tmp_path / "empty.csv").write_text("")
    with pytest.raises(ValueError, match="is empty"):
        read_trajectory(tmp_path / "empty.csv")
    # The matrix and table readers share a reader of their own, with its own check.
    with pytest.raises(ValueError, match=r"empty\.csv is empty"):
        read_matrix(tmp_path / "empty.csv")
    with pytest.raises(ValueError, match=r"empty\.csv is empty"):
        read_table(tmp_path / "empty.csv")
    (tmp_path / "table.csv").write_text("x,y\n1,2\n")
    with pytest.raises(ValueError, match="not a trajectory table"):
        read_trajectory(tmp_path / "table.csv")


def test_progress_reports_a_fraction_when_the_total_is_known():
    from aquakin import Progress

    assert Progress("profile", 1, 4).fraction == 0.25
    assert Progress("fit", 5).fraction is None
    assert Progress("design", 3, 2).fraction == 1.0


@pytest.mark.parametrize("style", ["standard", "excel-comma-decimal"])
def test_every_table_reads_back_exactly_in_either_csv_style(tmp_path, style):
    from aquakin.utils.result_files import detect_csv_style, read_table, write_table

    t = np.array([0.0, 0.5, 1.0])
    columns = {"a.SNH": np.array(AWKWARD[:3]), "a.Q": np.array([1.0, np.nan, -np.inf])}
    path = write_trajectory(tmp_path / "s.csv", t, columns, style=style)
    assert detect_csv_style(path) == style
    t2, back = read_trajectory(path)
    np.testing.assert_array_equal(t2, t)
    for name, values in columns.items():
        np.testing.assert_array_equal(back[name], values)
    np.testing.assert_array_equal(read_trajectory(path, ["a.Q"])[1]["a.Q"], columns["a.Q"])
    F = np.array([[AWKWARD[0], AWKWARD[3]], [AWKWARD[3], AWKWARD[4]]])
    m, rows, cols = read_matrix(write_matrix(tmp_path / "F.csv", F, ["x;1", "y"], style=style))
    np.testing.assert_array_equal(m, F)
    assert rows == ["x;1", "y"] and cols == ["x;1", "y"]
    table = read_table(
        write_table(tmp_path / "r.csv", {"name": ["a,b", "c"], "v": [1 / 3, None]}, style=style)
    )
    assert table == {"name": ["a,b", "c"], "v": [1 / 3, None]}


def test_the_comma_decimal_style_is_what_a_comma_decimal_spreadsheet_opens():
    """``;`` between fields, ``,`` as the decimal mark, nothing else changed."""
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as folder:
        path = write_trajectory(
            Path(folder) / "s.csv", [0.5], {"a.Q": [1e-05], "b": [2.25]}, style="excel-comma-decimal"
        )
        assert path.read_text() == "t;a.Q;b\n0,5;1e-05;2,25\n"


def test_a_block_sets_the_style_writers_use_unless_given_one(tmp_path):
    from aquakin.utils.result_files import csv_style, current_csv_style, detect_csv_style

    assert current_csv_style() == "standard"
    with csv_style("excel-comma-decimal"):
        assert current_csv_style() == "excel-comma-decimal"
        inside = write_trajectory(tmp_path / "in.csv", [1.5], {"x": [2.5]})
        given = write_trajectory(tmp_path / "given.csv", [1.5], {"x": [2.5]}, style="standard")
    assert current_csv_style() == "standard"
    assert inside.read_text() == "t;x\n1,5;2,5\n"
    assert given.read_text() == "t,x\n1.5,2.5\n"
    with pytest.raises(ValueError, match=r"no CSV style 'tab'; the styles are \['standard', "):
        write_trajectory(tmp_path / "bad.csv", [1.0], {"x": [1.0]}, style="tab")
    with pytest.raises(ValueError, match="no CSV style 'tab'"), csv_style("tab"):
        pass  # never reached: the style is refused on entry
    assert detect_csv_style(write_trajectory(tmp_path / "one.csv", [2.0], {})) == "standard"
    one = tmp_path / "one_comma.csv"
    one.write_text("t\n2,5\n")  # one column: its decimal comma says the style
    assert detect_csv_style(one) == "excel-comma-decimal"
    np.testing.assert_array_equal(read_trajectory(one)[0], [2.5])


def test_a_load_has_no_unit_when_the_flow_has_none():
    """A plant without a clock gives its flow no unit, so a load's unit is not
    known either: the load is given, its unit left out rather than guessed."""
    from aquakin.plant.saved.statistics import table_statistics

    entry = {"groups": {"out": ["SNH", "Q"]}, "units": {"out": {"SNH": "g_N/m³"}}}
    values = {"out.SNH": np.array([10.0, 30.0]), "out.Q": np.array([100.0, 300.0])}
    found = table_statistics(np.array([0.0, 10.0]), values, entry, ["out.SNH"])
    assert found["streams"] == {"out": {"flow_weighted": {"SNH": 25.0}, "load": {"SNH": 5000.0}}}


def test_a_saved_load_is_per_day_on_any_clock():
    """The flow's unit says its clock; the same water on an hour clock is one load."""
    from aquakin.plant.saved.statistics import table_statistics

    for clock, per_day in (("d", 1.0), ("h", 24.0)):
        units = {"SNH": "g_N/m³", "Q": f"m³/{clock}"}
        entry = {"groups": {"out": ["SNH", "Q"]}, "units": {"out": units}}
        values = {"out.SNH": np.array([10.0, 30.0]), "out.Q": np.array([100.0, 300.0]) / per_day}
        times = np.array([0.0, 10.0]) * per_day
        found = table_statistics(times, values, entry, ["out.SNH"])["streams"]["out"]
        assert found["load"]["SNH"] == pytest.approx(5000.0)
        assert found["load_units"] == {"SNH": "g_N/d"}


def test_a_saved_load_of_a_unit_per_litre_is_that_of_the_same_water_per_m3():
    from aquakin.plant.saved.statistics import table_statistics

    entry = {"groups": {"out": ["A", "O3", "Q"]},
             "units": {"out": {"A": "mg_COD/L", "O3": "mol/L", "Q": "m³/h"}}}
    values = {"out.A": np.array([10.0, 30.0]), "out.O3": np.array([1e-3, 3e-3]),
              "out.Q": np.array([100.0, 300.0]) / 24.0}
    found = table_statistics(np.array([0.0, 10.0]), values, entry, ["out.A", "out.O3"])["streams"]["out"]
    assert found["load"] == {"A": pytest.approx(5000.0), "O3": pytest.approx(500.0)}
    assert found["load_units"] == {"A": "g_COD/d", "O3": "mol/d"}
    assert found["flow_weighted"] == {"A": pytest.approx(25.0), "O3": pytest.approx(2.5e-3)}


@pytest.mark.parametrize("style", ["standard", "excel-comma-decimal"])
def test_a_one_column_table_holding_a_separator_reads_back(tmp_path, style):
    """A ``;`` in a column name or a text cell of a one-data-column table is not
    taken for the other style's separator (#1344)."""
    from aquakin.utils.result_files import detect_csv_style, read_table, write_table

    path = write_trajectory(tmp_path / "s.csv", [0.0, 0.5], {"a;b.SNH": [1.5, 2.25]}, style=style)
    assert detect_csv_style(path) == style
    t, back = read_trajectory(path)
    np.testing.assert_array_equal(t, [0.0, 0.5])
    np.testing.assert_array_equal(back["a;b.SNH"], [1.5, 2.25])
    notes = write_table(tmp_path / "n.csv", {"note": ["x;y", "z"]}, style=style)
    assert read_table(notes) == {"note": ["x;y", "z"]}
    numbers = write_table(tmp_path / "v.csv", {"v": [0.5, 2.0]}, style=style)
    assert detect_csv_style(numbers) == style
    assert read_table(numbers) == {"v": [0.5, 2.0]}


def test_a_failed_summary_write_leaves_the_file_it_would_replace(tmp_path, monkeypatch):
    """A summary (``run.yaml``) is replaced atomically: a write that fails keeps
    the old file whole and leaves no temporary file (#1340)."""
    import aquakin.utils.result_files as result_files
    from aquakin.utils.result_files import write_yaml

    path = write_yaml(tmp_path / "run.yaml", {"outcome": "finished"})

    def broken(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(result_files.os, "replace", broken)
    with pytest.raises(OSError, match="disk full"):
        write_yaml(path, {"outcome": "failed", "error": "x" * 10_000})
    assert path.read_text(encoding="utf-8") == "outcome: finished\n"
    assert [p.name for p in tmp_path.iterdir()] == ["run.yaml"]


_ASCII_LOCALE_SCRIPT = """
import sys, warnings
from pathlib import Path
warnings.simplefilter("error")
from aquakin.plant.spec import load_spec_file, spec_fingerprint, write_spec
from aquakin.utils.result_files import read_table, write_table, write_yaml
d = Path(sys.argv[1])
spec = {"format": 2, "models": {"asm1": {"source": "shipped"}}, "units": {"tank": {
    "kind": "cstr", "label": "Bassin n\\u00b01", "model": "asm1", "volume": 1.0,
    "input_port_names": ["in"], "conditions": {"T": 293.15}}}}
write_spec(spec, d / "flowsheet.yaml")
print(ascii(load_spec_file(d / "flowsheet.yaml")["units"]["tank"]["label"]))
print(spec_fingerprint(d / "flowsheet.yaml") == spec_fingerprint(spec, base_dir=d))
write_table(d / "t.csv", {"unit": ["g/m\\u00b3"]})
print(ascii(read_table(d / "t.csv")["unit"]))
write_yaml(d / "r.yaml", {"unit": "g/m\\u00b3"})
print(ascii(load_spec_file(d / "r.yaml")["unit"]))
"""


def test_files_are_utf_8_whatever_the_locale(tmp_path):
    """Specs, result tables and summaries are written and read as UTF-8, so a
    process whose locale encoding is ASCII reads back what it wrote (#1340)."""
    done = run_in_ascii_locale(_ASCII_LOCALE_SCRIPT, tmp_path, str(tmp_path))
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["'Bassin", "n\\xb01'", "True", "['g/m\\xb3']", "'g/m\\xb3'"]
    assert "Bassin n°1" in (tmp_path / "flowsheet.yaml").read_text(encoding="utf-8")


@pytest.mark.skipif(os.name == "nt", reason="Windows has no such permissions")
def test_a_file_written_whole_has_a_new_files_permissions_and_keeps_an_old_ones(tmp_path):
    """Study files were readable by their owner only, beside CSV tables that a
    group could read (#2067)."""
    before = os.umask(0o027)
    try:
        path = write_yaml(tmp_path / "run.yaml", {"a": 1})
    finally:
        os.umask(before)
    assert stat.S_IMODE(path.stat().st_mode) == 0o640
    path.chmod(0o664)
    write_yaml(path, {"a": 2})
    assert stat.S_IMODE(path.stat().st_mode) == 0o664
    assert [p.name for p in tmp_path.iterdir()] == ["run.yaml"]  # no temporary file is left


def test_a_file_in_another_encoding_is_refused_by_name_and_line(tmp_path):
    """aquakin 0.6.0 on Windows wrote ``é`` in the system's encoding (#2067)."""
    import aquakin
    from aquakin.plant.spec import SpecError, load_spec_file
    from aquakin.study import StudyError, check_study
    from aquakin.study.project import project_settings
    from aquakin.utils.yaml_text import read_yaml_text

    def written(name, text):
        path = tmp_path / name
        path.write_bytes(text.encode("cp1252"))
        return path

    def said(path, line):
        return re.escape(f"{path} is not saved as UTF-8: line {line} holds a character")

    study = written("study.yaml", "study:\n  description: Été\n  kind: simulate\n")
    with pytest.raises(StudyError, match=said(study, 2) + ".*save it as UTF-8"):
        check_study(tmp_path)
    spec = written("flowsheet.yaml", "format: 2\nname: Usine d'épuration\n")
    with pytest.raises(SpecError, match=said(spec, 2)):
        load_spec_file(spec)
    model = written("m.yaml", "model: {name: m, description: décroissance}\n")
    with pytest.raises(ValueError, match=said(model, 1)):
        aquakin.load_model_from_file(model)
    settings = written("aquakin.yaml", "csv_style: standard # é\n")
    with pytest.raises(StudyError, match=said(settings, 1)):
        project_settings(tmp_path)
    (tmp_path / "flowsheet.yaml").write_bytes("name: Usine d'épuration\r\n".encode())
    assert read_yaml_text(tmp_path / "flowsheet.yaml") == "name: Usine d'épuration\n"


def test_a_study_record_in_another_encoding_is_refused_by_name(tmp_path):
    from aquakin.study import StudyError
    from aquakin.study.study import _read_yaml

    (tmp_path / "run.yaml").write_bytes("error: échec\n".encode("cp1252"))
    with pytest.raises(StudyError, match=r"run\.yaml is not saved as UTF-8: line 1"):
        _read_yaml(tmp_path / "run.yaml")


def test_a_table_a_spreadsheet_saved_as_csv_utf_8_is_read(tmp_path):
    """Its byte-order mark is not part of the first column's name (#2034)."""
    import aquakin
    from aquakin.plant import read_influent_csv, read_influent_table
    from aquakin.plant.noise import read_noise_record

    path = tmp_path / "data.csv"
    path.write_text("t,A\n0,1\n2,3\n", encoding="utf-8-sig")
    t, columns = read_trajectory(path)
    np.testing.assert_array_equal(t, [0.0, 2.0])
    np.testing.assert_array_equal(columns["A"], [1.0, 3.0])
    assert read_table(path) == {"t": [0.0, 2.0], "A": [1.0, 3.0]}
    model = aquakin.load_model("asm1")
    others = "".join(f",{s}" for s in model.species if s != "SS")
    zeros = ",0" * others.count(",")
    path.write_text(f"t,Q,SS{others}\n0,100,5{zeros}\n1,100,7{zeros}\n", encoding="utf-8-sig")
    for series in (read_influent_table(path, model), read_influent_csv(path, model)):
        np.testing.assert_array_equal(series.C[:, model.species_index["SS"]], [5.0, 7.0])
    path.write_text("t,value\n0,1\n1,2\n", encoding="utf-8-sig")
    np.testing.assert_array_equal(read_noise_record(path).value, [1.0, 2.0])


def test_a_trajectory_reads_the_units_its_headers_state(tmp_path):
    """``name [unit]`` headers, as ``Solution.to_csv`` writes them, name the column
    without the unit; asked for units, each stated one is converted."""
    from aquakin.utils.result_files import trajectory_header, trajectory_units

    path = tmp_path / "data.csv"
    path.write_text(
        "t [h],SNH [mg/L],XS [kgCOD/m3],T [°C],SO,a[b] c\n0,2,0.5,20,1,7\n12,4,0.25,15,2,8\n"
    )
    assert trajectory_header(path) == ["t", "SNH", "XS", "T", "SO", "a[b] c"]
    assert trajectory_units(path) == {"t": "h", "SNH": "mg/L", "XS": "kgCOD/m3", "T": "°C"}
    t, raw = read_trajectory(path)
    np.testing.assert_array_equal(t, [0.0, 12.0])
    np.testing.assert_array_equal(raw["XS"], [0.5, 0.25])  # no units asked: as written
    units = {"t": "d", "SNH": "g_N/m3", "XS": "g_COD/m3", "T": "K", "SO": "g_O2/m3"}
    t, cols = read_trajectory(path, ["SNH", "XS", "T", "SO"], units=units)
    np.testing.assert_allclose(t, [0.0, 0.5], rtol=1e-15)
    np.testing.assert_array_equal(cols["SNH"], [2.0, 4.0])  # mg/L is g/m3: not scaled
    np.testing.assert_allclose(cols["XS"], [500.0, 250.0], rtol=1e-15)
    np.testing.assert_allclose(cols["T"], [293.15, 288.15], rtol=1e-15)
    np.testing.assert_array_equal(cols["SO"], [1.0, 2.0])  # no unit stated: as written


def test_a_trajectory_refuses_a_unit_it_cannot_convert_and_a_repeated_column(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("t,SNH [mol/m3]\n0,1\n")
    with pytest.raises(ValueError, match=r"column 'SNH' is in 'mol/m3', which cannot be converted into 'g_N/m3'"):
        read_trajectory(path, units={"SNH": "g_N/m3"})
    path.write_text("t,SNH,SNH [mg/L]\n0,1,2\n")
    with pytest.raises(ValueError, match=r"has more than one column 'SNH'"):
        read_trajectory(path)


def test_a_trajectory_refuses_a_header_unit_it_cannot_read(tmp_path):
    """A header unit the unit reader cannot read is refused when the column
    is read in a unit (#1590): ``t [fortnights]`` and ``A [umoles/L]`` were read
    as they stood, so a fit in hours or mol/L was off by 336 or 1e6. Read
    without units, or asked for the same spelling, it reads as written."""
    path = tmp_path / "data.csv"
    path.write_text("t [fortnights],A [umoles/L]\n0,1\n60,0.5\n")
    with pytest.raises(ValueError, match=r"column 't' states the unit 'fortnights', which cannot be read"):
        read_trajectory(path, units={"t": "h"})
    with pytest.raises(ValueError, match=r"column 'A' states the unit 'umoles/L', which cannot be read.*'umol/L'"):
        read_trajectory(path, units={"A": "mol/L"})
    t, cols = read_trajectory(path)
    np.testing.assert_array_equal(t, [0.0, 60.0])
    np.testing.assert_array_equal(cols["A"], [1.0, 0.5])
    path.write_text("t,pH [pH]\n0,7\n")
    np.testing.assert_array_equal(read_trajectory(path, units={"pH": "pH"})[1]["pH"], [7.0])


def test_the_trajectory_factors_are_those_the_columns_are_converted_by(tmp_path):
    """An error in a column's unit is scaled by the column's factor; a
    temperature's is not, since a degree is the same step in °C and K (#2002)."""
    from aquakin.utils.result_files import trajectory_factors

    path = tmp_path / "data.csv"
    path.write_text("t [h],XS [kgCOD/m3],T [°C],SO\n0,0.5,20,1\n12,0.25,15,2\n")
    units = {"XS": "g_COD/m3", "T": "K", "SO": "g_O2/m3"}
    assert trajectory_factors(path, units) == {
        "t": 1.0,
        "XS": pytest.approx(1000.0),
        "T": 1.0,
        "SO": 1.0,
    }
    with pytest.raises(ValueError, match=r"column 'XS' is in 'kgCOD/m3', which cannot be converted"):
        trajectory_factors(path, {"XS": "mol/L"})
    path.write_text("t,A [umoles/L]\n0,1\n")
    with pytest.raises(ValueError, match=r"column 'A' states the unit 'umoles/L', which cannot be read"):
        trajectory_factors(path, {"A": "mol/L"})
    # A quantity whose unit is not known; one ``units`` does not name reads as written.
    with pytest.raises(ValueError, match="'A' has no known unit to convert it into"):
        read_trajectory(path, units={"A": ""})
    assert trajectory_factors(path, {}) == {"t": 1.0, "A": 1.0}


def test_following_the_header_unit_advice_converts_the_columns(tmp_path):
    """Written in the units the refusal names (``min``, ``umol/L``), the same
    table is converted: an hour in minutes is 1 h, and 1 umol/L is 1e-6 mol/L."""
    path = tmp_path / "data.csv"
    path.write_text("t [min],A [umol/L]\n0,1\n60,0.5\n")
    t, cols = read_trajectory(path, units={"t": "h", "A": "mol/L"})
    np.testing.assert_allclose(t, [0.0, 1.0], rtol=1e-15)
    np.testing.assert_allclose(cols["A"], [1e-6, 5e-7], rtol=1e-15)


def test_a_plant_studys_data_is_read_in_its_channels_units(tmp_path):
    """A flowsheet study's data columns are ``<stream>.<channel>``, read in the
    units its results label them with but a temperature on the plant's kelvin
    (the scale it is fitted on; the results show it in °C), and ``t`` in the
    study's time unit."""
    from aquakin.plant.saved.index import data_units, plant_observations

    units = data_units({"effluent": {"SNH": "g_N/m³", "T": "°C"}}, "d", None)
    assert units == {"effluent.SNH": "g_N/m³", "effluent.T": "K", "t": "d"}
    assert data_units({}, "d", "h") == {"t": "h"}
    path = tmp_path / "data.csv"
    path.write_text("t [h],effluent.SNH [kgN/m3],effluent.T [K]\n24,0.002,293.15\n")
    t, cols = plant_observations(path, ["effluent.SNH", "effluent.T"], units)
    np.testing.assert_allclose(t, [1.0], rtol=1e-15)
    np.testing.assert_allclose(cols["effluent.SNH"], [2.0], rtol=1e-12)
    np.testing.assert_allclose(cols["effluent.T"], [293.15], rtol=1e-15)
    assert plant_observations(None, ["effluent.SNH"], units) is None
