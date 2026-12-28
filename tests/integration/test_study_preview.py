"""``preview_table``: a CSV table previewed before a study reads it.

The plant is the one-tank ASM1 project of ``study_project`` (an influent
``feed``, the output ``tank.out``, on a clock of days). Each expected unit is
the model's declared unit or a measurement's fixed one, and each refusal is
the message the study's own reader gives.
"""

import numpy as np
import pytest

from aquakin.plant.influent import read_influent_table
from aquakin.study import StudyError, preview_table
from aquakin.utils.result_files import read_trajectory
from tests.conftest import study_project

ASM1_SNH = "g_N/m³"  # the unit asm1 declares for SNH


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    return study_project(tmp_path_factory.mktemp("preview"))


def _write(folder, name, text):
    path = folder / name
    path.write_text(text)
    return path


def test_a_data_table_is_summarized_as_a_study_reads_it(project, tmp_path):
    path = _write(tmp_path, "data.csv", "t,tank.out.SNH,tank.out.TN\n0,1,10\n0.5,nan,11\n1.5,1.5,12\n")
    got = preview_table(path)
    assert got == {
        "file": "data.csv",
        "style": "standard",
        "table": {
            "rows": 3,
            "time": {"start": 0.0, "stop": 1.5, "step": {"min": 0.5, "max": 1.0}, "increases": True},
            "columns": {
                "tank.out.SNH": {"min": 1.0, "max": 1.5, "missing": 1},
                "tank.out.TN": {"min": 10.0, "max": 12.0, "missing": 0},
            },
            "head": [[0.0, 1.0, 10.0], [0.5, None, 11.0], [1.5, 1.5, 12.0]],
        },
    }


def test_each_data_column_is_matched_to_a_stream_and_read_in_its_models_unit(project, tmp_path):
    path = _write(tmp_path, "data.csv", "t,tank.out.SNH,tank.out.TN\n0,1,10\n1,2,11\n")
    got = preview_table(path, project / "flowsheet.yaml")
    assert got["clock"] == "d"
    assert got["data"] == {
        "tank.out.SNH": {"stream": "tank.out", "channel": "SNH", "unit": ASM1_SNH},
        "tank.out.TN": {"stream": "tank.out", "channel": "TN", "unit": "g_N/m3"},
    }
    assert "streams" not in got
    # A data table is no influent table: it has no flow.
    assert got["influents"] == {"feed": {"error": f"influent table {path} has no 'Q' column"}}


def test_a_column_the_plant_cannot_read_carries_the_error_and_the_streams_are_named(
    project, tmp_path
):
    header = "t,tank.out.SNH,nowhere.SNH,tank.out.NOPE,SNH"
    path = _write(tmp_path, "data.csv", f"{header}\n0,1,1,1,1\n")
    got = preview_table(path, project / "flowsheet.yaml")
    assert got["data"]["tank.out.SNH"]["unit"] == ASM1_SNH
    assert got["data"]["nowhere.SNH"] == {"error": "the plant has no stream 'nowhere'"}
    assert got["data"]["tank.out.NOPE"]["error"].startswith(
        "Unknown observed channel 'NOPE': neither a species of model 'asm1'"
    )
    assert got["data"]["SNH"] == {"error": "not '<stream>.<channel>'"}
    assert got["streams"] == ["tank.out"]


def test_an_influent_table_gives_each_columns_unit_and_reads_as_the_study_reads_it(
    project, tmp_path, asm1
):
    path = _write(tmp_path, "storm.csv", "t,Q,SNH\n0,2000,20\n1,4000,30\n")
    got = preview_table(path, project / "flowsheet.yaml")
    assert got["influents"] == {"feed": {"columns": {"t": "d", "Q": "m3/d", "SNH": ASM1_SNH}}}
    # No column names a stream, so it is no data table: said once.
    assert got["data"] == {"error": "no column is '<stream>.<channel>', as a data: table's are"}
    # The summary is of the table the influent reads.
    series = read_influent_table(path, asm1)
    assert got["table"]["columns"]["Q"] == {
        "min": float(np.min(series.Q)),
        "max": float(np.max(series.Q)),
        "missing": 0,
    }


def test_a_column_that_is_no_species_refuses_the_table_as_an_influent(project, tmp_path, asm1):
    path = _write(tmp_path, "wet.csv", "t,Q,FOO\n0,2000,1\n1,2000,1\n")
    got = preview_table(path, project / "flowsheet.yaml")
    with pytest.raises(ValueError) as refused:
        read_influent_table(path, asm1)
    assert got["influents"] == {"feed": {"error": str(refused.value)}}
    assert "are not species of model 'asm1'" in str(refused.value)


def test_a_preview_shows_a_column_in_the_unit_its_header_states(project, tmp_path):
    """The previewed numbers are the file's, so they carry the header's unit;
    ``data`` gives the unit the study converts them into."""
    path = _write(tmp_path, "data.csv", "t [h],tank.out.COD [kg/m3],tank.out.SNH\n0,0.4,1\n24,0.5,2\n")
    got = preview_table(path, project / "flowsheet.yaml")
    assert got["table"]["time"]["unit"] == "h" and got["clock"] == "d"
    assert got["table"]["time"]["stop"] == 24.0
    assert got["table"]["columns"] == {
        "tank.out.COD": {"min": 0.4, "max": 0.5, "missing": 0, "unit": "kg/m3"},
        "tank.out.SNH": {"min": 1.0, "max": 2.0, "missing": 0},
    }
    into = got["data"]["tank.out.COD"]["unit"]
    assert into == "g_COD/m3"
    # The study's own reader makes 400 of the 0.4 previewed.
    _, read = read_trajectory(path, ["tank.out.COD"], units={"tank.out.COD": into})
    np.testing.assert_allclose(read["tank.out.COD"], [400.0, 500.0], rtol=1e-12)


def test_a_comma_decimal_table_reads_as_its_style(tmp_path):
    path = _write(tmp_path, "data.csv", "t;tank.out.SNH\n0;1,5\n0,5;2,5\n")
    got = preview_table(path)
    assert got["style"] == "excel-comma-decimal"
    assert got["table"]["head"] == [[0.0, 1.5], [0.5, 2.5]]


def test_a_file_that_is_no_table_gives_the_readers_errors(project, tmp_path):
    path = _write(tmp_path, "odd.csv", "time,Q\n0,1\n")
    got = preview_table(path, project / "flowsheet.yaml")
    with pytest.raises(ValueError) as refused:
        read_trajectory(path)
    assert got["table"] == {"error": str(refused.value)}
    assert "is not a trajectory table" in got["table"]["error"]
    assert "data" not in got
    assert got["influents"] == {"feed": {"error": f"influent table {path} has no 't' column"}}


def test_a_table_of_no_rows_has_no_range(tmp_path):
    got = preview_table(_write(tmp_path, "empty.csv", "t,tank.out.SNH\n"))
    assert got["table"] == {
        "rows": 0,
        "time": {"start": None, "stop": None, "step": {"min": None, "max": None}, "increases": True},
        "columns": {"tank.out.SNH": {"min": None, "max": None, "missing": 0}},
        "head": [],
    }


def test_times_that_go_back_are_said(tmp_path):
    got = preview_table(_write(tmp_path, "back.csv", "t,a.b\n0,1\n2,1\n1,1\n"))
    assert got["table"]["time"] == {
        "start": 0.0,
        "stop": 1.0,
        "step": {"min": -1.0, "max": 2.0},
        "increases": False,
    }


def test_a_missing_file_is_refused(tmp_path):
    with pytest.raises(StudyError, match=r"nope\.csv does not exist"):
        preview_table(tmp_path / "nope.csv")
