"""Studies that aquakin 0.6.0 froze run again and give the numbers they saved.

``tests/fixtures/frozen_studies_0_6_0`` is a project 0.6.0 wrote: ``asm1`` in a
stirred tank at 15 °C and in a batch reactor, each study frozen and then run.
0.6.0's ``asm1`` declared no unit for its temperature, so neither does the
snapshot. Never regenerate it with a later version: it stands for the files
users have.
"""

import shutil

import numpy as np
import pytest
import yaml

import aquakin
from aquakin.schema.loader import model_fingerprint
from aquakin.study import check_study, run_study
from aquakin.utils.result_files import read_matrix, read_trajectory
from tests.conftest import FIXTURES

PROJECT = FIXTURES / "frozen_studies_0_6_0"
MESSAGE = r"'asm1' was saved by an earlier aquakin without a unit for its temperature \(T\)"


@pytest.fixture
def project(tmp_path):
    shutil.copytree(PROJECT, tmp_path / "project")
    return tmp_path / "project"


def _change(path, edit):
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    edit(data)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def _model(study):
    return study / "snapshot" / "models" / "asm1.yaml"


def test_a_flowsheet_study_gives_its_saved_numbers(project):
    study = project / "studies" / "steady"
    saved = read_trajectory(study / "results" / "streams.csv")
    with pytest.warns(aquakin.ModelFileWarning, match=MESSAGE):
        run_study(study, replace=True)
    again = read_trajectory(study / "results" / "streams.csv")
    np.testing.assert_allclose(again[0], saved[0])
    assert list(again[1]) == list(saved[1])
    for name, values in saved[1].items():
        np.testing.assert_allclose(again[1][name], values, rtol=1e-9, atol=1e-9, err_msg=name)
    assert check_study(study).state == "fresh"


def test_a_reactor_study_gives_its_saved_numbers(project):
    study = project / "studies" / "reactor"
    saved = read_matrix(study / "results" / "fisher.csv")
    with pytest.warns(aquakin.ModelFileWarning, match=MESSAGE):
        run_study(study, replace=True)
    again = read_matrix(study / "results" / "fisher.csv")
    assert again[1:] == saved[1:]  # the row and column names
    np.testing.assert_allclose(again[0], saved[0], rtol=1e-9)
    assert check_study(study).state == "fresh"


@pytest.mark.parametrize("name", ["steady", "reactor"])
@pytest.mark.parametrize("version", [None, "0.7.0", "unknown"])
def test_only_a_record_of_an_earlier_version_is_believed(project, name, version):
    study = project / "studies" / name
    _change(study / "frozen.yaml", lambda record: record.update(aquakin=version))
    with pytest.raises(ValueError, match="'T' is a temperature but declares no units"):
        run_study(study, replace=True)


@pytest.mark.parametrize("name", ["steady", "reactor"])
def test_an_edited_model_must_state_its_unit(project, name):
    study = project / "studies" / name
    _change(_model(study), lambda model: model["parameters"]["muH"].update(value=5.0))
    with pytest.raises(ValueError, match="'T' is a temperature but declares no units"):
        run_study(study, replace=True)


@pytest.mark.parametrize("name", ["steady", "reactor"])
def test_a_celsius_model_is_not_read_in_kelvin(project, name):
    """0.6.0 handed such a model kelvin in a plant, which was wrong."""
    study = project / "studies" / name
    path = _model(study)
    _change(path, lambda model: model["conditions"][0].update(default=20.0))
    digest = model_fingerprint(path.read_text(encoding="utf-8"), str(path), path.parent)
    _change(study / "frozen.yaml", lambda r: r["spec_inputs"].update({"model:asm1": digest}))
    with pytest.raises(ValueError, match=r"its default 20\.0 reads as 'units: degC'"):
        run_study(study, replace=True)


def test_the_model_file_alone_must_state_its_unit(project):
    with pytest.raises(ValueError, match="'T' is a temperature but declares no units"):
        aquakin.load_model_from_file(_model(project / "studies" / "steady"))
