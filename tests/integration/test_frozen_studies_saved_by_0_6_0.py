"""Studies that aquakin 0.6.0 froze are refused with advice that is safe.

``tests/fixtures/frozen_studies_0_6_0`` is a project 0.6.0 wrote: ``asm1`` in a
stirred tank and in a batch reactor, each study frozen and then run. The
snapshots' temperature declares no unit. Never regenerate it with a later
version: it stands for the files users have.
"""

import shutil

import pytest
import yaml

from aquakin.study import (
    StudyError,
    check_study,
    read_results,
    run_study,
    study_results,
    unfreeze_study,
)
from tests.conftest import FIXTURES

STUDIES = ["steady", "reactor"]


@pytest.fixture
def project(tmp_path):
    shutil.copytree(FIXTURES / "frozen_studies_0_6_0", tmp_path / "project")
    return tmp_path / "project"


def _results(study):
    return {p.name: p.read_bytes() for p in (study / "results").rglob("*") if p.is_file()}


@pytest.mark.parametrize("name", STUDIES)
def test_a_rerun_points_to_0_6_0_and_keeps_the_results(project, name):
    study = project / "studies" / name
    before = _results(study)
    with pytest.raises(StudyError) as error:
        run_study(study, replace=True)
    message = str(error.value)
    assert message.startswith(f"study {name} was frozen by aquakin 0.6.0,")
    assert "install aquakin 0.6.0" in message and "do not edit the snapshot" in message
    assert "latest/upgrading.html" in message
    # The loader's advice would let the study run and give wrong TSS and TKN.
    assert "units:" not in message
    assert _results(study) == before


def test_the_saved_results_can_still_be_read(project):
    study = project / "studies" / "steady"
    assert study_results(study)["has_results"]
    assert "tank.SNH" in read_results(study, "streams")["columns"]
    assert study_results(project / "studies" / "reactor")["has_results"]


def test_a_stream_the_run_did_not_save_points_to_0_6_0(project):
    with pytest.raises(StudyError, match=r"was frozen by aquakin 0\.6\.0,.*install aquakin 0\.6\.0"):
        read_results(project / "studies" / "steady", "stream:tank.out")


def test_a_study_inside_a_snapshot_is_named_by_the_one_that_holds_it(project):
    """A posterior study's snapshot holds the study it samples, frozen itself."""
    inner = project / "studies" / "post" / "snapshot" / "fit"
    shutil.copytree(project / "studies" / "steady", inner)
    with pytest.raises(StudyError, match=r"^study post was frozen by aquakin 0\.6\.0,"):
        run_study(inner, replace=True)


@pytest.mark.parametrize("version", [None, "unknown", "0.7.0"])
@pytest.mark.parametrize("name", STUDIES)
def test_another_snapshot_keeps_the_loaders_error(project, name, version):
    study = project / "studies" / name
    record = yaml.safe_load((study / "frozen.yaml").read_text(encoding="utf-8"))
    (study / "frozen.yaml").write_text(yaml.safe_dump({**record, "aquakin": version}))
    with pytest.raises(ValueError, match=r"'T' is a temperature but declares no units.*'units: K'"):
        run_study(study, replace=True)


def test_another_error_of_an_old_snapshot_is_not_replaced(project):
    study = project / "studies" / "reactor"
    (study / "snapshot" / "models" / "asm1.yaml").write_text("- not a model\n")
    with pytest.raises(ValueError, match="mapping"):
        run_study(study, replace=True)


def test_a_live_study_keeps_the_loaders_error(project):
    """Its model is the user's own file, which declaring the unit does mend."""
    study = project / "studies" / "reactor"
    shutil.copy(study / "snapshot" / "models" / "asm1.yaml", project / "mine.yaml")
    shutil.rmtree(study / "snapshot")
    (study / "frozen.yaml").unlink()
    file = study / "study.yaml"
    data = yaml.safe_load(file.read_text(encoding="utf-8"))
    data["study"]["reactor"]["model"] = "../../mine.yaml"
    file.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match=r"'T' is a temperature but declares no units.*'units: K'"):
        run_study(study, replace=True)


def test_unfreezing_lets_the_study_run_on_the_current_model(project):
    study = project / "studies" / "reactor"
    unfreeze_study(study, discard_results=True)
    run_study(study)
    assert check_study(study).state == "fresh"
