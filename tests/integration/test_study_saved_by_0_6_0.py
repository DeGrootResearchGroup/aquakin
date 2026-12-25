"""Studies that aquakin 0.6.0 ran and saved are still up to date.

``tests/fixtures/studies_0_6_0`` is a project 0.6.0 wrote: a stirred tank on a
model file of its own (so no change to a shipped model can make it stale) and
one finished study of each kind but ``profile``. Never regenerate it with a
later version: it stands for the files users have.
"""

import shutil

import pytest
import yaml

from aquakin.study import check_study, load_study, run_study
from tests.conftest import FIXTURES

PROJECT = FIXTURES / "studies_0_6_0"
STUDIES = sorted(p.name for p in (PROJECT / "studies").iterdir())


@pytest.mark.parametrize("name", STUDIES)
def test_a_study_saved_by_0_6_0_is_fresh(name):
    status = check_study(PROJECT / "studies" / name)
    assert (status.state, status.reasons) == ("fresh", [])


def test_a_changed_setting_still_makes_an_old_study_stale(tmp_path):
    project = tmp_path / "project"
    shutil.copytree(PROJECT, project)
    file = project / "studies" / "fisher" / "study.yaml"
    text = file.read_text(encoding="utf-8")
    assert text.count("sigma: 0.1") == 1
    file.write_text(text.replace("sigma: 0.1", "sigma: 0.2"), encoding="utf-8")
    status = check_study(file.parent)
    assert (status.state, status.reasons) == ("stale", ["the study's settings have changed"])


def _priors_used(folder):
    return yaml.safe_load((folder / "results" / "fit.yaml").read_text(encoding="utf-8"))["priors"]


@pytest.mark.parametrize("name", ["calibrate", "reactor_calibrate"])
def test_only_a_study_already_run_keeps_the_priors_its_file_does_not_name(tmp_path, name):
    """0.6.0 fitted with the priors unless told not to. A study it ran keeps them,
    also when it is run again; the same file with no run behind it, as one written
    by hand from the documentation, fits without them (#1901)."""
    project = tmp_path / "project"
    shutil.copytree(PROJECT, project)
    for file in project.rglob("decay.yaml"):  # the fixture's model declares no prior
        model = yaml.safe_load(file.read_text(encoding="utf-8"))
        model["reactions"][0]["parameters"]["k"]["prior"] = {"mean": 5.0, "std": 0.1}
        file.write_text(yaml.safe_dump(model), encoding="utf-8")
    old = project / "studies" / name
    assert "use_priors" not in (old / "study.yaml").read_text(encoding="utf-8")
    new = project / "studies" / "written_by_hand"
    new.mkdir()
    for file in old.iterdir():
        if file.is_file() and file.name != "run.yaml":
            shutil.copy(file, new)
    assert load_study(old).use_priors is True
    assert load_study(new).use_priors is False

    assert run_study(old, replace=True).state == "fresh"
    assert run_study(new).state == "fresh"
    assert load_study(old).use_priors is True and _priors_used(old)
    assert load_study(new).use_priors is False and not _priors_used(new)

    (old / "run.yaml").write_text("outcome: [", encoding="utf-8")  # cut short by an older aquakin
    assert load_study(old).use_priors is True
