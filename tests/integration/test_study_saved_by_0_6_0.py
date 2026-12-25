"""Studies that aquakin 0.6.0 ran and saved are still up to date.

``tests/fixtures/studies_0_6_0`` is a project 0.6.0 wrote: a stirred tank on a
model file of its own (so no change to a shipped model can make it stale) and
one finished study of each kind but ``profile``. Never regenerate it with a
later version: it stands for the files users have.
"""

import shutil

import pytest

from aquakin.study import check_study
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
