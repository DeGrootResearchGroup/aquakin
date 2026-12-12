"""Deleting and renaming a study (``aquakin.study.manage``).

The project is the one-tank ASM1 project of ``study_project``, with its study
``short``. A delete moves the folder to the project's ``trash/``; a study with
results moves only with ``discard_results``; a running study, and one another
study names as its source, are refused with the message that says what to do.
"""

import pytest

import aquakin.study as st
from aquakin.__main__ import main
from aquakin.study import TRASH_DIR, StudyError, delete_study, rename_study


@pytest.fixture
def project(short_study):
    return short_study.parents[1]


def _names(project) -> list[str]:
    return [s["name"] for s in st.list_studies(project)]


def _write_study(project, name: str, text: str):
    folder = project / "studies" / name
    folder.mkdir()
    (folder / "study.yaml").write_text(text)
    return folder


def test_a_study_without_results_is_moved_to_the_trash_and_moves_back(project, short_study):
    text = (short_study / "study.yaml").read_text()
    moved = delete_study(short_study)
    assert moved.parent == project / TRASH_DIR and moved.name.startswith("short-")
    assert not short_study.exists() and _names(project) == []
    assert (moved / "study.yaml").read_text() == text  # moved, not rewritten
    moved.rename(short_study)  # what the docs say restores it
    assert _names(project) == ["short"] and st.check_study(short_study).state == "not run"


def test_a_study_with_results_is_deleted_only_with_discard_results(project, short_study):
    st.run_study(short_study)
    with pytest.raises(StudyError) as refused:
        delete_study(short_study)
    assert str(refused.value) == (
        "study short has results; delete it with discard_results=True (it is moved to the "
        "project's trash/ folder, from which it can be moved back), or copy it first with "
        "copy_study"
    )
    assert st.check_study(short_study).state == "fresh"
    # Following the advice: the study and its results go to the trash, and
    # moving them back gives the study as it was, its results still fresh.
    moved = delete_study(short_study, discard_results=True)
    assert _names(project) == [] and st.check_study(moved).has_results
    moved.rename(short_study)
    assert st.check_study(short_study).state == "fresh"


def test_a_frozen_study_needs_discard_results_as_any_study_with_results(short_study):
    st.run_study(short_study)
    st.freeze_study(short_study)
    with pytest.raises(StudyError, match="study short has results; delete it with"):
        delete_study(short_study)
    moved = delete_study(short_study, discard_results=True)
    status = st.check_study(moved)
    assert status.frozen and status.state == "fresh"


def test_two_deletes_of_one_name_within_a_second_get_their_own_folders(project, short_study):
    text = (short_study / "study.yaml").read_text()
    first = delete_study(short_study)
    short_study.mkdir()
    (short_study / "study.yaml").write_text(text)
    second = delete_study(short_study)
    assert first != second and first.is_dir() and second.is_dir()
    assert {first.parent, second.parent} == {project / TRASH_DIR}


def test_a_rename_keeps_the_results_fresh(project, short_study):
    st.run_study(short_study)
    renamed = rename_study(short_study, "base")
    assert renamed == project / "studies" / "base" and not short_study.exists()
    status = st.check_study(renamed)
    assert status.state == "fresh" and status.has_results
    assert _names(project) == ["base"]


@pytest.mark.parametrize(
    "name, message",
    [
        ("2nd", "study name '2nd' must start with a letter or '_' and hold only letters"),
        ("a b", "study name 'a b' must start with a letter"),
        ("../x", r"study name '\.\./x' must start with a letter"),
    ],
)
def test_a_rename_refuses_a_name_no_study_may_have(short_study, name, message):
    with pytest.raises(StudyError, match=message):
        rename_study(short_study, name)
    assert short_study.is_dir()


def test_a_rename_refuses_the_name_of_another_study(project, short_study):
    other = st.copy_study(short_study, "other")
    with pytest.raises(StudyError, match=f"{other} already exists"):
        rename_study(short_study, "other")
    assert _names(project) == ["other", "short"]


@pytest.mark.parametrize("action", ["delete", "rename"])
def test_a_running_study_is_neither_deleted_nor_renamed(short_study, hold_run, action):
    hold_run(short_study)
    with pytest.raises(StudyError) as refused:
        delete_study(short_study) if action == "delete" else rename_study(short_study, "base")
    assert str(refused.value) == (
        f"study short is running; {action} it once the run has ended, or cancel the run first"
    )
    assert short_study.is_dir()


@pytest.mark.parametrize("action", ["delete", "rename"])
def test_a_study_another_names_is_refused_until_that_study_is_changed(project, short_study, action):
    post = _write_study(project, "post", "study:\n  kind: posterior\n  fit: short\n")
    _write_study(project, "judged", "study:\n  kind: evaluate\n  simulation: short\n")
    _write_study(project, "unread", "study: [\n")  # not YAML: names nothing
    _write_study(project, "fit", "study:\n  kind: calibrate\n  fit: short\n")  # no source field

    def act():
        return delete_study(short_study) if action == "delete" else rename_study(short_study, "base")

    with pytest.raises(StudyError) as refused:
        act()
    assert str(refused.value) == (
        f"study short is named by judged (simulation: short), post (fit: short); {action} "
        "or change those studies first"
    )
    (project / "studies" / "judged").rename(project / "elsewhere")
    with pytest.raises(StudyError, match=f"named by post \\(fit: short\\); {action} or change that"):
        act()
    # Following the advice: once the posterior names another study, it goes ahead.
    (post / "study.yaml").write_text("study:\n  kind: posterior\n  fit: other\n")
    assert act().exists() and not short_study.exists()


def test_the_command_line_renames_and_deletes(project, short_study, capsys):
    assert main(["study", "rename", str(short_study), "base"]) == 0
    base = project / "studies" / "base"
    assert capsys.readouterr().out == f"{base}\n"
    assert main(["study", "delete", str(base)]) == 0
    [moved] = (project / TRASH_DIR).iterdir()
    assert capsys.readouterr().out == f"{moved}\n" and not base.exists()


def test_the_command_line_refuses_a_study_with_results_without_its_flag(project, short_study, capsys):
    st.run_study(short_study)
    assert main(["study", "delete", str(short_study)]) == 2
    assert "has results; delete it with discard_results=True" in capsys.readouterr().err
    assert main(["study", "delete", str(short_study), "--discard-results"]) == 0
    assert _names(project) == []


@pytest.mark.parametrize("name", ["on", "no"])
def test_a_study_named_like_a_yaml_1_1_boolean_is_still_named_by_another(project, short_study, name):
    """The reference ``fit: on`` is read as the name ``on`` (YAML 1.2), so the study
    it names is not deleted from under it (#1340)."""
    named = rename_study(short_study, name)
    _write_study(project, "post", f"study:\n  kind: posterior\n  fit: {name}\n")
    with pytest.raises(StudyError, match=f"study {name} is named by post \\(fit: {name}\\)"):
        delete_study(named)
    assert named.is_dir()
