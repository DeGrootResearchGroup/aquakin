"""The rewritten-fragment check (``scripts/check_changelog_fragments.py``).

Each case commits a change to ``changelog.d/`` on a branch of a throwaway
repository whose ``main`` holds two fragments, and compares the check's verdict
with the one known by inspection.
"""

import pytest

from tests.script_repo import Repo, load_script

ENTRY = "`direct_n2o_emission` works on any plant.\n"
OTHER = "The solver stops at the steady state.\n"


@pytest.fixture(scope="module")
def ccf():
    return load_script("check_changelog_fragments")


def _branch(tmp_path, change, message="change"):
    repo = Repo(tmp_path)
    repo.commit(
        {
            "changelog.d/README.md": "# Changelog fragments\n",
            "changelog.d/742.fixed.md": ENTRY,
            "changelog.d/+solver-stops.changed.md": OTHER,
            "CHANGELOG.md": "# Changelog\n",
        }
    )
    repo.git("checkout", "-q", "-b", "branch")
    repo.commit(change, message)
    return repo


def test_an_overwritten_fragment_is_refused(tmp_path, ccf, monkeypatch, capsys):
    repo = _branch(tmp_path, {"changelog.d/742.fixed.md": "A second fix for #742.\n"})
    monkeypatch.chdir(repo.root)
    assert ccf.rewritten_fragments("main", "branch") == (["changelog.d/742.fixed.md"], [])
    assert ccf.main(["--base", "main", "--head", "branch"]) == 1
    out = capsys.readouterr().out
    assert "changelog.d/742.fixed.md: changes a fragment the merge base already has" in out
    assert "<issue>.<type>.<n>.md" in out


@pytest.mark.parametrize(
    "change",
    [
        pytest.param({"changelog.d/1382.added.md": "A check.\n"}, id="added"),
        pytest.param({"changelog.d/742.fixed.1.md": "A second fix for #742.\n"}, id="numbered"),
        pytest.param(
            {
                "changelog.d/742.fixed.md": None,
                "changelog.d/+solver-stops.changed.md": None,
                "CHANGELOG.md": "# Changelog\n\n## [1.0.0]\n\n- fixed things\n",
            },
            id="release",
        ),
        pytest.param({"changelog.d/README.md": "# Fragments, reworded\n"}, id="readme"),
    ],
)
def test_a_change_that_keeps_every_entry_passes(change, tmp_path, ccf, monkeypatch, capsys):
    repo = _branch(tmp_path, change)
    monkeypatch.chdir(repo.root)
    assert ccf.main(["--base", "main", "--head", "branch"]) == 0
    assert capsys.readouterr().out == "No existing changelog fragment was rewritten.\n"


def test_a_trailer_approves_only_the_fragment_it_names(tmp_path, ccf, monkeypatch, capsys):
    repo = _branch(
        tmp_path,
        {
            "changelog.d/742.fixed.md": "`direct_n2o_emission` works on every plant.\n",
            "changelog.d/+solver-stops.changed.md": "Overwritten.\n",
        },
        "Reword the #742 entry\n\nChangelog-Edit: changelog.d/742.fixed.md\n",
    )
    monkeypatch.chdir(repo.root)
    assert ccf.rewritten_fragments("main", "branch") == (
        ["changelog.d/+solver-stops.changed.md"],
        ["changelog.d/742.fixed.md"],
    )
    assert ccf.main(["--base", "main", "--head", "branch"]) == 1
    out = capsys.readouterr().out
    assert "changelog.d/742.fixed.md: edited, named by a Changelog-Edit trailer" in out


def test_a_trailer_may_name_the_fragment_without_its_folder(tmp_path, ccf, monkeypatch):
    repo = _branch(
        tmp_path,
        {"changelog.d/742.fixed.md": "Reworded.\n"},
        "Reword\n\nChangelog-Edit: 742.fixed.md\n",
    )
    monkeypatch.chdir(repo.root)
    assert ccf.main(["--base", "main", "--head", "branch"]) == 0


def test_a_trailer_in_the_body_text_is_not_one(tmp_path, ccf, monkeypatch):
    """Only a trailer approves: the words in a sentence of the message do not."""
    repo = _branch(
        tmp_path,
        {"changelog.d/742.fixed.md": "Reworded.\n"},
        "Reword\n\nChangelog-Edit: changelog.d/742.fixed.md is what I would write.\n\nMore text.\n",
    )
    monkeypatch.chdir(repo.root)
    assert ccf.main(["--base", "main", "--head", "branch"]) == 1
