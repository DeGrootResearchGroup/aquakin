"""The repository's labels: ``.github/labels.toml``, ``scripts/_labels.py`` and ``sync_labels.py``.

The file is checked against what reads labels by name (the workflows and the
issue scripts); the plan and the sync run against a fake GitHub that records
its writes.
"""

import json
import re
from pathlib import Path

import pytest
import yaml

from tests.script_repo import load_script

ROOT = Path(__file__).resolve().parents[2]
labels = load_script("_labels")
sync = load_script("sync_labels")


def _groups():
    return {label.name: label.group for label in labels.load()}


# --- the repository's file ---------------------------------------------------------


def test_every_label_the_workflows_read_is_a_declared_pull_request_label():
    """A label ci.yml reads by name and the file does not declare would be deleted by the sync.

    It reads them three ways: ``contains(...labels.*.name, 'x')``, ``label.name == 'x'``
    and ``grep -qx 'x'`` over a label list fetched with ``gh api``.
    """
    text = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    read = set(re.findall(r"(?:labels\.\*\.name, |label\.name == |grep -qx )'([^']+)'", text))
    assert read == {
        "full-ci",
        "skip-heavy",
        "refresh-durations",
        "test-weakening-approved",
        "numbers-changed-approved",
        "untested-fix-approved",
    }
    groups = _groups()
    assert {name: groups.get(name) for name in read} == dict.fromkeys(read, "pull-request")


def test_the_labels_the_issue_scripts_apply_are_declared_in_their_group():
    groups = _groups()
    assert groups[load_script("audit_issues").LABEL] == "report"
    weekly = load_script("weekly_issue")
    assert {groups.get(weekly.label(c)) for c in weekly.CHECKS} == {"report"}
    assert groups[load_script("issue_progress").READY_LABEL] == "status"


def test_dependabot_applies_no_undeclared_label():
    """Left to its defaults it creates ``dependencies`` and one per ecosystem."""
    config = yaml.safe_load((ROOT / ".github" / "dependabot.yml").read_text())
    declared = set(_groups())
    for update in config["updates"]:
        assert "labels" in update and set(update["labels"]) <= declared, update


def test_the_type_labels_are_the_agreed_six_and_nothing_is_named_after_a_review():
    declared = labels.load()
    assert [lb.name for lb in declared if lb.group == "type"] == [
        "bug",
        "enhancement",
        "refactor",
        "documentation",
        "testing",
        "question",
    ]
    assert not [lb.name for lb in declared if re.search(r"review|20\d\d", lb.description, re.I)]


# --- loading -------------------------------------------------------------------------


def _entry(**fields):
    """One ``[[label]]`` table's lines (TOML strings and lists read the same as JSON)."""
    return "".join(f"{key} = {json.dumps(value)}\n" for key, value in fields.items())


def _write(tmp_path, *entries):
    path = tmp_path / "labels.toml"
    path.write_text("\n".join("[[label]]\n" + entry for entry in entries))
    return path


GOOD = _entry(name="bug", group="type", color="d73a4a", description="Broken")


def test_load_reads_each_label_in_file_order(tmp_path):
    path = _write(
        tmp_path,
        GOOD,
        _entry(name="x", group="area", color="c5def5", description="X", replaces=["y"]),
    )
    assert labels.load(path) == [
        labels.Label("bug", "type", "d73a4a", "Broken"),
        labels.Label("x", "area", "c5def5", "X", ("y",)),
    ]


@pytest.mark.parametrize(
    ("entries", "message"),
    [
        ((GOOD, GOOD), "`bug` is declared more than once"),
        ((GOOD.replace('"type"', '"kind"'),), "`bug`: unknown group `kind`"),
        ((GOOD.replace("d73a4a", "D73A4A"),), "colour `D73A4A` is not six lowercase hex digits"),
        ((GOOD.replace('"Broken"', '""'),), "the description must have 1 to 100 characters"),
        (
            (GOOD.replace('"Broken"', '"' + "x" * 101 + '"'),),
            "the description must have 1 to 100 characters",
        ),
        ((GOOD + 'replaces = ["bug"]\n',), "`bug` replaces `bug`, which is declared"),
    ],
)
def test_load_refuses_a_label_github_or_the_sync_could_not_honour(tmp_path, entries, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        labels.load(_write(tmp_path, *entries))


# --- the plan ------------------------------------------------------------------------

DECLARED = [
    labels.Label("bug", "type", "d73a4a", "Broken"),
    labels.Label("refactor", "type", "1d76db", "Tidy", ("srp", "cleanup")),
    labels.Label("area:ui", "area", "c5def5", "Editor"),
]


def test_the_plan_writes_then_moves_then_deletes_and_ignores_colour_case():
    existing = [
        {"name": "bug", "color": "D73A4A", "description": "Broken"},
        {"name": "refactor", "color": "1d76db", "description": None},
        {"name": "srp", "color": "5319e7", "description": "x"},
        {"name": "usability", "color": "fbca04", "description": "y"},
    ]
    assert labels.plan(DECLARED, existing) == [
        labels.Change("create", "area:ui", (("color", "c5def5"), ("description", "Editor"))),
        labels.Change("update", "refactor", (("description", "Tidy"),)),
        labels.Change("move", "srp", target="refactor"),
        labels.Change("delete", "srp"),
        labels.Change("delete", "usability"),
    ]
    matching = [
        {"name": lb.name, "color": lb.color, "description": lb.description} for lb in DECLARED
    ]
    assert labels.plan(DECLARED, matching) == []


def test_each_change_describes_itself_as_a_list_line():
    assert (
        labels.Change("create", "a", (("color", "fff000"),)).describe()
        == "- create `a`: colour `fff000`"
    )
    assert labels.Change("delete", "a").describe() == "- delete `a`"
    assert labels.Change("move", "a", target="b").describe() == (
        "- move `a` to `b` on every issue and pull request carrying it"
    )


def test_an_issue_needs_exactly_one_type_label_unless_a_script_writes_it():
    declared = labels.load()

    def issue(number, *names):
        return {"number": number, "title": f"T{number}", "labels": [{"name": n} for n in names]}

    issues = [
        issue(4, "bug", "area:plant", "parity"),
        issue(3, "enhancement", "refactor"),
        issue(2, "area:ui", "unknown"),
        issue(1, "issue-hygiene"),
        issue(5),
    ]
    assert labels.type_problems(issues, declared) == [
        "- #2 T2: none",
        "- #3 T3: `enhancement`, `refactor`",
        "- #5 T5: none",
    ]


# --- the sync ------------------------------------------------------------------------


class FakeGitHub:
    """GitHub's labels and the items carrying each; every write recorded in ``log``."""

    def __init__(self, existing, carrying=None):
        self.existing = existing
        self.carrying = carrying or {}
        self.log = []

    def pages(self, path):
        assert path == "labels"
        return self.existing

    def labelled(self, name):
        return [{"number": n} for n in self.carrying.get(name, ())]

    def create_label(self, name, **fields):
        self.log.append(("create", name, fields))

    def edit_label(self, name, **fields):
        self.log.append(("edit", name, fields))

    def delete_label(self, name):
        self.log.append(("delete", name))

    def add_label(self, number, label):
        self.log.append(("add", number, label))


@pytest.fixture
def label_file(tmp_path):
    return _write(
        tmp_path,
        GOOD,
        _entry(name="refactor", group="type", color="1d76db", description="Tidy", replaces=["srp"]),
    )


EXISTING = [
    {"name": "bug", "color": "d73a4a", "description": "Old"},
    {"name": "srp", "color": "5319e7", "description": ""},
    {"name": "usability", "color": "fbca04", "description": ""},
]


def test_the_sync_prints_its_plan_and_writes_nothing_without_apply(label_file, capsys):
    github = FakeGitHub(EXISTING)
    assert sync.main(["--repo", "o/r", "--file", str(label_file)], github) == 0
    assert github.log == []
    out = capsys.readouterr().out
    assert out.startswith(
        "- update `bug`: description `Broken`\n- create `refactor`: colour `1d76db`"
    )
    assert out.endswith(
        "- delete `usability`\n\nNothing written; run again with --apply to make these changes.\n"
    )


def test_the_sync_applies_its_plan_in_order_moving_a_replaced_label_before_deleting_it(
    label_file, capsys
):
    github = FakeGitHub(EXISTING, carrying={"srp": [7, 9]})
    assert sync.main(["--repo", "o/r", "--file", str(label_file), "--apply"], github) == 0
    assert github.log == [
        ("edit", "bug", {"description": "Broken"}),
        ("create", "refactor", {"color": "1d76db", "description": "Tidy"}),
        ("add", 7, "refactor"),
        ("add", 9, "refactor"),
        ("delete", "srp"),
        ("delete", "usability"),
    ]
    out = capsys.readouterr().out
    assert "Added `refactor` to 2 carrying `srp`.\n" in out
    assert out.endswith("Done: delete `srp`\nDone: delete `usability`\n")


def test_the_sync_says_when_github_already_matches(label_file, capsys):
    github = FakeGitHub(
        [
            {"name": "bug", "color": "d73a4a", "description": "Broken"},
            {"name": "refactor", "color": "1d76db", "description": "Tidy"},
        ]
    )
    assert sync.main(["--repo", "o/r", "--file", str(label_file), "--apply"], github) == 0
    assert github.log == []
    assert capsys.readouterr().out == "GitHub's labels match the file.\n"
