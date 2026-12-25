"""Issues kept in step with the pull requests that do their work.

``scripts/_issue_refs.py`` (the reference lines and an issue's checklist),
``check_issue_link.py`` (the ``issue link`` check), ``issue_progress.py``
(ticking on merge) and ``audit_issues.py`` (the weekly report) are tested on
descriptions and issues written here, against a fake GitHub that records what
was written; :class:`GitHub` itself is tested against a stub ``gh``. The
workflow's ``if:`` expressions are evaluated per event.
"""

import json
import os
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml

from tests.github_expressions import evaluate
from tests.script_repo import load_script

ROOT = Path(__file__).resolve().parents[2]
refs = load_script("_issue_refs")
link = load_script("check_issue_link")
progress = load_script("issue_progress")
audit = load_script("audit_issues")
typer = load_script("label_issue_type")


class FakeGitHub:
    """Issues, pull requests and labels held in dicts; every write recorded in ``log``."""

    def __init__(self, issues=(), pulls=(), labels=()):
        self.issues = {i["number"]: dict(i) for i in issues}
        self.pulls = {p["number"]: dict(p) for p in pulls}
        self.labels = list(labels)
        self.log = []

    def issue(self, number):
        return self.issues.get(number)

    def pull(self, number):
        return self.pulls[number]

    def commit_pulls(self, sha):
        return [p for p in self.pulls.values() if sha in (p.get("head_sha"), p.get("merge_commit_sha"))]

    def pages(self, path, limit=None):
        if path == "labels":
            return list(self.labels)
        items = list(self.issues.values()) if path.startswith("issues") else list(self.pulls.values())
        if "state=open" in path:
            items = [i for i in items if i["state"] == "open"]
        out = []
        for item in items:
            if limit is not None and limit(item):
                break
            out.append(item)
        return out

    def labelled(self, name):
        return [i for i in self.issues.values() if name in {lb["name"] for lb in i.get("labels", ())}]

    def edit_issue(self, number, **fields):
        self.issues[number].update(fields)
        self.log.append(("edit", number, fields))

    def comment(self, number, body):
        self.log.append(("comment", number, body))

    def add_label(self, number, label):
        self.log.append(("label", number, label))

    def remove_label(self, number, label):
        self.log.append(("unlabel", number, label))

    def create_issue(self, title, body, labels):
        self.log.append(("create", title, body, labels))
        return 99


def issue(number, body="", state="open", **extra):
    return {"number": number, "title": f"Issue {number}", "body": body, "state": state, **extra}


STEPS = "## Steps\n\n- [x] 1. first (#3)\n- [ ] 2. second\n- [ ] 3. third\n"


# --- the reference lines -------------------------------------------------------


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("Closes #12", refs.Reference("closes", 12)),
        ("fixes #12.", refs.Reference("closes", 12)),
        ("Resolves #7", refs.Reference("closes", 7)),
        ("Part of #34: step 2", refs.Reference("part", 34, (2,))),
        ("Part of #34: steps 3, 5-6 and 9", refs.Reference("part", 34, (3, 5, 6, 9))),
        ("part of #34: Steps 4 (in part).", refs.Reference("part", 34, (4,), in_part=True)),
        ("No issue: a CI configuration change", refs.Reference("none")),
    ],
)
def test_each_form_of_reference_is_read(line, expected):
    parsed = refs.parse_references(f"{line}\n\n## Summary\n\nText.")
    assert parsed.errors == []
    assert parsed.references == [expected]


def test_the_references_stop_at_the_first_blank_line_or_heading():
    body = "<!-- a hint\nover lines -->\n\nCloses #1\nPart of #2: step 1\n## Summary\nCloses #3"
    assert [r.issue for r in refs.parse_references(body).references] == [1, 2]
    assert [r.issue for r in refs.parse_references("Closes #1\n\nCloses #3").references] == [1]


def test_the_pull_request_template_needs_its_placeholder_replaced():
    """The template's first line is a placeholder: left as it is, the check refuses it."""
    template = (ROOT / ".github" / "pull_request_template.md").read_text()
    assert refs.reference_lines(template) == ["Closes #N"]
    assert "'Closes #N' is not a reference" in refs.parse_references(template).errors[0]


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("", "names no issue"),
        ("## Summary\n\nCloses #3", "names no issue"),
        ("Closes #12, closes #13", "is not a reference"),
        ("Closes #12\nThis fixes the thing.", "'This fixes the thing.' is not a reference"),
        ("Part of #34", "names no steps"),
        ("Part of #34: the parser", "after the colon"),
        ("Part of #34: steps 5-3", "range runs upwards"),
        ("Part of #34: step 0", "numbered from 1"),
        ("No issue:", "gives no reason"),
        ("Closes #3\nPart of #3: step 1", "#3 is named more than once"),
        ("Closes #3\nNo issue: tidying", "cannot stand beside"),
    ],
)
def test_a_malformed_reference_is_refused_with_its_reason(body, message):
    errors = refs.parse_references(body).errors
    assert len(errors) == 1
    assert message in errors[0]


# --- an issue's checklist --------------------------------------------------------


def test_the_checklist_numbers_every_checkbox_outside_code_blocks():
    body = (
        "Intro\n- [ ] 1. top\n  - [X] nested\n```markdown\n- [ ] in a code block\n```\n"
        "1. [ ] ordered\n* [x] starred\n- not a step [ ]\n"
    )
    steps = refs.checklist(body)
    assert [(s.number, s.ticked, s.text) for s in steps] == [
        (1, False, "1. top"),
        (2, True, "nested"),
        (3, False, "ordered"),
        (4, True, "starred"),
    ]
    assert refs.remaining(steps) == "1, 3"
    assert refs.remaining(steps[1:2]) == "none"
    assert refs.checklist(None) == []


def test_tick_marks_the_named_steps_and_notes_the_pull_request_once():
    body = "Top\r\n- [ ] 1. a\r\n- [x] 2. b\r\n- [ ] 3. c (#40)  \r\n- [ ] 4. d\r\n"
    ticked = refs.tick(body, [2, 3, 9], pr=40)
    assert ticked == "Top\r\n- [ ] 1. a\r\n- [x] 2. b (#40)\r\n- [x] 3. c (#40)\r\n- [ ] 4. d\r\n"
    assert refs.tick(ticked, [2, 3], pr=40) == ticked
    assert refs.tick("- [ ] 1. a", [1], pr=4) == "- [x] 1. a (#4)"


# --- the issue link check ------------------------------------------------------------


def _problems(body, *issues):
    return link.problems(body, FakeGitHub(issues))


def test_a_reference_to_a_open_issue_or_to_no_issue_passes():
    assert _problems("Closes #5", issue(5)) == []
    assert _problems("Part of #5: step 2", issue(5, STEPS)) == []
    assert _problems("Part of #5: steps 2-3 (in part)", issue(5, STEPS)) == []
    assert _problems("No issue: CI only") == []


@pytest.mark.parametrize(
    ("body", "issue_", "message"),
    [
        ("Closes #5", None, "#5 does not exist"),
        ("Closes #5", issue(5, pull_request={}), "#5 is a pull request"),
        ("Closes #5", issue(5, state="closed"), "already closed"),
        ("Part of #5: step 2", issue(5, state="closed"), "already closed"),
        ("Part of #5: step 1", issue(5, "## Item 1\n## Item 2"), "#5 has no checklist"),
        ("Part of #5: step 4", issue(5, STEPS), "#5 has no step 4: its steps are 1-3"),
        ("Part of #5: step 1", issue(5, STEPS), "Step 1 of #5 is already ticked: 1. first (#3)"),
        ("Part of #5: steps 2-3", issue(5, STEPS), "write `Closes #5` instead"),
    ],
)
def test_a_reference_that_disagrees_with_the_issue_is_refused(body, issue_, message):
    found = _problems(body, *([issue_] if issue_ else []))
    assert len(found) == 1
    assert message in found[0]


def test_the_last_steps_worked_on_in_part_need_no_closes():
    assert _problems("Part of #5: steps 2-3 (in part)", issue(5, STEPS)) == []


def test_the_check_reads_the_pull_requests_description_and_says_what_it_will_do(capsys):
    body = "Closes #5\nPart of #6: step 2\nPart of #7: step 3 (in part)\n\n## Summary"
    github = FakeGitHub([issue(5), issue(6, STEPS), issue(7, STEPS)], [{"number": 9, "body": body}])
    assert link.main(["--repo", "o/r", "--pr", "9"], github) == 0
    assert capsys.readouterr().out.splitlines() == [
        "Closes #5 when it merges.",
        "Finishes step(s) 2 of #6 (unticked now: 2, 3).",
        "Works on step(s) 3 of #7 (unticked now: 2, 3).",
    ]


def test_the_check_reads_a_description_file_and_lists_every_problem(tmp_path, capsys):
    path = tmp_path / "description.md"
    path.write_text("Closes #5\nPart of #6\n")
    assert link.main(["--repo", "o/r", "--body-file", str(path)], FakeGitHub([issue(5, state="closed")])) == 1
    out = capsys.readouterr().out
    assert "- 'Part of #6' names no steps" in out
    assert "- #5 is already closed" in out
    assert "this check runs again on the edit" in out
    path.write_text("No issue: a typo\n")
    assert link.main(["--repo", "o/r", "--body-file", str(path)], FakeGitHub()) == 0
    assert capsys.readouterr().out == "Tracked by no issue.\n"


def test_a_pull_request_dependabot_opens_needs_no_reference(capsys):
    """Dependabot cannot write the references; a person still needs them."""
    bot = {"number": 9, "body": "Bumps actions/checkout from 4 to 5.", "user": {"login": "dependabot[bot]"}}
    person = {**bot, "number": 10, "user": {"login": "someone"}}
    assert link.main(["--repo", "o/r", "--pr", "9"], FakeGitHub(pulls=[bot])) == 0
    assert capsys.readouterr().out == "Opened by Dependabot, which writes no issue references.\n"
    assert link.main(["--repo", "o/r", "--pr", "10"], FakeGitHub(pulls=[person])) == 1

# --- ticking on merge ----------------------------------------------------------------


def _merge(body, github, merged=True, number=40):
    """Push commit ``c0``: the merge commit of pull request ``number`` (unless
    ``merged`` is false). Listed before it are pull requests that only contain
    ``c0``, one merged earlier (39) and one open (41): neither is the merge."""
    for other, merged_at in ((39, "2026-12-04T00:00:00Z"), (41, None)):
        github.pulls[other] = {
            "number": other,
            "merged_at": merged_at,
            "merge_commit_sha": f"m{other}",
            "head_sha": "c0",
            "body": "Part of #5: step 3",
        }
    github.pulls[number] = {
        "number": number,
        "merged_at": "2026-12-05T00:00:00Z" if merged else None,
        "merge_commit_sha": "c0",
        "body": body,
    }
    return progress.main(["--repo", "o/r", "--sha", "c0"], github)


def test_a_merge_ticks_its_steps_and_comments_what_remains(capsys):
    github = FakeGitHub([issue(5, STEPS)])
    assert _merge("Part of #5: step 2\n\nText", github) == 0
    assert github.issues[5]["body"] == STEPS.replace("- [ ] 2. second", "- [x] 2. second (#40)")
    assert github.log[1:] == [("comment", 5, "#40 merged: step(s) 2 ticked. Remaining: 3.")]
    assert "Remaining: 3." in capsys.readouterr().out


LAST_STEP = STEPS.replace("- [ ] 3.", "- [x] 3.")


def test_the_merge_that_ticks_the_last_step_closes_the_issue():
    github = FakeGitHub([issue(5, LAST_STEP)])
    _merge("Part of #5: step 2", github)
    assert github.log[1] == ("edit", 5, {"state": "closed", "state_reason": "completed"})
    comment = github.log[2][2]
    assert "Remaining: none. Every step is ticked, so this issue is closed." in comment
    assert len(github.log) == 3


@pytest.mark.parametrize(
    ("reference", "body", "said"),
    [
        ("steps 2, 7", LAST_STEP, "The issue has no step 7: check its checklist. Remaining: none."),
        ("step 7", LAST_STEP.replace("[ ]", "[x]"), "The issue has no step 7: check its checklist. Remaining: none."),
        ("step 2 (in part)", LAST_STEP.replace("[ ]", "[x]"), "left unticked. Remaining: none."),
        ("step 2", LAST_STEP + "\nBefore release:\n- [ ] ask the users\n", "Remaining: 4."),
    ],
)
def test_an_issue_stays_open_when_a_box_is_unticked_or_the_reference_disagrees_with_it(reference, body, said):
    github = FakeGitHub([issue(5, body)])
    _merge(f"Part of #5: {reference}", github)
    assert github.issues[5]["state"] == "open"
    assert github.log[-1][2].endswith(said)


@pytest.mark.parametrize(
    ("meanwhile", "state"),
    [
        (lambda body: body.replace("- [ ] 3.", "- [x] 3."), "closed"),
        (lambda body: STEPS.replace("- [ ] 3.", "- [x] 3."), "open"),
        (lambda body: body.replace("- [ ] 3.", "- [x] 3.") + "- [ ] 4. fourth\n", "open"),
    ],
    ids=["the last step is ticked", "the tick is lost", "a step is added"],
)
def test_the_issue_is_closed_on_its_description_as_it_is_after_the_tick(meanwhile, state):
    """Someone else edits the issue between the tick and the decision."""

    class Racing(FakeGitHub):
        def edit_issue(self, number, **fields):
            super().edit_issue(number, **fields)
            if "body" in fields:
                self.issues[number]["body"] = meanwhile(self.issues[number]["body"])

    github = Racing([issue(5, STEPS)])
    _merge("Part of #5: step 2", github)
    assert github.issues[5]["state"] == state


def test_work_in_part_ticks_nothing():
    github = FakeGitHub([issue(5, STEPS)])
    _merge("Part of #5: step 2 (in part)", github)
    assert github.issues[5]["body"] == STEPS
    assert github.log == [("comment", 5, "#40 merged: worked on step(s) 2, left unticked. Remaining: 2, 3.")]


@pytest.mark.parametrize(
    ("body", "merged", "issues", "message"),
    [
        ("Part of #5: step 2", False, [issue(5, STEPS)], "c0 merged no pull request"),
        ("Closes #5", True, [issue(5)], "No `Part of` reference"),
        ("Part of #5: step 2", True, [issue(5, STEPS, state="closed")], "#5 is not an open issue"),
        ("Part of #5: step 2", True, [], "#5 is not an open issue"),
    ],
)
def test_a_merge_with_nothing_to_record_writes_nothing(capsys, body, merged, issues, message):
    github = FakeGitHub(issues)
    assert _merge(body, github, merged=merged) == 0
    assert github.log == []
    assert message in capsys.readouterr().out


# --- the weekly audit ------------------------------------------------------------------

NOW = datetime(2026, 12, 5, tzinfo=UTC)


def _open(number, body="", updated="2026-12-01T00:00:00Z", labels=(), **extra):
    return issue(
        number,
        body,
        created_at="2026-11-01T00:00:00Z",
        updated_at=updated,
        labels=[{"name": n} for n in labels],
        **extra,
    )


def _pull(number, body, merged=True, updated="2026-12-02T00:00:00Z"):
    return {"number": number, "body": body, "merged_at": "x" if merged else None, "updated_at": updated}


def test_the_audit_lists_each_kind_of_disagreement():
    issues = [
        _open(1, "- [x] a\n- [X] b"),
        _open(2, "## Item 1"),
        _open(3, STEPS),
        _open(4, "", updated="2026-10-01T00:00:00Z"),
        _open(5, "## Item"),
    ]
    pulls = [
        _pull(10, "Summary first.\n\nThis is part of #2."),
        _pull(11, "Part of #3: steps 1-2\n\nText"),
        _pull(12, "Part of #3: step 3 (in part)"),
        _pull(13, "Part of #5: step 1", merged=False),
    ]
    sections = audit.findings(issues, pulls, NOW, days=30)
    assert sections == {
        "Every step ticked": ["- #1 Issue 1: close it, or add the step that is left"],
        "Merged work, no checklist": ["- #2 Issue 2: #10 merged as part of it; what is left?"],
        "Finished but unticked": ["- #3 step 2: #11 said it finished it"],
        "Quiet for 30 days or more": ["- #4 Issue 4 (65 days)"],
    }
    text = audit.report(sections, NOW)
    assert text.startswith("Rewritten by the weekly issue audit (`scripts/audit_issues.py`) on 2026-12-05.")
    assert "\n## Finished but unticked (1)\n\n- #3 step 2" in text
    assert audit.report({"Quiet": []}, NOW).endswith("## Quiet (0)\n\nNone.\n")


def test_the_audit_rewrites_the_hygiene_issue_and_reads_only_recent_pull_requests(capsys):
    """A pull request last updated before the oldest open issue was opened is not
    read: #11's claim on step 1 would otherwise be listed as unticked."""
    github = FakeGitHub(
        [
            _open(1, "- [ ] a\n- [x] b"),
            _open(2, "- [x] a"),
            _open(8, "old report", labels=["issue-hygiene"]),
            _open(9, pull_request={}),
        ],
        [
            _pull(10, "Part of #1: step 1 (in part)"),
            _pull(11, "Part of #1: step 1", updated="2026-10-30T00:00:00Z"),
        ],
    )
    assert audit.main(["--repo", "o/r", "--write"], github, now=NOW) == 0
    [(kind, number, fields)] = github.log
    assert (kind, number) == ("edit", 8)
    assert "## Every step ticked (1)\n\n- #2 Issue 2: close it" in fields["body"]
    assert "## Finished but unticked (0)" in fields["body"]
    assert "#8" not in fields["body"] and "#9" not in fields["body"]
    assert capsys.readouterr().out == "Updated #8.\n"


def test_the_audit_opens_the_hygiene_issue_once_or_only_prints(capsys):
    github = FakeGitHub([_open(1)])
    audit.main(["--repo", "o/r", "--write"], github, now=NOW)
    [(kind, title, _body, labels)] = github.log
    assert (kind, title, labels) == ("create", "Issue hygiene", ["issue-hygiene"])
    assert capsys.readouterr().out == "Opened #99.\n"
    github.log.clear()
    audit.main(["--repo", "o/r"], github, now=NOW)
    assert github.log == []
    assert "## Every step ticked (0)" in capsys.readouterr().out


def test_the_audit_lists_issues_without_one_type_label_and_labels_that_differ_from_the_file(capsys):
    """Every label the file declares exists on GitHub except ``testing`` (to create);
    ``june-review`` is a label GitHub has and the file does not (to delete)."""
    declared = audit._labels.load()
    existing = [{"name": lb.name, "color": lb.color, "description": lb.description} for lb in declared]
    existing = [lb for lb in existing if lb["name"] != "testing"] + [{"name": "june-review", "color": "5319e7"}]
    github = FakeGitHub(
        [
            _open(1, labels=["bug"]),
            _open(2, labels=["june-review", "area:plant"]),
            _open(3, labels=["bug", "enhancement"]),
            _open(4, labels=["weekly-scripts"]),
        ],
        labels=existing,
    )
    assert audit.main(["--repo", "o/r"], github, now=NOW) == 0
    text = capsys.readouterr().out
    assert "## Not exactly one type label (2)\n\n- #2 Issue 2: none\n- #3 Issue 3: `bug`, `enhancement`\n" in text
    assert f"## {audit.LABELS_SECTION} (2)\n\n- create `testing`: colour `0e8a16`" in text
    assert text.endswith("\n- delete `june-review`\n\n")


def _finished(issues, pulls=(), closed=()):
    """The non-empty sections of :func:`audit.finished_findings`, ``closed`` being issues no longer open."""
    github = FakeGitHub([*issues, *closed])
    listed = github.pages("issues?state=open")
    reported = [i for i in listed if "pull_request" not in i]
    return {k: v for k, v in audit.finished_findings(listed, reported, list(pulls), github).items() if v}


IN_PART = "Worked on in part, no open pull request"
EPIC = "Epic items whose issue is closed"
REPORTS = "Reports that are finished or replaced"

#: #1630's checklist and #268's items as they stood on 23 December 2026, before the owner closed them.
VALIDATE_MODELS = """## Steps
- [x] 6. The four precipitation models (#1661)
- [ ] 7. Strengthen the single-test models: wats_sewer, ozone_bromate, uv_h2o2 and the N2O models
- [x] 8. A check that refuses a shipped model with no validation test (#1748)
"""
PARITY_EPIC = """**P1 — important; adopt anyway but feel the pain**
- [x] #281 — GHG / N₂O / cost reporting + scenario comparison & standardized reports
- [ ] #282 — Influent toolchain depth (P/S/metals fractionation, data reconciliation)
- [ ] #283 — Interoperability & integrated-urban: FMI/FMU export, Petersen-matrix editor
"""
CI_HEALTH = "- **#1702** (new): `pre-merge smoke` came within 20% of its limit.\n- `mutation testing`, #1534: fixed."


def test_the_audit_finds_the_validation_issue_whose_last_step_was_only_ever_worked_on_in_part():
    """#1630: every pull request of its last step said ``(in part)``."""
    pulls = [_pull(n, "Part of #1630: step 2 (in part)") for n in (1770, 1772, 1775)]
    assert _finished([_open(1630, VALIDATE_MODELS)], pulls) == {
        IN_PART: [
            "- #1630 step 2: #1770, #1772, #1775 worked on it in part, "
            "and no open pull request names it; tick it, or say what is left"
        ]
    }


@pytest.mark.parametrize(
    ("body", "listed"),
    [
        ("Part of #3: step 2 (in part)", False),
        ("Part of #3: step 2", False),
        ("Closes #3", False),
        ("Part of #3: step 3 (in part)", True),
        ("Part of #4: step 2", True),
    ],
)
def test_a_step_worked_on_in_part_is_not_listed_while_an_open_pull_request_names_it(body, listed):
    issues = [_open(3, STEPS), {**_open(20, body), "pull_request": {}}]
    found = _finished(issues, [_pull(12, "Part of #3: steps 1-2 (in part)")])
    assert bool(found) == listed
    if listed:
        assert [line.split(":")[0] for line in found[IN_PART]] == ["- #3 step 2"]


def test_a_step_is_not_listed_twice_or_for_a_pull_request_that_never_merged():
    in_part, finishing = _pull(12, "Part of #3: step 2 (in part)"), _pull(13, "Part of #3: step 2")
    assert _finished([_open(3, STEPS)], [in_part, finishing]) == {}
    assert _finished([_open(3, STEPS)], [_pull(12, in_part["body"], merged=False)]) == {}


def test_the_audit_finds_the_epic_item_whose_issue_was_closed_as_not_planned():
    """#268: #283 was closed as not planned; #282 is still open."""
    closed = [issue(283, state="closed", state_reason="not_planned")]
    assert _finished([_open(268, PARITY_EPIC), _open(282)], closed=closed) == {
        EPIC: ["- #268 item 3: #283 is closed as not planned; tick the item, or take it off the list"]
    }


@pytest.mark.parametrize(
    ("item", "listed"),
    [
        ("- [ ] #7", True),
        ("- [ ] 1. **#7** the parser", True),
        ("- [x] #7 the parser", False),
        ("- [ ] 1. Add the entries as #7's pull requests merge", False),
        ("- [ ] #70 does not exist", False),
    ],
)
def test_only_an_unticked_item_that_starts_with_a_closed_issue_is_listed(item, listed):
    found = _finished([_open(1, item)], closed=[issue(7, state="closed", state_reason="completed")])
    assert found == (
        {EPIC: ["- #1 item 1: #7 is closed; tick the item, or take it off the list"]} if listed else {}
    )


def test_the_audit_finds_the_report_whose_problems_are_all_fixed():
    """#1703: the newest CI health report, open after #1702, the last issue it names, was closed."""
    report = {**_open(1703, CI_HEALTH), "title": "CI health: week of 2026-12-15"}
    fixed = [issue(n, state="closed") for n in (1534, 1702)]
    assert _finished([report], closed=fixed) == {
        REPORTS: ["- #1703 CI health: week of 2026-12-15: every issue it names is closed; close it"]
    }
    assert _finished([report, _open(1702)], closed=fixed[:1]) == {}
    assert _finished([{**report, "body": "Nothing needs attention (see #1703)."}]) == {}
    assert _finished([{**report, "title": "Benchmarks drift after 2026-12-15 on Linux"}], closed=fixed) == {}


def test_a_report_is_listed_once_a_newer_one_of_its_kind_is_open():
    def dated(number, title):
        return {**_open(number, "#1 is open"), "title": title}

    issues = [
        _open(1),
        dated(1703, "CI health: week of 2026-12-15"),
        dated(1800, "CI health: week of 2026-12-22"),
        dated(1810, "Benchmark drift (2026-12-23)"),
    ]
    assert _finished(issues) == {
        REPORTS: [
            "- #1703 CI health: week of 2026-12-15: #1800 is a newer report of the same kind; close it"
        ]
    }


@pytest.mark.parametrize("kind", ["Rule audit", "Parallel-path drift"])
def test_a_monthly_audit_is_replaced_by_the_next_month_in_time_order(kind):
    """``January 2027`` sorts before ``December 2026`` as text; a lower issue
    number shows the date decides."""
    issues = [
        {**_open(1900), "title": f"{kind}: December 2026"},
        {**_open(1850), "title": f"{kind}: January 2027"},
        {**_open(1424), "title": "Epic: process-engineer usability (June 2026 review)"},
    ]
    assert _finished(issues) == {
        REPORTS: [
            f"- #1900 {kind}: December 2026: #1850 is a newer report of the same kind; "
            "close it, or say what is left of it"
        ]
    }


def test_a_monthly_audit_is_not_finished_because_the_work_it_cites_is():
    """As #1017 did, it names merged pull requests and closed issues as evidence."""
    audit_ = {**_open(1017, "- *Evidence:* #798, fixed by #816."), "title": "Rule audit: November 2026"}
    assert _finished([audit_], closed=[issue(n, state="closed") for n in (798, 816)]) == {}


def test_a_report_with_steps_left_is_not_replaced():
    """#1423 became the checklist of its own fixes."""
    newer = {**_open(1900), "title": "Parallel-path drift: December 2026"}
    older = {**_open(1423, "- [x] 1. a\n- [ ] 2. b"), "title": "Parallel-path drift: November 2026"}
    assert _finished([newer, older]) == {}
    assert list(_finished([newer, {**older, "body": "- [x] 1. a"}])) == [REPORTS]


def _hygiene(state, *issues):
    """A GitHub whose labels match the file, with ``issues`` and a hygiene issue in ``state`` (or none)."""
    declared = audit._labels.load()
    existing = [{"name": lb.name, "color": lb.color, "description": lb.description} for lb in declared]
    reports = [_open(8, "old", labels=["issue-hygiene"], state=state)] if state else []
    return FakeGitHub([*reports, *issues], labels=existing)


CLEAN = _open(1, "- [ ] a", labels=["bug"])
FINISHED = _open(1, "- [x] a", labels=["bug"])


@pytest.mark.parametrize(
    ("state", "found", "fields", "message"),
    [
        ("open", FINISHED, {}, "Updated #8."),
        ("closed", FINISHED, {"state": "open"}, "Reopened #8."),
        ("open", CLEAN, {"state": "closed"}, "Closed #8: nothing to report."),
        ("closed", CLEAN, None, "Nothing to report; #8 stays closed."),
        (None, CLEAN, None, "Nothing to report."),
    ],
)
def test_the_hygiene_issue_is_open_only_while_there_is_something_to_report(capsys, state, found, fields, message):
    github = _hygiene(state, found)
    assert audit.main(["--repo", "o/r", "--write"], github, now=NOW) == 0
    assert capsys.readouterr().out == message + "\n"
    if fields is None:
        assert github.log == []
        return
    [(kind, number, written)] = github.log
    assert (kind, number) == ("edit", 8)
    assert written.pop("body").startswith("Rewritten by the weekly issue audit")
    assert written == fields


def test_the_open_hygiene_issue_is_rewritten_before_a_closed_one_is_reopened():
    github = _hygiene("open", FINISHED, _open(12, labels=["issue-hygiene"], state="closed"))
    audit.main(["--repo", "o/r", "--write"], github, now=NOW)
    assert [entry[1] for entry in github.log] == [8]


# --- the needs-type mark ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("labels", "write", "message"),
    [
        ([], ("label", 5, "needs-type"), "Added `needs-type` to #5."),
        (["area:ui"], ("label", 5, "needs-type"), "Added `needs-type` to #5."),
        (["bug", "refactor"], ("label", 5, "needs-type"), "Added `needs-type` to #5."),
        (["bug", "needs-type"], ("unlabel", 5, "needs-type"), "Removed `needs-type` from #5."),
        (["bug"], None, "#5 already needs no `needs-type`."),
        (["needs-type"], None, "#5 already carries `needs-type`."),
        (["weekly-scripts"], None, "#5 already needs no `needs-type`."),
    ],
)
def test_an_open_issue_is_marked_needs_type_until_it_has_exactly_one_type(capsys, labels, write, message):
    github = FakeGitHub([_open(5, labels=labels)])
    assert typer.main(["--repo", "o/r", "--issue", "5"], github) == 0
    assert github.log == ([write] if write else [])
    assert capsys.readouterr().out == message + "\n"


@pytest.mark.parametrize("item", [_open(5, state="closed"), _open(5, pull_request={})])
def test_a_closed_issue_or_a_pull_request_is_left_alone(capsys, item):
    github = FakeGitHub([item])
    assert typer.main(["--repo", "o/r", "--issue", "5"], github) == 0
    assert github.log == []
    assert capsys.readouterr().out == "#5 is not an open issue; nothing to do.\n"


def test_the_needs_type_mark_is_a_declared_status_label():
    groups = {label.name: label.group for label in audit._labels.load()}
    assert groups[typer.LABEL] == "status"


# --- the gh api wrapper ------------------------------------------------------------------


@pytest.fixture
def gh(tmp_path, monkeypatch):
    """A stub ``gh`` on ``PATH`` that logs its arguments and stdin and answers from ``answers``."""
    answers = tmp_path / "answers"
    answers.mkdir()
    script = tmp_path / "bin" / "gh"
    script.parent.mkdir()
    script.write_text(
        "#!/bin/sh\n"
        f'echo "$@" >> {tmp_path}/calls\n'
        f"cat >> {tmp_path}/stdin\n"
        'for a in "$@"; do last="$a"; done\n'
        'case "$last" in -) for a in "$@"; do case "$a" in repos/*) last="$a";; esac; done;; esac\n'
        f'f="{answers}/$(echo "$last" | tr "/?&=" "____")"\n'
        '[ -f "$f.404" ] && { echo "gh: Not Found (HTTP 404)" >&2; exit 1; }\n'
        '[ -f "$f.fail" ] && { echo "gh: Server Error (HTTP 500)" >&2; exit 1; }\n'
        '[ -f "$f" ] && cat "$f"\n'
        "exit 0\n"
    )
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{script.parent}{os.pathsep}{os.environ['PATH']}")

    def answer(path, text=None, suffix=""):
        name = path.replace("/", "_").replace("?", "_").replace("&", "_").replace("=", "_")
        (answers / f"{name}{suffix}").write_text(text or "")

    def calls():
        return (tmp_path / "calls").read_text().splitlines()

    def stdin():
        return (tmp_path / "stdin").read_text()

    return answer, calls, stdin


def test_github_reads_an_issue_and_a_missing_one_as_none(gh):
    answer, calls, _ = gh
    answer("repos/o/r/issues/5", '{"number": 5}')
    answer("repos/o/r/issues/6", suffix=".404")
    github = refs.GitHub("o/r")
    assert github.issue(5) == {"number": 5}
    assert github.issue(6) is None
    answer("repos/o/r/commits/c0/pulls", '[{"number": 40}]')
    assert github.commit_pulls("c0") == [{"number": 40}]
    assert calls()[0] == "api -X GET repos/o/r/issues/5"
    assert calls()[-1] == "api -X GET repos/o/r/commits/c0/pulls"


def test_github_raises_on_any_other_failure(gh):
    answer, _, _ = gh
    answer("repos/o/r/pulls/5", suffix=".fail")
    with pytest.raises(RuntimeError, match="HTTP 500"):
        refs.GitHub("o/r").pull(5)


def test_github_pages_a_listing_until_a_short_page_or_the_limit(gh):
    answer, calls, _ = gh
    first = [{"n": i} for i in range(100)]
    answer("repos/o/r/issues?state=open&per_page=100&page=1", json.dumps(first))
    answer("repos/o/r/issues?state=open&per_page=100&page=2", json.dumps([{"n": 100}]))
    github = refs.GitHub("o/r")
    assert len(github.pages("issues?state=open")) == 101
    answer("repos/o/r/pulls?per_page=100&page=1", json.dumps([{"n": 1}, {"n": 2}]))
    assert github.pages("pulls", limit=lambda p: p["n"] == 2) == [{"n": 1}]
    assert calls()[-1] == "api -X GET repos/o/r/pulls?per_page=100&page=1"


def test_github_lists_a_commits_runs_and_a_runs_jobs(gh):
    answer, _, _ = gh
    runs = "repos/o/r/actions/workflows/ci.yml/runs?head_sha=c0&event=pull_request&per_page=100"
    answer(runs, '{"total_count": 1, "workflow_runs": [{"id": 4}]}')
    answer("repos/o/r/actions/runs/4/jobs?per_page=100", '{"total_count": 1, "jobs": [{"name": "docs"}]}')
    github = refs.GitHub("o/r")
    assert github.workflow_runs("ci.yml", "c0", "pull_request") == [{"id": 4}]
    assert github.run_jobs(4) == [{"name": "docs"}]


def test_github_writes_send_their_payload_on_stdin(gh):
    answer, calls, stdin = gh
    answer("repos/o/r/issues", '{"number": 12}')
    github = refs.GitHub("o/r")
    github.edit_issue(5, body="new")
    github.comment(5, "done")
    github.add_label(5, "needs-type")
    assert github.create_issue("T", "B", ["l"]) == 12
    assert calls() == [
        "api -X PATCH repos/o/r/issues/5 --input -",
        "api -X POST repos/o/r/issues/5/comments --input -",
        "api -X POST repos/o/r/issues/5/labels --input -",
        "api -X POST repos/o/r/issues --input -",
    ]
    assert stdin() == (
        '{"body": "new"}{"body": "done"}{"labels": ["needs-type"]}'
        '{"title": "T", "body": "B", "labels": ["l"]}'
    )


def test_github_label_calls_quote_the_name_and_send_their_fields(gh):
    answer, calls, stdin = gh
    answer("repos/o/r/issues?state=all&labels=area%3Aui&per_page=100&page=1", '[{"number": 4}]')
    github = refs.GitHub("o/r")
    github.create_label("area:ui", color="c5def5", description="d")
    github.edit_label("good first issue", color="7057ff")
    github.delete_label("area:ui")
    github.remove_label(5, "needs-type")
    assert github.labelled("area:ui") == [{"number": 4}]
    assert calls() == [
        "api -X POST repos/o/r/labels --input -",
        "api -X PATCH repos/o/r/labels/good%20first%20issue --input -",
        "api -X DELETE repos/o/r/labels/area%3Aui",
        "api -X DELETE repos/o/r/issues/5/labels/needs-type",
        "api -X GET repos/o/r/issues?state=all&labels=area%3Aui&per_page=100&page=1",
    ]
    sent = [{"name": "area:ui", "color": "c5def5", "description": "d"}, {"color": "7057ff"}]
    assert stdin() == "".join(json.dumps(payload) for payload in sent)


# --- the workflow and the issue template ---------------------------------------------------

WORKFLOW = yaml.safe_load((ROOT / ".github" / "workflows" / "issues.yml").read_text())


def _runs(job, event, **context):
    return bool(evaluate(WORKFLOW["jobs"][job]["if"], {"github.event_name": event, **context}))


def test_the_check_runs_on_every_pull_request_change_and_reports_in_the_merge_queue():
    """A required check that skips on ``merge_group`` reports nothing, and the
    queue waits forever; ``edited`` re-runs it when the description is fixed."""
    assert set(WORKFLOW[True]["pull_request"]["types"]) >= {"opened", "edited", "synchronize"}
    assert WORKFLOW[True]["merge_group"] == {"types": ["checks_requested"]}
    assert WORKFLOW["jobs"]["issue-link"]["name"] == "issue link"
    assert _runs("issue-link", "pull_request")
    assert _runs("issue-link", "merge_group")
    assert not _runs("issue-link", "push")
    steps = WORKFLOW["jobs"]["issue-link"]["steps"]
    queue = {"github.event_name": "merge_group"}
    assert [s.get("name") for s in steps if evaluate(s.get("if", "true"), queue)] == [
        "Nothing to check in the merge queue"
    ]


def test_no_run_of_the_required_check_cancels_another():
    """GitHub reads a required check from the commit's newest check suite. A push
    and a description edit start two runs in the same second, and a concurrency
    group may cancel the newer one, which blocks the pull request beside a green
    run. A group without ``cancel-in-progress`` still cancels a waiting run."""
    assert "concurrency" not in WORKFLOW
    assert "concurrency" not in WORKFLOW["jobs"]["issue-link"]


def test_progress_runs_only_on_a_merge_and_never_runs_the_pull_requests_code():
    """A merge is seen as its commit reaching ``main``, so the job runs on that
    push and checks out the pushed commit: never a pull request's own code. Not
    on ``pull_request_target``, which GitHub blocks on a public repository unless
    an Actions policy allows it (the first merge's run never started)."""
    assert WORKFLOW[True]["push"] == {"branches": ["main"]}
    assert "pull_request_target" not in WORKFLOW[True]
    assert _runs("issue-progress", "push")
    assert not _runs("issue-progress", "pull_request")
    assert not _runs("issue-progress", "merge_group")
    # The checkout takes no ``with:``, so no ``ref`` points it at other code; its
    # version is Dependabot's to bump (.github/dependabot.yml).
    checkout = WORKFLOW["jobs"]["issue-progress"]["steps"][0]
    assert set(checkout) == {"uses"} and checkout["uses"].startswith("actions/checkout@")
    assert WORKFLOW["jobs"]["issue-progress"]["permissions"] == {
        "contents": "read",
        "issues": "write",
        "pull-requests": "read",
    }


def test_merges_are_recorded_one_at_a_time_and_none_is_dropped():
    """Without ``queue: max`` a group cancels its pending run when a third arrives."""
    assert WORKFLOW["jobs"]["issue-progress"]["concurrency"] == {"group": "issue-progress", "queue": "max"}


def test_the_audit_runs_weekly_and_on_demand_only():
    assert _runs("issue-audit", "schedule")
    assert _runs("issue-audit", "workflow_dispatch")
    assert not _runs("issue-audit", "pull_request")
    assert not _runs("issue-audit", "push")
    assert WORKFLOW["permissions"] == {}


def test_the_type_mark_runs_on_each_label_change_of_an_issue_and_no_other_job_does():
    assert set(WORKFLOW[True]["issues"]["types"]) == {"opened", "reopened", "labeled", "unlabeled"}
    assert _runs("issue-type", "issues")
    for event in ("pull_request", "push", "schedule", "workflow_dispatch", "merge_group"):
        assert not _runs("issue-type", event), event
    for job in ("issue-link", "issue-progress", "issue-audit"):
        assert not _runs(job, "issues"), job
    job = WORKFLOW["jobs"]["issue-type"]
    assert job["permissions"] == {"contents": "read", "issues": "write"}
    assert job["steps"][-1]["run"] == 'python scripts/label_issue_type.py --repo "$REPO" --issue "$ISSUE"'
    assert job["steps"][-1]["env"]["ISSUE"] == "${{ github.event.issue.number }}"


def test_the_tracking_issue_template_has_numbered_steps_and_no_other_checkboxes():
    text = (ROOT / ".github" / "ISSUE_TEMPLATE" / "tracking.md").read_text()
    steps = refs.checklist(text.split("---", 2)[2])
    assert [s.number for s in steps] == [1, 2]
    assert all(s.text.startswith(f"{s.number}.") and not s.ticked for s in steps)
