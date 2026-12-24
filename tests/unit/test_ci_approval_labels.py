"""An owner's approval label reaches the check it approves.

The ``test integrity`` and ``bug fix test`` jobs read the PR's labels and pass
a flag to their script. A flag that never arrives leaves the check failing
whatever the owner decides, and nothing else notices. So each step is run here
as GitHub runs it (``bash -e``, its ``env:`` evaluated, its expressions
substituted), with ``gh`` replaced by a stub that answers with the PR's labels
and ``python`` by one that prints the arguments it receives, for every
combination of labels.

The labels are the PR's when the step runs, not the event's: of two applied
together, a run's event can hold only the first.
"""

import itertools

import pytest

from tests.github_expressions import run_step, workflow_step

#: (job, step name, script, {label: flag}) for every step that reads a label.
STEPS = [
    (
        "test-integrity",
        "Refuse a weakened test",
        "scripts/check_test_integrity.py",
        {"test-weakening-approved": "--report-only", "numbers-changed-approved": "--numbers-approved"},
    ),
    (
        "bug-fix-test",
        "Run the fix's tests on the code before the fix",
        "scripts/check_fix_fails_on_base.py",
        {"untested-fix-approved": "--report-only"},
    ),
]

#: The event, as sent before any label was on the PR.
CONTEXT = {
    "github.event_name": "pull_request",
    "github.base_ref": "main",
    "github.event.pull_request.labels.*.name": [],
    "github.event.pull_request.number": "7",
    "github.repository": "owner/repo",
    "github.token": "token",
}
PYTHON = 'python() { printf "%s\\n" "$@"; }\n'


def _arguments(step, labels):
    """The arguments ``python`` receives when the step runs on a PR carrying ``labels``."""
    names = "".join(f"{label}\\n" for label in labels)
    gh = f'gh() {{ [ "$GH_TOKEN $2" = "token repos/owner/repo/pulls/7" ] && printf \'{names}\'; }}\n'
    run = run_step(step, CONTEXT, PYTHON + gh)
    assert run.returncode == 0, run.stderr
    return run.stdout.splitlines()


@pytest.mark.parametrize(("job", "name", "script", "flags"), STEPS)
def test_each_label_passes_its_flag_and_only_then(job, name, script, flags):
    step = workflow_step(job, name)
    for count in range(len(flags) + 1):
        for labels in itertools.combinations(flags, count):
            args = _arguments(step, labels)
            assert args[0] == script
            assert args[1:3] == ["--base", "origin/main"]
            expected = sorted(flags[label] for label in labels)
            assert sorted(args[3:]) == expected, labels


@pytest.mark.parametrize(("job", "name", "script", "flags"), STEPS)
def test_a_failed_label_request_fails_the_step(job, name, script, flags):
    """Not read as "no label", which would report a finding the owner has approved."""
    run = run_step(workflow_step(job, name), CONTEXT, PYTHON + "gh() { return 1; }")
    assert run.returncode != 0
    assert script not in run.stdout
