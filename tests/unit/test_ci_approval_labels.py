"""An owner's approval label reaches the check it approves.

The ``test integrity`` and ``bug fix test`` jobs read the PR's labels and pass
a flag to their script. A flag that never arrives leaves the check failing
whatever the owner decides, and nothing else notices: the step's command is
built from ``${{ }}`` expressions, and YAML can split it so that a flag runs as
a shell command of its own. So each step is run here as GitHub runs it
(``bash -e``, its ``env:`` evaluated, its expressions substituted), with
``python`` replaced by a stub that prints the arguments it receives, for every
combination of labels.
"""

import itertools
import re
import subprocess
from pathlib import Path

import pytest
import yaml

from tests.github_expressions import evaluate

ROOT = Path(__file__).resolve().parents[2]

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

_EXPRESSION = re.compile(r"\$\{\{(.*?)\}\}", re.S)


def _step(job, name):
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())
    return next(s for s in workflow["jobs"][job]["steps"] if s.get("name") == name)


def _render(value):
    """An expression's value as GitHub writes it into a string."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return "" if value is None else str(value)


def _arguments(step, labels):
    """The arguments ``python`` receives when the step runs with ``labels``."""
    context = {
        "github.event_name": "pull_request",
        "github.base_ref": "main",
        "github.event.pull_request.labels.*.name": list(labels),
    }

    def substitute(text):
        return _EXPRESSION.sub(lambda m: _render(evaluate(m.group(1), context)), str(text))

    env = {"PATH": "/usr/bin:/bin"}
    env.update({k: substitute(v) for k, v in step.get("env", {}).items()})
    script = 'python() { printf "%s\\n" "$@"; }\n' + substitute(step["run"])
    run = subprocess.run(
        ["bash", "-e", "-c", script], capture_output=True, text=True, env=env, check=False
    )
    assert run.returncode == 0, run.stderr
    return run.stdout.splitlines()


@pytest.mark.parametrize(("job", "name", "script", "flags"), STEPS)
def test_each_label_passes_its_flag_and_only_then(job, name, script, flags):
    step = _step(job, name)
    for count in range(len(flags) + 1):
        for labels in itertools.combinations(flags, count):
            args = _arguments(step, labels)
            assert args[0] == script
            assert args[1:3] == ["--base", "origin/main"]
            expected = sorted(flags[label] for label in labels)
            assert sorted(args[3:]) == expected, labels
