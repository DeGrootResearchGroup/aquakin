"""The checks a developer runs before pushing are the ones CI runs.

The ``lint`` and ``typecheck`` jobs are cheap static checks that ``fast gate``
(the required check) needs, and they are the part of CI meant to be run before
a push: ``.githooks/pre-push`` runs them, and CLAUDE.md's Post-Change Checklist
tells a contributor to. When a job's command changes (another folder linted, a
new script) and the hook or the checklist does not, a push that passed locally
fails CI. These tests read the three files and compare the commands; nothing is
run.
"""

import re
import shlex
from pathlib import Path

import yaml

ROOT = Path(__file__).parents[2]

#: The CI jobs whose checks are also run before a push.
LOCAL_JOBS = ("lint", "typecheck")

#: Tools whose command line must match CI exactly, arguments included.
EXACT_TOOLS = ("ruff", "pyright")


def _ci_jobs() -> dict:
    return yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())["jobs"]


def _ci_checks() -> list[str]:
    """Each command the local jobs run, without the install steps."""
    jobs = _ci_jobs()
    commands = []
    for name in LOCAL_JOBS:
        for step in jobs[name]["steps"]:
            for line in step.get("run", "").splitlines():
                line = line.strip()
                if line and not re.match(r"(python -m )?pip ", line):
                    commands.append(line)
    return commands


def _hook() -> str:
    return (ROOT / ".githooks" / "pre-push").read_text()


def _hook_tool_commands() -> list[str]:
    """The ruff / pyright command lines the hook runs (``if ! <command>; then``)."""
    tools = "|".join(EXACT_TOOLS)
    return re.findall(rf"^\s*if ! ((?:{tools})\b[^;]*); then", _hook(), flags=re.M)


def _scripts(commands: list[str]) -> list[str]:
    """The repository scripts the commands call (``scripts/...``)."""
    return [word for c in commands for word in shlex.split(c) if word.startswith("scripts/")]


def test_the_local_jobs_are_required():
    """The jobs checked here block a merge, through ``fast gate``."""
    assert set(LOCAL_JOBS) <= set(_ci_jobs()["fast-gate"]["needs"])


def test_the_hook_runs_exactly_the_ruff_and_pyright_commands_of_ci():
    """Same commands, same arguments, both ways: a folder CI lints that the hook
    does not (or the reverse) is a push that passes here and fails there."""
    ci = sorted(c for c in _ci_checks() if c.split()[0] in EXACT_TOOLS)
    assert ci, "the lint and typecheck jobs run no ruff or pyright command"
    assert sorted(_hook_tool_commands()) == ci


def test_the_hook_runs_every_script_ci_runs():
    """A script's arguments differ (CI passes the PR's commit range, the hook the
    pushed one), so the script itself is what must match."""
    hook = _hook()
    missing = [s for s in _scripts(_ci_checks()) if s not in hook]
    assert missing == []


def test_claude_md_checklist_names_every_command_ci_runs():
    """The Post-Change Checklist is what a session reads before pushing; a ruff or
    pyright command it does not name is one a session will not run. A script the
    hook runs by itself (the session-link check) only has to be described
    somewhere in the file."""
    text = (ROOT / "CLAUDE.md").read_text()
    checklist = text[text.index("## Post-Change Checklist") :]
    checklist = checklist[: checklist.index("\n## ", 1)]
    exact = [c for c in _ci_checks() if c.split()[0] in EXACT_TOOLS]
    missing = [c for c in exact if f"`{c}`" not in checklist]
    missing += [s for s in _scripts(_ci_checks()) if f"`{s}`" not in text]
    assert missing == []
