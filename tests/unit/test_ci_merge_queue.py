"""The CI workflow under the merge queue (``merge_group``).

The queue merges a PR only once the required checks pass on the combination of
``main``, the PRs ahead of it and the PR itself. A required check that skips on
``merge_group`` reports nothing, so the queue waits forever. A check that runs
there but needs a pull request (its base ref, its diff) fails every queued PR.
So which jobs run on a queue event is pinned here, by evaluating each job's
``if:`` as GitHub would for a ``merge_group`` event.

The evaluator handles the subset of GitHub's expression syntax the workflow
uses (``==``, ``!=``, ``&&``, ``||``, ``!``, parentheses, ``always()``,
``contains(...)``). As GitHub does, it reads an event property the queue event
does not carry (a PR's labels, a label name) as null, and a skipped job's
``needs.<job>.outputs`` as empty. Any other term fails the test, rather than
being guessed.
"""

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]

#: Jobs that must run on a queue event: the required checks, every job
#: ``fast gate`` needs that is not about the PR's own diff, and the strict docs
#: build (cheap, and two PRs can break it together).
RUN_IN_QUEUE = {
    "lint", "typecheck", "fast-gate", "unit", "integration", "ui", "docs-examples", "docs",
}  # fmt: skip

_TOKEN = re.compile(
    r"\s*(?:(?P<str>'[^']*')|(?P<op>==|!=|&&|\|\||!|\(|\)|,)"
    r"|(?P<name>[A-Za-z_][\w.\-*]*(?:\(\))?))"
)
CONTEXT = {
    "github.event_name": "merge_group",
    "github.event.action": "",
    "github.ref": "refs/heads/gh-readonly-queue/main/pr-1-abc",
}


def _workflow():
    return yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())


def _tokens(expr):
    pos, out = 0, []
    expr = expr.strip()
    if expr.startswith("${{") and expr.endswith("}}"):
        expr = expr[3:-2]
    while pos < len(expr.rstrip()):
        m = _TOKEN.match(expr, pos)
        if not m:
            raise ValueError(f"cannot read {expr[pos:]!r} in {expr!r}")
        out.append(next((k, v) for k, v in m.groupdict().items() if v is not None))
        pos = m.end()
    return out


def evaluate(expr, context=CONTEXT):
    """The value of a GitHub ``if:`` expression in ``context`` (bool or str)."""
    toks = _tokens(expr)
    i = 0

    def peek():
        return toks[i] if i < len(toks) else (None, None)

    def take(expected=None):
        nonlocal i
        tok = toks[i]
        if expected is not None and tok[1] != expected:
            raise ValueError(f"expected {expected!r}, got {tok[1]!r} in {expr!r}")
        i += 1
        return tok

    def atom():
        kind, val = take()
        if val == "(":
            v = disjunction()
            take(")")
            return v
        if val == "!":
            return not atom()
        if kind == "str":
            return val[1:-1]
        if kind == "name" and val.startswith("github.event.") and val not in context:
            return None  # not carried by a merge_group event: null, as in GitHub
        if kind == "name" and val.startswith("needs.") and ".outputs." in val:
            return ""  # the job it reads skips on a queue event: no outputs
        if val == "always()":
            return True
        if val == "contains":
            take("(")
            haystack = disjunction()
            take(",")
            needle = disjunction()
            take(")")
            return haystack is not None and needle in haystack
        if kind == "name" and val in context:
            return context[val]
        raise ValueError(f"unknown term {val!r} in {expr!r}")

    def comparison():
        left = atom()
        while peek()[1] in ("==", "!="):
            op = take()[1]
            right = atom()
            left = (left == right) if op == "==" else (left != right)
        return left

    def conjunction():
        v = comparison()
        while peek()[1] == "&&":
            take()
            rhs = comparison()
            v = v and rhs
        return v

    def disjunction():
        v = conjunction()
        while peek()[1] == "||":
            take()
            rhs = conjunction()
            v = v or rhs
        return v

    value = disjunction()
    if i != len(toks):
        raise ValueError(f"unread tokens {toks[i:]} in {expr!r}")
    return value


def runs_in_queue(job):
    return bool(evaluate(str(job.get("if", "true")))) if "if" in job else True


def test_the_workflow_runs_on_the_merge_queue():
    assert _workflow()[True]["merge_group"] == {"types": ["checks_requested"]}


def test_the_listed_jobs_exist():
    assert set(_workflow()["jobs"]) >= RUN_IN_QUEUE


@pytest.mark.parametrize("name", sorted(RUN_IN_QUEUE))
def test_the_required_checks_and_their_shards_run_in_the_queue(name):
    assert runs_in_queue(_workflow()["jobs"][name])


def test_every_other_job_skips_in_the_queue():
    """The checks of a PR's own diff (test integrity, bug fix test, mutation,
    smoke) passed on the PR and read its base ref; the coverage upload and the
    path-filtered widget / browser jobs are not needed there; the slow, heavy
    and validation suites run on the push to main. A new job skips in the queue
    unless it is added to ``RUN_IN_QUEUE``."""
    jobs = _workflow()["jobs"]
    running = sorted(n for n in set(jobs) - RUN_IN_QUEUE if runs_in_queue(jobs[n]))
    assert running == []


def test_fast_gate_passes_the_checks_that_skip_in_the_queue():
    """``fast gate`` needs the PR-only checks; a skipped one must count as a pass,
    or every queued PR fails the required check."""
    gate = _workflow()["jobs"]["fast-gate"]
    assert {"test-integrity", "bug-fix-test", "mutation"} <= set(gate["needs"])
    script = gate["steps"][0]["run"]
    assert '[ "$result" != "skipped" ]' in script


@pytest.mark.parametrize(
    ("expr", "value"),
    [
        ("github.event_name != 'push' && github.event.action != 'opened'", True),
        ("github.event_name == 'pull_request' || github.event_name == 'push'", False),
        ("always() && !(github.event_name == 'merge_group')", False),
        ("contains(github.event.pull_request.labels.*.name, 'full-ci') || true", None),
    ],
)
def test_the_evaluator(expr, value):
    if value is None:
        with pytest.raises(ValueError, match="unknown term 'true'"):
            evaluate(expr)
    else:
        assert evaluate(expr) is value
