"""What a pull request says about its issue, an issue's checklist, and the GitHub API.

Shared by the three issue-tracking scripts: ``check_issue_link.py`` (the
``issue link`` check on a pull request), ``issue_progress.py`` (ticks an issue's
steps when a pull request merges) and ``audit_issues.py`` (the weekly report);
:class:`GitHub` also serves ``sync_labels.py``, ``label_issue_type.py``,
``check_push_run.py`` and ``run_scripts.py``.

**A pull request's references** are the lines at the top of its description, up
to the first blank line or heading, after HTML comments are removed. Each is one
of::

    Closes #12
    Part of #34: step 2
    Part of #34: steps 3, 5-6 (in part)
    No issue: a CI configuration change

``Closes`` (or ``Fixes`` / ``Resolves``) is GitHub's own keyword: the merge
closes the issue. ``Part of`` names the steps of the issue's checklist the pull
request finishes; ``(in part)`` says it works on them without finishing them,
so they stay unticked.

**An issue's steps** are the checkboxes in its description (``- [ ]`` and
``- [x]``), numbered 1, 2, ... in the order they appear, nested ones included
and those inside fenced code blocks left out. A step's number is its place in
the list, so a new step goes at the end.
"""

from __future__ import annotations

import json
import re
import subprocess
import urllib.parse
from dataclasses import dataclass, field

_COMMENT = re.compile(r"<!--.*?-->", re.S)
_CLOSES = re.compile(r"(?:close[sd]?|fix(?:es|ed)?|resolve[sd]?) #(\d+)\.?", re.I)
_PART = re.compile(r"part of #(\d+)(?:\s*:\s*(.*?))?\.?", re.I)
_NO_ISSUE = re.compile(r"no issue\s*:\s*(.*)", re.I)
_STEPS = re.compile(r"steps? (\d+(?:-\d+)?(?:\s*(?:,|and)\s*\d+(?:-\d+)?)*)(\s*\(in part\))?", re.I)
_CHECKBOX = re.compile(r"^(\s*(?:[-*+]|\d+[.)])\s+)\[([ xX])\](.*)$")
_FENCE = re.compile(r"^\s*(```|~~~)")
#: Anywhere in a description: the free-form ``Part of #N`` written before the
#: references were checked, which the audit still counts.
LEGACY_PART = re.compile(r"\bpart of #(\d+)", re.I)

FORMS = (
    "  Closes #N                   the merge closes issue N\n"
    "  Part of #N: step 2          the steps of N's checklist this PR finishes\n"
    "  Part of #N: steps 2, 4-5 (in part)   works on them without finishing them\n"
    "  No issue: <reason>          work no issue tracks"
)


@dataclass(frozen=True)
class Reference:
    """One reference line of a pull request.

    Attributes
    ----------
    kind : str
        ``"closes"``, ``"part"`` or ``"none"``.
    issue : int or None
        The issue number; ``None`` for ``"none"``.
    steps : tuple of int
        The steps a ``"part"`` reference names, sorted; empty otherwise.
    in_part : bool
        ``True`` when the named steps are worked on but not finished.
    """

    kind: str
    issue: int | None = None
    steps: tuple[int, ...] = ()
    in_part: bool = False


@dataclass
class Parsed:
    """The references at the top of a description, and what is wrong with them."""

    references: list[Reference] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def reference_lines(body):
    """The lines at the top of ``body`` that hold its references.

    Parameters
    ----------
    body : str or None
        A pull request's description.

    Returns
    -------
    list of str
        The stripped lines before the first blank line or heading, HTML
        comments removed and leading blank lines skipped.
    """
    lines = _COMMENT.sub("", body or "").splitlines()
    out = []
    for line in lines:
        text = line.strip()
        if not text:
            if out:
                break
            continue
        if text.startswith("#") and not re.match(r"#\d", text):
            break
        out.append(text)
    return out


def _step_numbers(spec):
    """The step numbers ``spec`` (``"3, 5-6 and 8"``) names, or ``None`` if a range runs backwards."""
    numbers = set()
    for item in re.split(r"\s*(?:,|and)\s*", spec):
        low, _, high = item.partition("-")
        first, last = int(low), int(high or low)
        if last < first:
            return None
        numbers.update(range(first, last + 1))
    return tuple(sorted(numbers))


def _parse_part(issue, rest, line):
    """The ``Part of #issue: rest`` reference, or the error message for ``line``."""
    if not rest:
        return f"{line!r} names no steps: write `Part of #{issue}: step <k>` (see the issue's checklist)."
    match = _STEPS.fullmatch(rest)
    if not match:
        return f"{line!r}: after the colon write `step 2` or `steps 2, 4-5`, optionally followed by `(in part)`."
    steps = _step_numbers(match.group(1))
    if steps is None or 0 in steps:
        return f"{line!r}: steps are numbered from 1 and a range runs upwards (`steps 2-4`)."
    return Reference("part", issue, steps, in_part=bool(match.group(2)))


def parse_references(body):
    """Read the references at the top of a pull request's description.

    Parameters
    ----------
    body : str or None
        The description.

    Returns
    -------
    Parsed
        The references in order, and an error message for every line that is
        not one, for an issue named twice, and for a description with none.
    """
    parsed = Parsed()
    for line in reference_lines(body):
        if match := _CLOSES.fullmatch(line):
            ref = Reference("closes", int(match.group(1)))
        elif match := _PART.fullmatch(line):
            ref = _parse_part(int(match.group(1)), match.group(2), line)
        elif match := _NO_ISSUE.fullmatch(line):
            if not match.group(1).strip():
                ref = f"{line!r} gives no reason: say why no issue tracks this work."
            else:
                ref = Reference("none")
        else:
            ref = (
                f"{line!r} is not a reference. Each line before the first blank line is one of:\n"
                + FORMS
            )
        if isinstance(ref, str):
            parsed.errors.append(ref)
        else:
            parsed.references.append(ref)
    issues = [r.issue for r in parsed.references if r.issue is not None]
    for number in sorted({n for n in issues if issues.count(n) > 1}):
        parsed.errors.append(f"#{number} is named more than once: put all its steps on one line.")
    if not parsed.references and not parsed.errors:
        parsed.errors.append(
            "The description names no issue. Start it with one of these lines, "
            "then a blank line:\n" + FORMS
        )
    if any(r.kind == "none" for r in parsed.references) and len(parsed.references) > 1:
        parsed.errors.append("`No issue:` cannot stand beside a reference to an issue.")
    return parsed


@dataclass(frozen=True)
class Step:
    """One checkbox of an issue's description.

    Attributes
    ----------
    number : int
        Its place among the checkboxes, from 1.
    ticked : bool
        Whether it is ticked.
    line : int
        The index of its line in the description.
    text : str
        Its text after the checkbox.
    """

    number: int
    ticked: bool
    line: int
    text: str


def checklist(body):
    """The steps of an issue's description, in order.

    Parameters
    ----------
    body : str or None
        The issue's description.

    Returns
    -------
    list of Step
        One per checkbox outside fenced code blocks.
    """
    steps = []
    fenced = False
    for index, line in enumerate((body or "").splitlines()):
        if _FENCE.match(line):
            fenced = not fenced
            continue
        if not fenced and (match := _CHECKBOX.match(line)):
            ticked = match.group(2) in "xX"
            steps.append(Step(len(steps) + 1, ticked, index, match.group(3).strip()))
    return steps


def tick(body, numbers, pr):
    """Tick steps ``numbers`` of an issue's description and note the pull request on each.

    Parameters
    ----------
    body : str
        The issue's description.
    numbers : iterable of int
        The steps to tick; a step already ticked keeps its text unless it lacks
        the note.
    pr : int
        The pull request that finished them, appended as ``(#pr)`` to a step
        that does not already name it.

    Returns
    -------
    str
        The new description; line endings and every other line as they were.
    """
    lines = body.splitlines(keepends=True)
    wanted = set(numbers)
    for step in checklist(body):
        if step.number not in wanted:
            continue
        raw = lines[step.line]
        ending = raw[len(raw.rstrip("\r\n")) :]
        prefix, _, rest = _CHECKBOX.match(raw.rstrip("\r\n")).groups()
        note = "" if re.search(rf"#{pr}\b", rest) else f" (#{pr})"
        lines[step.line] = f"{prefix}[x]{rest.rstrip()}{note}{ending}"
    return "".join(lines)


def remaining(steps):
    """The numbers of the unticked steps, as text (``"2, 4"``), or ``"none"``."""
    return ", ".join(str(s.number) for s in steps if not s.ticked) or "none"


class NotFound(LookupError):
    """The GitHub API answered 404."""


class GitHub:
    """The few GitHub REST calls the scripts make, through ``gh api``.

    Parameters
    ----------
    repo : str
        ``owner/name``.
    """

    def __init__(self, repo):
        self.repo = repo

    def _call(self, path, method="GET", payload=None):
        args = ["gh", "api", "-X", method, path]
        if payload is not None:
            args += ["--input", "-"]
        proc = subprocess.run(
            args,
            input=None if payload is None else json.dumps(payload),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode:
            if "HTTP 404" in proc.stderr:
                raise NotFound(path)
            raise RuntimeError(f"gh api {method} {path} failed: {proc.stderr.strip()}")
        return json.loads(proc.stdout) if proc.stdout.strip() else None

    def issue(self, number):
        """Issue (or pull request) ``number`` as the issues endpoint gives it; ``None`` if there is none."""
        try:
            return self._call(f"repos/{self.repo}/issues/{number}")
        except NotFound:
            return None

    def pull(self, number):
        """Pull request ``number`` as the pulls endpoint gives it."""
        return self._call(f"repos/{self.repo}/pulls/{number}")

    def commit_pulls(self, sha):
        """The pull requests associated with commit ``sha``."""
        return self._call(f"repos/{self.repo}/commits/{sha}/pulls")

    def workflow_runs(self, workflow, sha, event):
        """The runs of ``workflow`` (its file name) that ``event`` started on commit ``sha``."""
        query = f"head_sha={sha}&event={event}&per_page=100"
        return self._call(f"repos/{self.repo}/actions/workflows/{workflow}/runs?{query}")["workflow_runs"]

    def run_jobs(self, run_id):
        """The jobs of run ``run_id``'s latest attempt (at most 100)."""
        return self._call(f"repos/{self.repo}/actions/runs/{run_id}/jobs?per_page=100")["jobs"]

    def pages(self, path, limit=None):
        """Every item of a listing ``path`` (with its query), 100 a page.

        Stops early at the first page where ``limit(item)`` is true for an item,
        returning the items before it.
        """
        items = []
        sep = "&" if "?" in path else "?"
        page = 1
        while True:
            batch = self._call(f"repos/{self.repo}/{path}{sep}per_page=100&page={page}")
            for item in batch:
                if limit is not None and limit(item):
                    return items
                items.append(item)
            if len(batch) < 100:
                return items
            page += 1

    def edit_issue(self, number, **fields):
        """Change issue ``number``'s ``fields`` (``body=...``)."""
        self._call(f"repos/{self.repo}/issues/{number}", "PATCH", fields)

    def comment(self, number, body):
        """Comment ``body`` on issue ``number``."""
        self._call(f"repos/{self.repo}/issues/{number}/comments", "POST", {"body": body})

    def add_label(self, number, label):
        """Add ``label`` to issue ``number`` (GitHub creates a label it does not have)."""
        self._call(f"repos/{self.repo}/issues/{number}/labels", "POST", {"labels": [label]})

    def create_issue(self, title, body, labels):
        """Open an issue; its number."""
        payload = {"title": title, "body": body, "labels": list(labels)}
        return self._call(f"repos/{self.repo}/issues", "POST", payload)["number"]

    def remove_label(self, number, label):
        """Take ``label`` off issue ``number``."""
        self._call(f"repos/{self.repo}/issues/{number}/labels/{_quote(label)}", "DELETE")

    def create_label(self, name, **fields):
        """Create label ``name`` with ``fields`` (``color=...``, ``description=...``)."""
        self._call(f"repos/{self.repo}/labels", "POST", {"name": name, **fields})

    def edit_label(self, name, **fields):
        """Change label ``name``'s ``fields``."""
        self._call(f"repos/{self.repo}/labels/{_quote(name)}", "PATCH", fields)

    def delete_label(self, name):
        """Delete label ``name``, which removes it from every issue and pull request."""
        self._call(f"repos/{self.repo}/labels/{_quote(name)}", "DELETE")

    def labelled(self, name):
        """Every issue and pull request, open or closed, carrying label ``name``."""
        return self.pages(f"issues?state=all&labels={_quote(name)}")


def _quote(name):
    """A label name as one URL path segment or query value (it may hold spaces and colons)."""
    return urllib.parse.quote(name, safe="")
