"""The repository's labels as ``.github/labels.toml`` declares them.

Shared by ``sync_labels.py`` (which makes GitHub match the file) and
``audit_issues.py`` (which reports where GitHub and the open issues disagree
with it). Standard library only: the audit runs on a bare ``python`` in CI.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

FILE = Path(__file__).resolve().parents[1] / ".github" / "labels.toml"
GROUPS = ("type", "area", "theme", "triage", "report", "status", "pull-request")
#: GitHub refuses a longer label description.
MAX_DESCRIPTION = 100
_COLOR = re.compile(r"[0-9a-f]{6}")
#: GitHub's field names as a report spells them.
_PROSE = {"color": "colour"}


@dataclass(frozen=True)
class Label:
    """One declared label."""

    name: str
    group: str
    color: str
    description: str
    replaces: tuple[str, ...] = ()


@dataclass(frozen=True)
class Change:
    """One step that brings GitHub's labels in line with the file.

    ``kind`` is ``create`` or ``update`` (``fields`` holds what to send),
    ``move`` (add ``target`` to every issue and pull request carrying ``name``)
    or ``delete``.
    """

    kind: str
    name: str
    fields: tuple[tuple[str, str], ...] = ()
    target: str = ""

    def describe(self):
        """The change as one Markdown list line."""
        if self.kind == "move":
            return f"- move `{self.name}` to `{self.target}` on every issue and pull request carrying it"
        detail = ", ".join(f"{_PROSE.get(key, key)} `{value}`" for key, value in self.fields)
        return f"- {self.kind} `{self.name}`" + (f": {detail}" if detail else "")


def load(path=FILE):
    """The labels ``path`` declares, in file order.

    Raises
    ------
    ValueError
        If a label repeats a name, names an unknown group, has a colour that is
        not six lowercase hex digits or a description GitHub would refuse, or
        replaces a label the file also declares.
    """
    labels = [
        Label(
            name=entry["name"],
            group=entry["group"],
            color=entry["color"],
            description=entry["description"],
            replaces=tuple(entry.get("replaces", ())),
        )
        for entry in tomllib.loads(Path(path).read_text())["label"]
    ]
    names = [label.name for label in labels]
    problems = [f"`{n}` is declared more than once" for n in sorted({n for n in names if names.count(n) > 1})]
    for label in labels:
        if label.group not in GROUPS:
            problems.append(f"`{label.name}`: unknown group `{label.group}` (one of {', '.join(GROUPS)})")
        if not _COLOR.fullmatch(label.color):
            problems.append(f"`{label.name}`: colour `{label.color}` is not six lowercase hex digits")
        if not label.description or len(label.description) > MAX_DESCRIPTION:
            problems.append(f"`{label.name}`: the description must have 1 to {MAX_DESCRIPTION} characters")
        problems += [f"`{label.name}` replaces `{old}`, which is declared" for old in label.replaces if old in names]
    if problems:
        raise ValueError(f"{path}:\n" + "\n".join(problems))
    return labels


def plan(declared, existing):
    """The changes that make GitHub's labels ``existing`` match ``declared``.

    Parameters
    ----------
    declared : list of Label
        The file's labels.
    existing : list of dict
        GitHub's labels, as the labels endpoint lists them.

    Returns
    -------
    list of Change
        Creations and updates first (so a ``move`` target exists), then the
        moves, then the deletions, each in name order.
    """
    current = {label["name"]: label for label in existing}
    wanted = {label.name for label in declared}
    writes, moves = [], []
    for label in declared:
        want = {"color": label.color, "description": label.description}
        have = current.get(label.name)
        if have is None:
            writes.append(Change("create", label.name, tuple(want.items())))
        else:
            have = {"color": have["color"].lower(), "description": have.get("description") or ""}
            diff = tuple((key, value) for key, value in want.items() if have[key] != value)
            if diff:
                writes.append(Change("update", label.name, diff))
        moves += [Change("move", old, target=label.name) for old in label.replaces if old in current]
    deletes = [Change("delete", name) for name in sorted(set(current) - wanted)]
    return sorted(writes, key=lambda c: c.name) + sorted(moves, key=lambda c: c.name) + deletes


def type_problems(issues, declared):
    """Open issues that do not carry exactly one ``type`` label.

    An issue a script writes (a ``report`` label) needs none.

    Parameters
    ----------
    issues : list of dict
        Open issues, as the issues endpoint lists them.
    declared : list of Label
        The file's labels.

    Returns
    -------
    list of str
        One Markdown list line per issue, in number order.
    """
    groups = {label.name: label.group for label in declared}
    lines = []
    for issue in sorted(issues, key=lambda i: i["number"]):
        names = [lb["name"] for lb in issue.get("labels", ())]
        if any(groups.get(n) == "report" for n in names):
            continue
        types = [n for n in names if groups.get(n) == "type"]
        if len(types) != 1:
            found = ", ".join(f"`{t}`" for t in types) or "none"
            lines.append(f"- #{issue['number']} {issue['title']}: {found}")
    return lines
