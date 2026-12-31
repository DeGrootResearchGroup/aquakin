"""Every direct dependency CI installs with ``constraints.txt`` is pinned exactly.

CI installs the package with ``pip install -e ".[extras]" -c constraints.txt``,
and the file calls itself the exact, known-good lock of what the suite is
verified against. A requirement added to ``pyproject.toml`` without a pin there
floats to its newest release, so a release can change CI's behaviour with no
change in the repository; ``coverage`` and ``pytest-cov`` went unpinned that
way. This test reads the extras each workflow installs with the lock, expands
the package's references to its own extras, and refuses a direct requirement
that neither ``constraints.txt`` nor ``pyproject.toml`` itself pins with ``==``.
Transitive dependencies are left to whoever refreshes the lock.
"""

import re
import tomllib
from pathlib import Path

import pytest
import yaml
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).parents[2]
#: ``pip install -e ".[a,b]" -c constraints.txt``: the extras an install takes.
LOCKED_INSTALL = re.compile(r"""install -e "\.\[([\w,-]+)\]" -c constraints\.txt""")


def locked_extras(workflows: list[str]) -> set[str]:
    """The extras the workflow texts install with ``-c constraints.txt``."""
    return {
        extra
        for text in workflows
        for group in LOCKED_INSTALL.findall(text)
        for extra in group.split(",")
    }


def pins(constraints: str) -> set[str]:
    """The canonical names ``constraints`` pins with ``==``."""
    names = set()
    for line in constraints.splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            requirement = Requirement(line)
            if any(spec.operator == "==" for spec in requirement.specifier):
                names.add(canonicalize_name(requirement.name))
    return names


def unpinned(project: dict, constraints: str, extras: set[str]) -> list[str]:
    """
    The direct requirements of the package with ``extras`` that nothing pins.

    Parameters
    ----------
    project : dict
        The ``[project]`` table of ``pyproject.toml``.
    constraints : str
        The text of ``constraints.txt``.
    extras : set of str
        The extras installed; a requirement on the package's own extras
        (``name[a,b]``) adds those.

    Returns
    -------
    list of str
        The requirements, as written in ``pyproject.toml``, sorted.

    Raises
    ------
    ValueError
        If an extra is not one ``project`` declares.
    """
    own = canonicalize_name(project["name"])
    optional = project.get("optional-dependencies", {})
    pinned = pins(constraints)
    todo, seen, missing = list(extras), set(), set()
    requirements = list(project.get("dependencies", []))
    while todo:
        extra = todo.pop()
        if extra not in optional:
            raise ValueError(f"a workflow installs the extra {extra!r}, which pyproject.toml lacks")
        if extra not in seen:
            seen.add(extra)
            requirements += optional[extra]
            todo += [
                inner
                for text in optional[extra]
                if canonicalize_name(Requirement(text).name) == own
                for inner in Requirement(text).extras
            ]
    for text in requirements:
        requirement = Requirement(text)
        name = canonicalize_name(requirement.name)
        exact = any(spec.operator == "==" for spec in requirement.specifier)
        if name != own and not exact and name not in pinned:
            missing.add(text)
    return sorted(missing)


def test_every_locked_requirement_is_pinned():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    workflows = [p.read_text() for p in sorted((ROOT / ".github" / "workflows").glob("*.yml"))]
    extras = locked_extras(workflows)
    assert "test" in extras, "no workflow installs the test extra with -c constraints.txt"
    missing = unpinned(project, (ROOT / "constraints.txt").read_text(), extras)
    assert not missing, (
        "CI installs these with -c constraints.txt, but constraints.txt does not pin them "
        f"with ==: {missing}. Add a pin (python scripts/check_constraints.py checks it "
        "installs on every supported Python)."
    )


PROJECT = {
    "name": "demo",
    "dependencies": ["numpy>=1.24"],
    "optional-dependencies": {
        "test": ["pytest>=7", "pytest-cov>=5", "Demo[plot]"],
        "plot": ["matplotlib>=3.8"],
        "typecheck": ["pyright==1.1.414"],
        "docs": ["sphinx>=8"],
    },
}


def test_unpinned_names_what_the_lock_leaves_floating():
    constraints = "# the lock\nnumpy==2.5.2\npytest==9.0.3  # pinned\nscipy==1.18.1\n"
    assert unpinned(PROJECT, constraints, {"test"}) == ["matplotlib>=3.8", "pytest-cov>=5"]


def test_a_pin_in_pyproject_or_the_lock_counts_and_names_are_canonical():
    constraints = "NumPy==2.5.2\npytest==9.0.3\npytest_cov==7.1.0\nmatplotlib==3.11.2\n"
    assert unpinned(PROJECT, constraints, {"test", "typecheck"}) == []
    # A floor in the lock is not a pin.
    loose = constraints.replace("matplotlib==3.11.2", "matplotlib>=3.11")
    assert unpinned(PROJECT, loose, {"test"}) == ["matplotlib>=3.8"]


def test_an_extra_no_install_locks_is_not_checked():
    assert unpinned(PROJECT, "numpy==2.5.2\n", set()) == []
    with pytest.raises(ValueError, match="installs the extra 'no-such-extra', which pyproject"):
        unpinned(PROJECT, "", {"no-such-extra"})


def test_locked_extras_reads_installs_with_the_lock_only():
    workflows = [
        'pip install -e ".[test]" -c constraints.txt\npip install -e ".[lint]"\n',
        '  run: pip install -e ".[docs,test]" -c constraints.txt',
    ]
    assert locked_extras(workflows) == {"test", "docs"}


def test_read_the_docs_installs_with_the_lock():
    """Its builds took the newest release of everything, so one release of a docs
    dependency stopped them all while the docs job here, which has the lock, passed."""
    config = yaml.safe_load((ROOT / ".readthedocs.yaml").read_text(encoding="utf-8"))
    installs = [c for c in config["build"]["jobs"]["install"] if "[docs]" in c]
    assert len(installs) == 1
    assert "-c constraints.txt" in installs[0]
    assert "install" not in config.get("python", {})  # a second install, without it
