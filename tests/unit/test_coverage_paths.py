"""The coverage report names every file by its repository path.

``aquakin`` and ``aquakin_ui`` both have a ``__main__.py`` (and an
``__init__.py``). Coverage cuts a ``source`` folder from the front of each file
name in ``coverage.xml``, so when the packages are measured as source folders
(``source = [...]`` in the configuration, or ``--cov=aquakin`` on the command
line) the two files are both written ``__main__.py``, and Codecov and
``scripts/patch_coverage.py`` read one for the other. The configuration names
them as ``source_pkgs`` and every CI command passes a bare ``--cov``.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import coverage
import yaml

ROOT = Path(__file__).parents[2]

#: The files the two packages share by their path inside the package.
SHARED = (
    "aquakin/__main__.py",
    "aquakin_ui/__main__.py",
    "aquakin/__init__.py",
    "aquakin_ui/__init__.py",
)


def test_the_report_names_the_two_packages_files_apart(tmp_path, monkeypatch):
    """A report written under the project's coverage configuration, for a line
    of each shared file, lists the four files by their repository paths. The
    data is recorded by hand rather than by tracing, so the measurement of the
    test run itself is not disturbed."""
    monkeypatch.chdir(ROOT)  # `relative_files` names files from the current folder
    cov = coverage.Coverage(
        config_file=str(ROOT / "pyproject.toml"), data_file=str(tmp_path / ".coverage")
    )
    cov.get_data().add_arcs({name: {(-1, 1)} for name in SHARED})
    out = tmp_path / "coverage.xml"
    cov.xml_report(morfs=list(SHARED), outfile=str(out))
    names = sorted(cls.get("filename") for cls in ET.parse(out).getroot().iter("class"))
    assert names == sorted(SHARED)


def _cov_arguments() -> list[tuple[str, str]]:
    """Each ``--cov`` argument of a CI command (``--cov-report`` and the like
    excluded), with the argument after it."""
    text = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    commands = [
        step.get("run", "")
        for job in yaml.safe_load(text)["jobs"].values()
        for step in job.get("steps", [])
    ]
    found = []
    for command in commands:
        words = command.split() + [""]
        found += [
            (w, words[i + 1])
            for i, w in enumerate(words[:-1])
            if w == "--cov" or w.startswith("--cov=")
        ]
    return found


def test_ci_measures_with_a_bare_cov_flag():
    """A package named on the command line becomes a source folder and brings
    the clash back (and ``--cov=`` names an empty package), so every CI
    measurement is a bare ``--cov``, followed by another option so that it
    takes no value."""
    arguments = _cov_arguments()
    assert {flag for flag, _ in arguments} == {"--cov"}
    assert all(after.startswith("--") for _, after in arguments)
