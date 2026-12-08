"""Check that ``constraints.txt`` resolves on every supported Python version.

CI installs with ``pip install -e ".[...]" -c constraints.txt`` on each Python
version in its test matrix, the oldest included. A pin that the oldest version
cannot install (a release that dropped it) fails those jobs before any test
runs, and a resolve on the local interpreter does not show it: pip evaluates the
constraints' environment markers against the Python it runs under, even with
``--python-version``. ``uv pip compile --python-version`` evaluates them for the
named version, so this resolves the project with every extra against the
constraints once per version listed in ``pyproject.toml``'s
``Programming Language :: Python :: 3.X`` classifiers.

Usage::

    python scripts/check_constraints.py

Run it from the repository root. It needs ``uv`` on ``PATH`` (the ``lint``
extra installs it) and network access to the package index; without ``uv`` it
says so and exits 0, so a contributor without it is not blocked. The pre-push
hook runs it when the commits being
pushed change ``constraints.txt`` or ``pyproject.toml``. Exits 1 when a version
does not resolve, printing uv's explanation.

It also checks the floors: that every requirement's lowest allowed release
installs on the oldest supported Python without a source build. The weekly
``lowest-deps`` job installs the package and its ``FLOOR_EXTRAS`` at their
floors there, and a floor that publishes no wheel for that Python has to build
from source, which an old release often no longer can (PyYAML 6.0 and
pydantic 2.0, through its pydantic-core, both failed that way). The check
resolves the same requirements at their floors twice, once allowing source
builds and once with ``--no-build``; a package whose version differs between the
two is one whose floor only a source build reaches, and the release it moves to
is the first with a wheel. A floor raised by another requirement (numpy by JAX)
resolves the same way both times, so it is not reported.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

_CLASSIFIER = re.compile(r"^Programming Language :: Python :: (3\.\d+)$")

#: The extras the weekly ``lowest-deps`` job installs at their floors, with the
#: package's own requirements. ``tests/unit/test_check_constraints.py`` checks
#: that ``.github/workflows/weekly.yml`` installs exactly these.
FLOOR_EXTRAS = ("dataframe", "plot")

#: The platform the floors are resolved for: the weekly job's Linux runner.
FLOOR_PLATFORM = "x86_64-unknown-linux-gnu"

_PIN = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==(\S+)$")


def supported_pythons(pyproject: Path) -> list[str]:
    """Return the Python versions ``pyproject.toml``'s classifiers list.

    Parameters
    ----------
    pyproject : Path
        The project's ``pyproject.toml``.

    Returns
    -------
    list of str
        The ``3.X`` versions, in the order listed.

    Raises
    ------
    ValueError
        If no ``Programming Language :: Python :: 3.X`` classifier is listed,
        since there would then be nothing to check.
    """
    classifiers = tomllib.loads(pyproject.read_text())["project"].get("classifiers", [])
    versions = [m.group(1) for c in classifiers if (m := _CLASSIFIER.match(c))]
    if not versions:
        raise ValueError(
            f"{pyproject} lists no 'Programming Language :: Python :: 3.X' classifier, "
            "so there is no Python version to resolve constraints.txt for."
        )
    return versions


def resolve(uv: str, version: str) -> subprocess.CompletedProcess:
    """Resolve the project, with every extra, against ``constraints.txt``.

    Parameters
    ----------
    uv : str
        Path to the ``uv`` executable.
    version : str
        The Python version to resolve for, such as ``"3.12"``.

    Returns
    -------
    subprocess.CompletedProcess
        The finished ``uv pip compile`` run; a non-zero ``returncode`` means
        the constraints admit no installable set on ``version``.
    """
    return subprocess.run(
        [uv, "pip", "compile", "pyproject.toml", "--all-extras", "-c", "constraints.txt"]
        + ["--python-version", version, "--no-header", "--quiet"],
        capture_output=True,
        text=True,
    )


def resolve_floors(uv: str, version: str, *, no_build: bool) -> subprocess.CompletedProcess:
    """Resolve the package and its ``FLOOR_EXTRAS`` with every requirement at its floor.

    Parameters
    ----------
    uv : str
        Path to the ``uv`` executable.
    version : str
        The Python version to resolve for, such as ``"3.12"``.
    no_build : bool
        Refuse source distributions, so that only releases with a wheel for
        ``version`` on ``FLOOR_PLATFORM`` can be chosen.

    Returns
    -------
    subprocess.CompletedProcess
        The finished ``uv pip compile`` run; its standard output is one
        ``name==version`` line per package.
    """
    extras = [arg for extra in FLOOR_EXTRAS for arg in ("--extra", extra)]
    return subprocess.run(
        [uv, "pip", "compile", "pyproject.toml", *extras, "--resolution", "lowest-direct"]
        + ["--python-version", version, "--python-platform", FLOOR_PLATFORM]
        + ["--no-header", "--no-annotate", "--quiet"]
        + (["--no-build"] if no_build else []),
        capture_output=True,
        text=True,
    )


def pins(output: str) -> dict[str, str]:
    """Read the ``name==version`` lines of a ``uv pip compile`` output.

    Parameters
    ----------
    output : str
        The compiled requirements.

    Returns
    -------
    dict of str to str
        Each package's version, keyed by its lower-cased name.
    """
    return {m.group(1).lower(): m.group(2) for line in output.splitlines() if (m := _PIN.match(line.strip()))}


def floors_needing_a_build(uv: str, version: str) -> tuple[list[str], str]:
    """Find the floors that only a source build can install on ``version``.

    Parameters
    ----------
    uv : str
        Path to the ``uv`` executable.
    version : str
        The oldest supported Python version.

    Returns
    -------
    problems : list of str
        One ``"name: floor X needs a source build; Y is the first with a
        wheel"`` line per package whose version moves when source builds are
        refused, in name order.
    error : str
        uv's explanation when a resolution fails (then ``problems`` is empty),
        else an empty string.
    """
    built = resolve_floors(uv, version, no_build=False)
    if built.returncode != 0:
        return [], built.stderr
    wheels = resolve_floors(uv, version, no_build=True)
    if wheels.returncode != 0:
        return [], wheels.stderr
    with_build, wheels_only = pins(built.stdout), pins(wheels.stdout)
    problems = [
        f"{name}: floor {with_build[name]} needs a source build; "
        f"{wheels_only[name]} is the first with a wheel"
        for name in sorted(with_build.keys() & wheels_only.keys())
        if with_build[name] != wheels_only[name]
    ]
    return problems, ""


def check_floors(uv: str, version: str) -> bool:
    """Report whether every floor installs on ``version`` from a wheel.

    Parameters
    ----------
    uv : str
        Path to the ``uv`` executable.
    version : str
        The oldest supported Python version.

    Returns
    -------
    bool
        True when no floor needs a source build.
    """
    problems, error = floors_needing_a_build(uv, version)
    if not problems and not error:
        print(f"check_constraints: floors on Python {version}: install from wheels", file=sys.stderr)
        return True
    print(f"check_constraints: floors on Python {version}: ", end="", file=sys.stderr)
    if error:
        print(f"do not resolve\n{error}", file=sys.stderr)
    else:
        print("need a source build", file=sys.stderr)
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
    print(
        f"check_constraints: the weekly lowest-deps job installs these floors on "
        f"Python {version} and fails on one it cannot install. Raise each floor in "
        "pyproject.toml at least to the release named, then run that job's install "
        "and tests (.github/workflows/weekly.yml) to confirm it works: a wheel built "
        "against older dependencies can still fail to import beside newer ones.",
        file=sys.stderr,
    )
    return False


def main() -> int:
    """Resolve ``constraints.txt`` for each supported version, check the floors, and report.

    Returns
    -------
    int
        0 when every version resolves and every floor installs from a wheel, or
        ``uv`` is not installed; 1 otherwise.
    """
    uv = shutil.which("uv")
    if uv is None:
        print(
            "check_constraints: uv not found on PATH -- skipping the checks that "
            "constraints.txt resolves on every supported Python and that every "
            "floor installs from a wheel.\n"
            "                   install it with:  pip install -e \".[lint]\"",
            file=sys.stderr,
        )
        return 0
    failed = []
    versions = supported_pythons(Path("pyproject.toml"))
    for version in versions:
        result = resolve(uv, version)
        if result.returncode == 0:
            print(f"check_constraints: Python {version}: resolves", file=sys.stderr)
        else:
            failed.append(version)
            print(f"check_constraints: Python {version}: does not resolve", file=sys.stderr)
            print(result.stderr, file=sys.stderr)
    if failed:
        print(
            f"check_constraints: constraints.txt cannot be installed on Python "
            f"{', '.join(failed)}, which CI tests. Pin a version that Python can "
            'install, with a marker such as `; python_version < "3.12"` if newer '
            "versions need a different pin.",
            file=sys.stderr,
        )
    floors_ok = check_floors(uv, versions[0])
    return 1 if failed or not floors_ok else 0


if __name__ == "__main__":
    sys.exit(main())
