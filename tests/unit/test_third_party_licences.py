"""The third-party code and fonts the wheel ships carry their licence texts.

The editor's committed widget bundle (``aquakin_ui/widget/serve``) contains
Vue Flow, the VueUse and d3 code Vue Flow inlines into its own build, and the
IBM Plex fonts base64-inlined into the stylesheet. Their licences require the
notice to travel with every redistributed copy, so each needs a text under
``LICENSES/``, which ``pyproject.toml``'s ``license-files`` glob puts in the
wheel's ``dist-info/licenses``.
"""

from __future__ import annotations

import fnmatch
import json
import tomllib

import pytest

from tests.helpers import ROOT

LICENSES = ROOT / "LICENSES"

# Packages Vue Flow's published build inlines (its ``dist`` imports only
# ``vue``), so they reach the bundle without being dependencies of the widget.
INLINED_BY_VUE_FLOW = (
    "@vueuse/core",
    "@vueuse/shared",
    "d3-color",
    "d3-dispatch",
    "d3-drag",
    "d3-ease",
    "d3-interpolate",
    "d3-selection",
    "d3-timer",
    "d3-transition",
    "d3-zoom",
)


def _bundled_packages() -> list[str]:
    deps = json.loads((ROOT / "ui-widget" / "package.json").read_text())["dependencies"]
    return sorted(deps) + list(INLINED_BY_VUE_FLOW)


def _licence_texts() -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in sorted(LICENSES.glob("*.txt")))


@pytest.mark.parametrize("package", _bundled_packages())
def test_every_bundled_package_is_named_in_a_licence_text(package):
    assert package in _licence_texts(), (
        f"{package} is in the editor's widget bundle but no LICENSES/*.txt names it; "
        "add its licence text there"
    )


@pytest.mark.parametrize(
    ("file", "licence"),
    [
        ("vue-flow.txt", "Permission is hereby granted, free of charge"),  # MIT
        ("vueuse.txt", "Permission is hereby granted, free of charge"),  # MIT
        ("d3.txt", "Permission to use, copy, modify, and/or distribute"),  # ISC
        ("d3.txt", "Neither the name of the author nor the names of contributors"),  # BSD-3
        ("ibm-plex.txt", "SIL OPEN FONT LICENSE Version 1.1"),
    ],
)
def test_each_licence_file_carries_the_full_licence(file, licence):
    assert licence in (LICENSES / file).read_text(encoding="utf-8")


def test_the_licence_files_are_matched_by_the_wheels_license_files_glob():
    globs = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["license-files"]
    files = sorted(p.relative_to(ROOT).as_posix() for p in LICENSES.glob("*.txt"))
    assert {"LICENSES/vue-flow.txt", "LICENSES/ibm-plex.txt"} <= set(files)
    unmatched = [f for f in files if not any(fnmatch.fnmatch(f, g) for g in globs)]
    assert unmatched == []


# The SPDX licence of each licence text the wheel ships.
_SPDX = {
    "asdex.txt": {"MIT"},
    "vue-flow.txt": {"MIT"},
    "vueuse.txt": {"MIT"},
    "d3.txt": {"ISC", "BSD-3-Clause"},
    "ibm-plex.txt": {"OFL-1.1"},
}


def test_the_package_licence_expression_names_every_shipped_licence():
    expression = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["license"]
    assert {p.name for p in LICENSES.glob("*.txt")} == set(_SPDX)
    named = set(expression.split(" AND "))
    assert named == {"MIT"}.union(*_SPDX.values())
