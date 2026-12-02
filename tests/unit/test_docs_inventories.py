"""The strict docs build survives an intersphinx inventory it cannot read.

A third-party docs host that times out or serves an HTML page in place of its
``objects.inv`` must not fail ``sphinx-build -W``; any other warning still must.
The inventories here are local files, so the test needs no network. Sphinx is
in the ``docs`` extra, not ``test``: the CI ``docs`` job runs this file.
"""

from __future__ import annotations

import importlib.util
import io
import logging
from pathlib import Path

import pytest

pytest.importorskip("sphinx")

from sphinx.application import Sphinx

DOCS_CONF = Path(__file__).resolve().parents[2] / "docs" / "conf.py"


@pytest.fixture
def docs_conf():
    """``docs/conf.py`` as a module, with its intersphinx filter removed after."""
    spec = importlib.util.spec_from_file_location("aquakin_docs_conf", DOCS_CONF)
    assert spec is not None and spec.loader is not None
    conf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conf)
    logger = logging.getLogger("sphinx.sphinx.ext.intersphinx")
    before = list(logger.filters)
    yield conf
    logger.filters[:] = before


def _build(tmp_path, conf, index_text):
    """Build a one-page project with -W against two unreadable inventories."""
    src = tmp_path / "src"
    src.mkdir()
    html_inv = tmp_path / "html.inv"
    html_inv.write_text("<!DOCTYPE html><html></html>\n")
    missing_inv = tmp_path / "missing.inv"
    (src / "conf.py").write_text(
        'extensions = ["sphinx.ext.intersphinx"]\n'
        "intersphinx_mapping = {\n"
        f'    "html": ("https://example.invalid/a/", {str(html_inv)!r}),\n'
        f'    "missing": ("https://example.invalid/b/", {str(missing_inv)!r}),\n'
        "}\n"
    )
    (src / "index.rst").write_text(index_text)
    conf.downgrade_unreachable_inventories()
    status, warnings = io.StringIO(), io.StringIO()
    app = Sphinx(
        str(src),
        str(src),
        str(tmp_path / "out"),
        str(tmp_path / "doctrees"),
        "html",
        status=status,
        warning=warnings,
        warningiserror=True,
        keep_going=True,
    )
    app.build()
    return app, status.getvalue(), warnings.getvalue()


def test_an_unreadable_inventory_does_not_fail_the_strict_build(tmp_path, docs_conf):
    app, status, warnings = _build(tmp_path, docs_conf, "Title\n=====\n")
    assert app.statuscode == 0, warnings
    assert warnings == ""
    # Still reported, as information, once per unreachable project.
    assert status.count("failed to reach any of the inventories") == 2
    assert "invalid inventory header" in status
    assert "missing.inv" in status


def test_any_other_warning_still_fails_the_strict_build(tmp_path, docs_conf):
    text = "Title\n=====\n\nSee :ref:`no-such-label`.\n"
    app, _, warnings = _build(tmp_path, docs_conf, text)
    assert app.statuscode != 0
    assert "undefined label" in warnings
    assert "failed to reach" not in warnings
